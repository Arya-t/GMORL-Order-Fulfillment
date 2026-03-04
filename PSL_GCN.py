import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import GCNConv

from torch.nn.utils.stateless import functional_call
from common.pareto import get_non_dominated_inds
import copy
import random
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from SAA import *
from Postpone import *
import pickle
import os


class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def add(self, state, action, reward, next_state, done, log_probs, preference):
        """存储transition，包含偏好向?""

        if isinstance(preference, torch.Tensor):
            preference = preference.detach().cpu().numpy()
        
        transition = {
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'log_probs': log_probs,
            'preference': preference  
        }
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
        
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size):
        """采样批次，返回包含偏好的字典"""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        log_probs = np.stack([np.array(t['log_probs'], dtype=np.float32) for t in batch])
        
        
        return {
            'states': np.array([t['state'] for t in batch]),
            'actions': np.array([t['action'] for t in batch]),
            'rewards': np.array([t['reward'] for t in batch]),
            'next_states': np.array([t['next_state'] for t in batch]),
            'dones': np.array([t['done'] for t in batch]),
            'log_probs': log_probs,
            'preferences': np.array([t['preference'] for t in batch])  
        }
    
    def __len__(self):
        return len(self.buffer)


class GCNHyperNetwork(nn.Module):
    """Hypernetwork that generates GCN policy parameters based on preferences"""
    def __init__(self, preference_dim, target_network_params, hidden_dim=128):
        super(GCNHyperNetwork, self).__init__()
        
        self.preference_dim = preference_dim
        self.target_params = target_network_params
        
        
        self.hyper_layers = nn.Sequential(
            nn.Linear(preference_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),  
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, target_network_params)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for module in self.hyper_layers:
            if isinstance(module, nn.Linear):
                
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                nn.init.constant_(module.bias, 0.0)
                
        
        if isinstance(self.hyper_layers[-1], nn.Linear):
            nn.init.normal_(self.hyper_layers[-1].weight, mean=0.0, std=0.01)
            nn.init.constant_(self.hyper_layers[-1].bias, 0.0)
    
    def forward(self, preference):
        """Generate policy network parameters for given preference"""
        
        preference_norm = F.normalize(preference, p=2, dim=-1)
        return self.hyper_layers(preference_norm)

class GCNPolicyBase(nn.Module):
    """Base GCN policy network structure"""
    def __init__(self, input_dim, fc1_dim, fc2_dim, hidden_dim, num_objectives=3, max_action=0.25):
        super(GCNPolicyBase, self).__init__()
        
        
        self.max_action = max_action
        self.gnn1 = GCNConv(input_dim, hidden_dim)
        self.gnn2 = GCNConv(hidden_dim, hidden_dim)
        
        
        self.objective_embed = nn.Linear(num_objectives, hidden_dim // 4)
        
        
        self.fc1 = nn.Linear(hidden_dim + (hidden_dim // 4), fc1_dim)
        self.fc2 = nn.Linear(fc1_dim, fc2_dim)
        
        self.alpha_head = nn.Linear(fc2_dim, 1)
        self.beta_head = nn.Linear(fc2_dim, 1)
        
        self._initialize_base_weights()
    
    def _initialize_base_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m in [self.fc1, self.fc2, self.objective_embed]:
                    nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                    nn.init.constant_(m.bias, 0.01)
                elif m in [self.alpha_head, self.beta_head]:
                    
                    nn.init.normal_(m.weight, mean=0.0, std=0.1)
                    nn.init.constant_(m.bias, 1.0)  
    
    def forward(self, node_features, edge_index, objectives):
        
        x = F.relu(self.gnn1(node_features, edge_index))
        x = F.relu(self.gnn2(x, edge_index))
        
        
        obj_features = F.relu(self.objective_embed(objectives))
        
        
        num_nodes = x.size(0)
        obj_features_expanded = obj_features.unsqueeze(0).expand(num_nodes, -1)
        
        
        combined_features = torch.cat([x, obj_features_expanded], dim=1)
        
        
        x = F.relu(self.fc1(combined_features))
        x = F.relu(self.fc2(x))
        
        alpha = F.softplus(self.alpha_head(x)) + 1.0
        beta = F.softplus(self.beta_head(x)) + 1.0
        
        return alpha.squeeze(-1), beta.squeeze(-1)
    
    def get_param_count(self):
        """Get total number of parameters"""
        return sum(p.numel() for p in self.parameters())

class PSL_GCN_Agent:
    """PSL-MORL agent with GCN policy networks"""
    def __init__(self, models, env, mean_demand, num_objectives=3, batch_size=64):
        self.env = env
        self.models = models
        self.mean_demand = np.array(mean_demand, dtype=np.float32)
        self.num_objectives = num_objectives
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_archive_size = 200
        self.training_log = {
            'episode': [],
            'cost_reward': [],
            'route_balance': [],
            'parcel_balance': [],
            'hypervolume': [],
            'archive_size': [],
            
            'hyper_loss': [],
            'policy_loss': [],
            'avg_reward': []
        }

        
        self.base_policy = GCNPolicyBase(
            input_dim=1,
            fc1_dim=128,
            fc2_dim=64,
            hidden_dim=64,
            num_objectives=num_objectives
        ).to(self.device)
        
        
        param_count = self.base_policy.get_param_count()
        
        
        self.hypernetwork = GCNHyperNetwork(
            preference_dim=num_objectives,
            target_network_params=param_count,
            hidden_dim=256
        ).to(self.device)
        
        
        self.primary_policy = GCNPolicyBase(
            input_dim=1,
            fc1_dim=128,
            fc2_dim=64,
            hidden_dim=64,
            num_objectives=num_objectives
        ).to(self.device)
        
        
        self.replay_buffer = ReplayBuffer(
            capacity=10000)
        
        
        self.hyper_optimizer = optim.Adam(self.hypernetwork.parameters(), lr=1e-4)
        self.policy_optimizer = optim.Adam(self.primary_policy.parameters(), lr=1e-4)
        
        
        self.pareto_archive = []
        
    def _sample_preferences(self, batch_size=1, episode=None):
        """Enhanced preference sampling for better exploration"""
        if episode is None:
            episode = 0

        preferences = []
        progress = min(episode / 1000.0, 1.0)

        for _ in range(batch_size):
            rand_val = np.random.random()

            if rand_val < 0.3:  
                corner_idx = np.random.randint(0, self.num_objectives)
                pref = np.full(self.num_objectives, 0.05)
                pref[corner_idx] = 0.9

            elif rand_val < 0.6:  
                alpha = [0.5, 2.0, 1.5]  
                pref = np.random.dirichlet(alpha)

            elif rand_val < 0.8:  
                pref = np.random.dirichlet([1.0] * self.num_objectives)

            else:  
                pref = np.random.random(self.num_objectives)
                pref = pref / pref.sum()

            preferences.append(pref)

        return torch.tensor(np.array(preferences), dtype=torch.float32, device=self.device)

    
    def _select_action(self, state, preference, training=True, exploration_noise=0.1):
        """Select action using preference-conditioned policy"""
        
        generated_params = self.hypernetwork(preference)
        param_dict = self._params_to_dict(generated_params, self.base_policy)
        
        
        primary_dict = {name: param for name, param in self.primary_policy.named_parameters()}
        
        
        fused_params = {}
        for name in param_dict:
            fused_params[name] = 0.5 * primary_dict[name] + 0.5 * param_dict[name]
        
        
        node_features = self._state_to_node_features(state).to(self.device)
        
        
        alpha, beta = functional_call(
            self.base_policy,
            fused_params,
            args=(
                node_features, 
                self.env.edge_index.to(self.device), 
                preference.to(self.device)
            )
        )
        
        alpha = torch.clamp(alpha, 0.5, 10.0)
        beta = torch.clamp(beta,  0.5, 10.0)
 
        
        if training:
            dist = torch.distributions.Beta(alpha, beta)
            raw_actions = dist.sample()

            if exploration_noise > 0:
                noise = torch.normal(0, exploration_noise, size=raw_actions.shape).to(self.device)
                raw_actions = torch.clamp(raw_actions + noise, 0.01, 0.99) 

            
            actions = raw_actions * self.base_policy.max_action
            
            
            raw_log_probs = dist.log_prob(raw_actions)
            log_probs = raw_log_probs - torch.log(torch.tensor(self.base_policy.max_action))
            log_probs = log_probs.detach().cpu().numpy()

        else:
            
            with torch.no_grad():
                
                alpha_stable = torch.clamp(alpha, min=1.0, max=10.0)
                beta_stable = torch.clamp(beta, min=1.0, max=10.0)

                
                raw_actions = alpha_stable / (alpha_stable + beta_stable)
                actions = raw_actions * self.base_policy.max_action
                log_probs = None

        
        

        
        return actions.detach().cpu().numpy(), log_probs

    def _params_to_dict(self, flat_params, model):
        """将平面参数向量转换为参数字典"""
        param_dict = {}
        start_idx = 0
        for name, param in model.named_parameters():
            num_elements = param.numel()
            param_slice = flat_params[start_idx:start_idx + num_elements]
            param_dict[name] = param_slice.view(param.shape)
            start_idx += num_elements
        return param_dict
    
    def _update_networks(self):
        """更新超网络和主策略网络，包含Pareto档案引导"""
        if len(self.replay_buffer) < self.batch_size:
            return

        
        batch = self.replay_buffer.sample(self.batch_size)
        states = batch['states']
        actions = batch['actions']
        rewards = batch['rewards']
        next_states = batch['next_states']
        dones = batch['dones']
        log_probs = batch['log_probs']
        preferences = batch['preferences']

        
        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.float32, device=self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        log_probs = torch.tensor(log_probs, dtype=torch.float32, device=self.device)
        preferences = torch.tensor(preferences, dtype=torch.float32, device=self.device)

        
        scalarized_rewards = (rewards * preferences).sum(dim=1)
        
        advantages = scalarized_rewards - scalarized_rewards.mean()
        
        entropy_weight = 0.01
        c = torch.as_tensor(self.base_policy.max_action + 1e-8, device=self.device)  
        edge_idx = self.env.edge_index.to(self.device)

        
        hyper_loss = 0
        entropy_loss = 0

        for i in range(len(states)):
            
            generated_params = self.hypernetwork(preferences[i])
            param_dict = self._params_to_dict(generated_params, self.base_policy)

            
            primary_dict = {}
            for name, param in self.primary_policy.named_parameters():
                primary_dict[name] = param.detach()  

            
            fused_params = {}
            for name in param_dict:
                fused_params[name] = 0.5 * primary_dict[name] + 0.5 * param_dict[name]

            
            node_features = self._state_to_node_features(states[i]).to(self.device)

            
            alpha, beta = functional_call(
                self.base_policy,
                fused_params,
                (node_features, self.env.edge_index.to(self.device), preferences[i])
            )
            
            alpha = torch.clamp(alpha, 0.5, 10.0)
            beta = torch.clamp(beta,  0.5, 10.0)
            
            
            dist = torch.distributions.Beta(alpha, beta)
            
            
            raw = torch.clamp(actions[i] / c, 1e-6, 1 - 1e-6)
            current_log_probs = dist.log_prob(raw) - torch.log(c)

            entropy = dist.entropy().sum()
            entropy_loss += entropy
            hyper_loss += -(current_log_probs.sum()) * advantages[i]

        hyper_loss -= entropy_weight * entropy_loss

        
        pareto_solution = None

        
        if self.pareto_archive:
            pareto_solution = random.choice(self.pareto_archive)
            pareto_hyper_state = pareto_solution['hypernetwork_state']

            pareto_loss = 0
            for name, param in self.hypernetwork.named_parameters():
                pareto_param = pareto_hyper_state[name].to(self.device)
                pareto_loss += F.mse_loss(param, pareto_param)

            hyper_loss += 0.1 * pareto_loss

        
        self.hyper_optimizer.zero_grad()
        hyper_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.hypernetwork.parameters(), 0.5)
        self.hyper_optimizer.step()

        
        policy_loss = 0
        policy_entropy_loss = 0

        
        for i in range(len(states)):
            
            node_features = self._state_to_node_features(states[i]).to(self.device)

            
            alpha, beta = self.primary_policy(
                node_features,
                self.env.edge_index.to(self.device),
                preferences[i]
            )
            alpha = torch.clamp(alpha, 0.5, 10.0)
            beta = torch.clamp(beta,  0.5, 10.0)
            
            
            dist = torch.distributions.Beta(alpha, beta)
            
            raw = torch.clamp(actions[i] / c, 1e-6, 1 - 1e-6)
            current_log_probs = dist.log_prob(raw) - torch.log(c)

            entropy = dist.entropy().sum()
            policy_entropy_loss += entropy

            
            loss = -current_log_probs.sum() * scalarized_rewards[i]
            policy_loss += loss

        policy_loss -= entropy_weight * policy_entropy_loss

        
        if self.pareto_archive:
            
            if 'pareto_solution' not in locals():
                pareto_solution = random.choice(self.pareto_archive)

            pareto_policy_state = pareto_solution['primary_policy_state']
            pareto_loss = 0
            for name, param in self.primary_policy.named_parameters():
                pareto_param = pareto_policy_state[name].to(self.device)
                pareto_loss += F.mse_loss(param, pareto_param)

            policy_loss += 0.1 * pareto_loss

        
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.primary_policy.parameters(), 0.5)
        self.policy_optimizer.step()

        return hyper_loss.item(), policy_loss.item(), scalarized_rewards.mean().item()
    
    def train(self, plot_filename, model_path, log_path, total_episodes=1000):
        """Training loop following PSL-MORL algorithm"""
        for episode in range(total_episodes):
            exploration_noise = max(0.05, 0.2 * (1 - episode / total_episodes))
            demand_t,_,_,_ = SAA_func(self.models[1], self.models, 1,1) 
            state, _ = self.env.reset(demand_t)
            done = False
            step_total_cost = 0
            step_route_rewards = []  
            step_parcel_rewards = []  
            
            step = 0

            while not done:
                current_pref = self._sample_preferences(1).squeeze(0)
                action, log_probs = self._select_action(state, current_pref, training=True, exploration_noise=exploration_noise)
                
                
                next_state, reward_vec, done, info = self.env.step(action)

                step_total_cost += reward_vec[0]
                step_route_rewards.append(reward_vec[1])
                step_parcel_rewards.append(reward_vec[2])
                
                
                self.replay_buffer.add(
                    state, action, reward_vec, next_state, done, log_probs, current_pref
                )
                
                
                if len(self.replay_buffer) >= self.batch_size:
                    hyper_loss, policy_loss, avg_reward = self._update_networks()  
                    self.training_log['hyper_loss'].append(hyper_loss)
                    self.training_log['policy_loss'].append(policy_loss)
                    self.training_log['avg_reward'].append(avg_reward)
                else:
                    
                    self.training_log['hyper_loss'].append(None)
                    self.training_log['policy_loss'].append(None)
                    self.training_log['avg_reward'].append(None)
                
                state = next_state
                step += 1
                
            cost_metric = step_total_cost/ self.env.t_max
            route_metric = np.mean(step_route_rewards)
            parcel_metric = np.mean(step_parcel_rewards)
            episode_rewards = np.array([cost_metric, route_metric, parcel_metric])
            
            
            self._update_pareto_archive(episode_rewards)
            
            
            hv = self._calculate_hypervolume()

            
            self.training_log['episode'].append(episode)
            self.training_log['cost_reward'].append(episode_rewards[0])
            self.training_log['route_balance'].append(episode_rewards[1])
            self.training_log['parcel_balance'].append(episode_rewards[2])
            self.training_log['hypervolume'].append(hv)
            self.training_log['archive_size'].append(len(self.pareto_archive))

            
            if episode % 100 == 0:
                
                hyper_loss = self.training_log['hyper_loss'][-1] if self.training_log['hyper_loss'][-1] else "N/A"
                policy_loss = self.training_log['policy_loss'][-1] if self.training_log['policy_loss'][-1] else "N/A"
                avg_reward = self.training_log['avg_reward'][-1] if self.training_log['avg_reward'][-1] else "N/A"

                print(f"Episode {episode}: "
                      f"Cost={cost_metric:.4f}, "
                      f"Route_avg={route_metric:.4f}, "
                      f"Parcel_avg={parcel_metric:.4f}, "
                      f"HV={hv:.4f}, "
                      f"Archive={len(self.pareto_archive)}")
                
                self._plot_training_progress(filename=plot_filename)
                torch.save(self.hypernetwork.state_dict(), f'{model_path}/hypernetwork.pth')
                torch.save(self.primary_policy.state_dict(), f'{model_path}/primary_policy.pth')
                torch.save(self.base_policy.state_dict(), f'{model_path}/base_policy.pth')

                
                
                
                with open(log_path, 'wb') as f:
                    pickle.dump(self.training_log, f)


    
    
    
    

    
    
    
    
    

    
    
    
    
    
        
    
    
    

    def _calculate_hypervolume(self, ref_point=None):
        """?pareto_archive 已保证非支配的前提下，快速计?HV（最小化约定?""
        if not getattr(self, "pareto_archive", None):
            return 0.0

        
        F_max = np.array([sol['rewards'] for sol in self.pareto_archive], dtype=float)
        if F_max.ndim != 2 or F_max.shape[0] == 0:
            return 0.0

        
        F = -F_max
        
        
        F = np.where(np.isfinite(F), F, 0.0)

        
        m = F.shape[1]
        if ref_point is None:
            
            ref = np.full(m, 1.1, dtype=float)
            
            ref = np.maximum(ref, np.max(F, axis=0) + 1e-6)
        else:
            ref = np.asarray(ref_point, dtype=float)
            if ref.shape != (m,):
                raise ValueError(f"ref_point 维度应为 {(m,)}, 实际 {ref.shape}")
            
            ref = np.maximum(ref, np.max(F, axis=0) + 1e-9)

        
        hv_value = HV(ref_point=ref)(F)
        return float(hv_value)

    def _update_pareto_archive(self, rewards):
        """完全重写的Pareto档案更新函数"""
        
        if np.isnan(rewards).any() or np.isinf(rewards).any():
            print(f"Invalid rewards: {rewards}, skipping update")
            return
        
        
        is_duplicate = False
        for existing_sol in self.pareto_archive:
            if np.allclose(existing_sol['rewards'], rewards, atol=1e-6):
                is_duplicate = True
                
                break
        
        if is_duplicate:
            return  
        
        
        new_solution = {
            'rewards': rewards.copy(),
            'hypernetwork_state': copy.deepcopy(self.hypernetwork.state_dict()),
            'primary_policy_state': copy.deepcopy(self.primary_policy.state_dict())
        }
        
        
        temp_archive = self.pareto_archive.copy()
        temp_archive.append(new_solution)
        
        
        reward_matrix = np.array([sol['rewards'] for sol in temp_archive])
        
        
        non_dominated_indices = []
        for i, sol_i in enumerate(temp_archive):
            dominated = False
            for j, sol_j in enumerate(temp_archive):
                if i != j:
                    
                    if np.all(sol_j['rewards'] >= sol_i['rewards']) and np.any(sol_j['rewards'] > sol_i['rewards']):
                        dominated = True
                        break
            if not dominated:
                non_dominated_indices.append(i)
        
        
        self.pareto_archive = [temp_archive[i] for i in non_dominated_indices]
        
        
        self._prune_by_diversity(max_size=self.max_archive_size)

    def _prune_by_diversity(self, max_size):
        """改进的多样性修剪，减少激进程?""
        if len(self.pareto_archive) <= max_size:
            return
        
        
        points = np.array([sol['rewards'] for sol in self.pareto_archive])
        crowding_distances = np.zeros(len(points))
        
        for obj_idx in range(points.shape[1]):
            sorted_indices = np.argsort(points[:, obj_idx])
            
            
            crowding_distances[sorted_indices[0]] = float('inf')
            crowding_distances[sorted_indices[-1]] = float('inf')
            
            
            if len(sorted_indices) > 4:
                crowding_distances[sorted_indices[1]] = 1000  
                crowding_distances[sorted_indices[-2]] = 1000
            
            if len(sorted_indices) > 2:
                obj_range = points[sorted_indices[-1], obj_idx] - points[sorted_indices[0], obj_idx]
                if obj_range < 1e-8:
                    obj_range = 1.0
                    
                for i in range(1, len(sorted_indices)-1):
                    left = points[sorted_indices[i-1], obj_idx]
                    right = points[sorted_indices[i+1], obj_idx]
                    crowding_distances[sorted_indices[i]] += (right - left) / obj_range
        
        
        sorted_indices = np.argsort(-crowding_distances)
        
        
        boundary_indices = []
        for obj_idx in range(points.shape[1]):
            min_idx = np.argmin(points[:, obj_idx])
            max_idx = np.argmax(points[:, obj_idx])
            boundary_indices.extend([min_idx, max_idx])
        
        boundary_indices = list(set(boundary_indices))  
        
        
        selected_indices = boundary_indices.copy()
        remaining_slots = max_size - len(selected_indices)
        
        
        for idx in sorted_indices:
            if idx not in selected_indices and len(selected_indices) < max_size:
                selected_indices.append(idx)
        
        self.pareto_archive = [self.pareto_archive[i] for i in selected_indices[:max_size]]

        
    def get_best_solution(self, preference):
        """根据偏好获取最佳解"""
        if not self.pareto_archive:
            return None
        
        
        scalarized_values = [
            np.dot(sol['rewards'], preference.cpu().numpy())
            for sol in self.pareto_archive
        ]
        
        
        best_idx = np.argmax(scalarized_values)
        return self.pareto_archive[best_idx]
    
    def restore_solution(self, solution):
        """恢复特定解的策略状?""
        self.hypernetwork.load_state_dict(solution['hypernetwork_state'])
        self.primary_policy.load_state_dict(solution['primary_policy_state'])
    
    def _state_to_node_features(self, state):
        """Convert state to node features"""
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()
        
        client_dict = self.env.client_dict
        current_demands = state[1:]
        demand_ratios = current_demands / (self.mean_demand + 1e-8)
        
        
        
        
        
        
        
        
        
        node_features = np.asarray(demand_ratios, dtype=np.float32).reshape(-1, 1)  
        return torch.tensor(node_features, dtype=torch.float32)
    
    def _plot_training_progress(self, filename):
        fig = plt.figure(figsize=(18, 12))

        
        ax1 = plt.subplot(2, 3, 1)
        ax1.plot(self.training_log['episode'], self.training_log['cost_reward'], label='Cost', linewidth=2)
        ax1.set_title('Total Cost')
        ax1.grid(True, alpha=0.3)

        
        ax2 = plt.subplot(2, 3, 2)
        ax2.plot(self.training_log['episode'], self.training_log['route_balance'], label='Route', linewidth=2)
        ax2.set_title('Route Workload Balance')
        ax2.grid(True, alpha=0.3)

        
        ax3 = plt.subplot(2, 3, 3)
        ax3.plot(self.training_log['episode'], self.training_log['parcel_balance'], label='Parcel', linewidth=2)
        ax3.set_title('Parcel Workload Balance')
        ax3.grid(True, alpha=0.3)

        
        ax4 = plt.subplot(2, 3, 4)
        ax4.plot(self.training_log['episode'], self.training_log['hypervolume'], 'c-', linewidth=2)
        ax4.set_title('Hypervolume')
        ax4.grid(True, alpha=0.3)

        
        ax5 = plt.subplot(2, 3, 5)
        ax5.plot(self.training_log['episode'], self.training_log['archive_size'], 'y-', linewidth=2)
        ax5.set_title('Archive Size')
        ax5.grid(True, alpha=0.3)

        
        if self.pareto_archive:
            rewards = np.array([sol['rewards'] for sol in self.pareto_archive])
            ax6 = fig.add_subplot(2, 3, 6, projection='3d')
            scatter = ax6.scatter(rewards[:, 0], rewards[:, 1], rewards[:, 2], 
                                  c=range(len(rewards)), cmap='viridis', s=60)
            ax6.set_xlabel('Total Cost Efficiency')
            ax6.set_ylabel('Route Workload Balance')
            ax6.set_zlabel('Parcel Workload Balance')
            ax6.set_title('Pareto Front')

        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()

if __name__ == "__main__":
    period = 8
    simu_num = 200 
    global vehCapacity
    global regulartruck_num
    size_id = 1; density_id = 2
    models = {}
    for i in range(1,period+1):
        name = 'model' + str(i) 
        name = Model()
        name.model_id = i
        models[i] = name
    if size_id == 1:
        client_file = r'./client161.csv'
        depot_file = r'./depot161.csv'
        regulartruck_num = 18
        for m in models:
            models[m].regulartruck_num = regulartruck_num
    else:
        client_file = r'./client240.csv'
        depot_file = r'./depot240.csv'
        regulartruck_num = 30
        for m in models:
            models[m].regulartruck_num = regulartruck_num
    if density_id == 1:
        readCSVFile(client_file, depot_file, models,100)
        vehCapacity = 250 
        for m in models:
            models[m].vehCapacity = vehCapacity
            models[m].deliver_fee = 3
    elif density_id == 2:
        readCSVFile(client_file, depot_file, models,200,0) 
        vehCapacity = 500
        for m in models:
            models[m].vehCapacity = vehCapacity
            models[m].deliver_fee = 3
    else:
        readCSVFile(client_file, depot_file, models,300) 
        vehCapacity = 750
        for m in models:
            models[m].vehCapacity = vehCapacity
            models[m].deliver_fee = 3
                
    models_L = copy.deepcopy(models)
    train = True

    if train:
        models = copy.deepcopy(models_L)
        "PSL_GCN的延期策略，训练的时候是生成的随机数据（来训练更加稳健的策略网络?
        t_max = len(models)
        t = 1
        observation_num = len(models[1].client_dict)+1
        
        mean_demand = pickle.load(open(f"mean_demand({size_id}-{density_id}).pkl", "rb"))
        observation_num = len(models[1].client_dict)+1
        env= MO_PostponeEnv(t, t_max, models, observation_num)
        
        agent = PSL_GCN_Agent(
            models = models,
            env=env,
            mean_demand=mean_demand,
            num_objectives=3,batch_size=64
        )
        plot_filename=plot_filename = f'Training_models/{size_id}_{density_id}/PSL_GCN.png'
        model_path=f'Training_models/{size_id}_{density_id}/PSL_GCN'
        log_path=f'Training_models/{size_id}_{density_id}/training_log(PSL_GCN).pkl'
        
        for path in [plot_filename, log_path]:
            dir_path = os.path.dirname(path)
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)
        
        os.makedirs(model_path, exist_ok=True)
        agent.train(plot_filename, model_path, log_path)
    
    
