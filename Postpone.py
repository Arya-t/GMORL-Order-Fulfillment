                       

                       

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import ENSGAII,GreedyS
import copy
from typing import Dict, Any, Tuple, Optional
import torch as T

def create_edge_index(distance_matrix, num_neighbors=2):
            
    edges = []

                           
    nodes = set()
    for (hub1, hub2), distance in distance_matrix.items():
                                             
        if isinstance(hub1, int) and isinstance(hub2, int):              
            nodes.add(hub1)
            nodes.add(hub2)

                  
    for node in nodes:
                            
        distances = [(neighbor, distance) for (hub1, neighbor), distance in distance_matrix.items() 
                     if hub1 == node and isinstance(neighbor, int)]
        
                         
        distances = sorted(distances, key=lambda x: x[1])
        nearest_neighbors = distances[:num_neighbors]

               
        for neighbor, _ in nearest_neighbors:
            edges.append([node - 1, neighbor - 1])                    
            edges.append([neighbor - 1, node - 1])            

                      
    edge_index = T.tensor(edges, dtype=T.long).t().contiguous()
    return edge_index

class MO_PostponeEnv(gym.Env):
    metadata = {
    'render_modes': ['human', 'rgb_array'],
    'render_fps': 2
    }

    def __init__(self, t0, t_max, models, observation_num, train=True):
        super().__init__()
        
              
        self.t0 = t0
        self.t_max = t_max
        self.models = copy.deepcopy(models)
        self.edge_index = create_edge_index(models[1].distance_matrix, num_neighbors=models[1].k)
        self.observation_num = observation_num
        self.client_dict = copy.deepcopy(self.models[1].client_dict)
        self.demand_t = {}
        self.running_min = None
        self.running_max = None
        self.stats_count = 0
        self.train = train
        n_actions = observation_num - 1

                               
        self.observation_space = spaces.Box(
            low=np.array([self.t0] + [0]*(observation_num-1), dtype=np.float32),
            high=np.array([self.t_max] + [400]*(observation_num-1), dtype=np.float32),
            dtype=np.float32
        )
        
                         
        self.action_space = spaces.Box(
            low=0.0, 
            high=1.0, 
            shape=(n_actions,),                                 
            dtype=np.float32
        )
        
                        
        self.reward_space = spaces.Box(
            low=np.array([0, 0, 0], dtype=np.float32),
            high=np.array([1, 1, 1], dtype=np.float32),
            shape=(3,),
            dtype=np.float32
        )
        
               
        self.state = np.zeros(observation_num)
        self.next_state = np.zeros(observation_num)
        self.counts = 0
        
                
        self.all_demands = []
        self.route_imbalances = []
        self.node_history = {}
        
    def reset(self, demand_t, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        
               
        self.client_dict = copy.deepcopy(self.models[1].client_dict)
        self.demand_t = copy.deepcopy(demand_t)
        self.state[0] = self.t0
        self.state[1:] = [v.demand for v in self.client_dict.values()]
        self.counts = 0
        self.all_demands = []
        self.route_imbalances = []
        self.node_history = {}
        for i, node_id in enumerate(self.client_dict.keys()):
                         
            self.node_history[node_id] = [self.state[i]]
        
        info = {
            "step": 0,
            "t": self.t0,
            "demands": self.state[1:].tolist()
        }
        
        return self.state, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool, bool, Dict]:
                   
        t = int(self.state[0])
        demands = self.state[1:].copy()
        postpone_cost = 0
        total_cost = 0
        
        if t < self.t_max:
        
                       
            fee_po = self.models[1].deliver_fee * self.models[1].discount                     

            for i in range(len(demands)): 
                delay_num = action[i] * demands[i]
                postpone_cost += fee_po * delay_num
                demands[i] -= delay_num                                 
                self.client_dict[i+1].demand = demands[i]                                 
                self.demand_t[t+1][i+1] += delay_num                    

                             
        model_temp = copy.deepcopy(self.models[t])
        model_temp.client_dict = self.client_dict
        if self.train:
            s = GreedyS.Greedy_NSGAII(model_temp)
        else:
            s,_,_ = ENSGAII.im_NSGAII(model_temp,self.models, t, file=f"./Postpone-MO-Results/")
  
                    
                      
        distribution_cost = ENSGAII.Multi_Obj(s,model_temp)
                                                        
                                                
        total_cost = postpone_cost + distribution_cost
        
                
        CO2cost = s.cost_items[2]
        Addcost = s.cost_items[-1]
        load_rate = ENSGAII.Cal_loading_rate(s, model_temp)
        
                           
        route_imbalance, _ = ENSGAII.Cal_Workobj(s, model_temp)
        self.route_imbalances.append(route_imbalance)
                                                    
        
        for i, node_id in enumerate(self.client_dict.keys()):
            self.node_history[node_id].append(demands[i])
        
                           
        parcel_imbalance = self._compute_parcel_imbalance()
                                                      
        
        reward_vector = self.normalize_objectives(
        total_cost, route_imbalance, parcel_imbalance
        )
        
                   
        self.counts += 1
        next_t = t + 1 if t < self.t_max else t
        next_demands = [v for v in self.demand_t[next_t].values()]
        self.next_state = np.concatenate(([next_t], next_demands))
        
                   
        terminated = self.counts >= (self.t_max - self.t0 + 1)
        truncated = False
        
                 
        info = {
            "step": self.counts,
            "total_cost": float(total_cost),
            "route_imbalance": float(route_imbalance),
            "parcel_imbalance": float(parcel_imbalance),
            "postpone_cost": float(postpone_cost),
            "distribution_cost": float(distribution_cost),
            "CO2_cost": float(CO2cost),
            "additional_cost": float(Addcost),
            "loading_rate": float(load_rate),
            "action": action.tolist()
        }
        
                 
        self.state = self.next_state
        return self.next_state, reward_vector, terminated, info
    
    def normalize_objectives(self, total_cost, route_imbalance, max_parcel_cv):

                                
        current_values = np.array([total_cost, route_imbalance, max_parcel_cv])

                                                    
        self._update_running_stats(current_values)

                                                      
        normalized = np.zeros(3)

        for i, (value, min_val, max_val) in enumerate(zip(
            current_values, self.running_min, self.running_max
        )):
            if max_val > min_val:
                normalized[i] = (value - min_val) / (max_val - min_val)
            else:
                normalized[i] = 0.5                            

                                                
        normalized = np.clip(normalized, 0.01, 0.99)

                                                          
        return 1.0 -normalized                                   
    
    def _update_running_stats(self, values):
        if self.running_min is None or self.running_max is None:
                                                        
            self.running_min = values.copy()
            self.running_max = values.copy()
            self.stats_count = 1
        else:
            self.running_min = np.minimum(self.running_min, values)
            self.running_max = np.maximum(self.running_max, values)
            self.stats_count += 1

                                                                  
        alpha = 0.01                   
        if self.stats_count > 100:                        
            self.running_min = (1 - alpha) * self.running_min + alpha * values
            self.running_max = (1 - alpha) * self.running_max + alpha * values
    
    def _compute_parcel_imbalance(self) -> float:
        if not hasattr(self, 'node_history') or not self.node_history:
            return 0.0
        
        max_cv = 0.0             
        
        for node_id, demands in self.node_history.items():
            if len(demands) >= 2:
                mean_demand = np.mean(demands)
                if mean_demand > 1e-8:        
                    cv = np.std(demands) / mean_demand
                    if cv > max_cv:
                        max_cv = cv
        
        return min(max_cv, 3.0) 
    
    def render(self, mode: str = "human"):
        if mode == "human":
            t = int(self.state[0])
            total_demand = np.sum(self.state[1:])
            print(f"周期: {t}/{self.t_max}, 总需求: {total_demand}")
            if hasattr(self, 'route_imbalances') and self.route_imbalances:
                print(f"路由不均衡: {self.route_imbalances[-1]:.3f}")
            if hasattr(self, 'all_demands') and self.all_demands:
                print(f"包裹不均衡: {np.std(self.all_demands):.3f}")
    
    def close(self):
        pass


class MO_PostponeEnv_Customer(gym.Env):
    metadata = {
    'render_modes': ['human', 'rgb_array'],
    'render_fps': 2
    }

    def __init__(self, t0, t_max, models, observation_num, accep_func, train=True):
        super().__init__()
        
              
        self.t0 = t0
        self.t_max = t_max
        self.models = copy.deepcopy(models)
        self.edge_index = create_edge_index(models[1].distance_matrix, num_neighbors=models[1].k)
        self.observation_num = observation_num
        self.client_dict = copy.deepcopy(self.models[1].client_dict)
        self.demand_t = {}
        self.running_min = None
        self.running_max = None
        self.stats_count = 0
        self.train = train
        self.accep_rate = 1
        if accep_func == 'logistic':
            self.accep_rate = self.f_logistic(models[1].discount)
        elif accep_func == 'linear':
            self.accep_rate = self.f_linear(models[1].discount)
        else:
            self.accep_rate = self.f_piecewise(models[1].discount)
            
        n_actions = observation_num - 1

                               
        self.observation_space = spaces.Box(
            low=np.array([self.t0] + [0]*(observation_num-1), dtype=np.float32),
            high=np.array([self.t_max] + [400]*(observation_num-1), dtype=np.float32),
            dtype=np.float32
        )
        
                         
        self.action_space = spaces.Box(
            low=0.0, 
            high=1.0, 
            shape=(n_actions,),                                 
            dtype=np.float32
        )
        
                        
        self.reward_space = spaces.Box(
            low=np.array([0, 0, 0], dtype=np.float32),
            high=np.array([1, 1, 1], dtype=np.float32),
            shape=(3,),
            dtype=np.float32
        )
        
               
        self.state = np.zeros(observation_num)
        self.next_state = np.zeros(observation_num)
        self.counts = 0
        
                
        self.all_demands = []
        self.route_imbalances = []
        self.node_history = {}
    
    
                 
    def f_logistic(self, beta, k=25, theta=0.3):
        return 1.0 / (1.0 + np.exp(-k * (beta - theta)))

               
    def f_linear(self, beta, m=(0.95-0.1)/(0.5-0.1), b=0.1 - (0.95-0.1)/(0.5-0.1)*0.1):
        y = m * beta + b
        return np.clip(y, 0, 1)

    def f_piecewise(self, beta):
                      
        ACCEPT_TABLE = {
            0.10: 0.10,
            0.20: 0.20,
            0.30: 0.50,
            0.40: 0.80,
            0.50: 0.98,
        }
                                              
        key = round(beta, 2)
        if key in ACCEPT_TABLE:
            return ACCEPT_TABLE[key]
                
        keys = sorted(ACCEPT_TABLE.keys())
        if beta <= keys[0]: return ACCEPT_TABLE[keys[0]]
        if beta >= keys[-1]: return ACCEPT_TABLE[keys[-1]]
        for i in range(len(keys)-1):
            if keys[i] <= beta <= keys[i+1]:
                x0, y0 = keys[i], ACCEPT_TABLE[keys[i]]
                x1, y1 = keys[i+1], ACCEPT_TABLE[keys[i+1]]
                t = (beta - x0) / (x1 - x0)
                return y0 + t * (y1 - y0)
    
    
    def reset(self, demand_t, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        
               
        self.client_dict = copy.deepcopy(self.models[1].client_dict)
        self.demand_t = copy.deepcopy(demand_t)
        self.state[0] = self.t0
        self.state[1:] = [v.demand for v in self.client_dict.values()]
        self.counts = 0
        self.all_demands = []
        self.route_imbalances = []
        self.node_history = {}
        for i, node_id in enumerate(self.client_dict.keys()):
                         
            self.node_history[node_id] = [self.state[i]]
        
        info = {
            "step": 0,
            "t": self.t0,
            "demands": self.state[1:].tolist()
        }
        
        return self.state, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool, bool, Dict]:
                   
        t = int(self.state[0])
        demands = self.state[1:].copy()
        postpone_cost = 0
        total_cost = 0
        
        if t < self.t_max:
        
                       
            fee_po = self.models[1].deliver_fee * self.models[1].discount                     

            for i in range(len(demands)): 
                delay_num = action[i] * demands[i] * self.accep_rate
                postpone_cost += fee_po * delay_num
                demands[i] -= delay_num                                 
                self.client_dict[i+1].demand = demands[i]                                 
                self.demand_t[t+1][i+1] += delay_num                    

                             
        model_temp = copy.deepcopy(self.models[t])
        model_temp.client_dict = self.client_dict
        if self.train:
            s = GreedyS.Greedy_NSGAII(model_temp)
        else:
            s,_,_ = ENSGAII.im_NSGAII(model_temp,self.models, t, file=f"./Postpone-MO-Results/")
  
                    
                      
        distribution_cost = ENSGAII.Multi_Obj(s,model_temp)
                                                        
                                                
        total_cost = postpone_cost + distribution_cost
        
                
        CO2cost = s.cost_items[2]
        Addcost = s.cost_items[-1]
        load_rate = ENSGAII.Cal_loading_rate(s, model_temp)
        
                           
        route_imbalance, _ = ENSGAII.Cal_Workobj(s, model_temp)
        self.route_imbalances.append(route_imbalance)
                                                    
        
        for i, node_id in enumerate(self.client_dict.keys()):
            self.node_history[node_id].append(demands[i])
        
                           
        parcel_imbalance = self._compute_parcel_imbalance()
                                                      
        
        reward_vector = self.normalize_objectives(
        total_cost, route_imbalance, parcel_imbalance
        )
        
                   
        self.counts += 1
        next_t = t + 1 if t < self.t_max else t
        next_demands = [v for v in self.demand_t[next_t].values()]
        self.next_state = np.concatenate(([next_t], next_demands))
        
                   
        terminated = self.counts >= (self.t_max - self.t0 + 1)
        truncated = False
        
                 
        info = {
            "step": self.counts,
            "total_cost": float(total_cost),
            "route_imbalance": float(route_imbalance),
            "parcel_imbalance": float(parcel_imbalance),
            "postpone_cost": float(postpone_cost),
            "distribution_cost": float(distribution_cost),
            "CO2_cost": float(CO2cost),
            "additional_cost": float(Addcost),
            "loading_rate": float(load_rate),
            "action": action.tolist()
        }
        
                 
        self.state = self.next_state
        return self.next_state, reward_vector, terminated, info
    
    def normalize_objectives(self, total_cost, route_imbalance, max_parcel_cv):

                                
        current_values = np.array([total_cost, route_imbalance, max_parcel_cv])

                                                    
        self._update_running_stats(current_values)

                                                      
        normalized = np.zeros(3)

        for i, (value, min_val, max_val) in enumerate(zip(
            current_values, self.running_min, self.running_max
        )):
            if max_val > min_val:
                normalized[i] = (value - min_val) / (max_val - min_val)
            else:
                normalized[i] = 0.5                            

                                                
        normalized = np.clip(normalized, 0.01, 0.99)

                                                          
        return -normalized                                   
    
    def _update_running_stats(self, values):
        if self.running_min is None or self.running_max is None:
                                                        
            self.running_min = values.copy()
            self.running_max = values.copy()
            self.stats_count = 1
        else:
            self.running_min = np.minimum(self.running_min, values)
            self.running_max = np.maximum(self.running_max, values)
            self.stats_count += 1

                                                                  
        alpha = 0.01                   
        if self.stats_count > 100:                        
            self.running_min = (1 - alpha) * self.running_min + alpha * values
            self.running_max = (1 - alpha) * self.running_max + alpha * values
    
    def _compute_parcel_imbalance(self) -> float:
        if not hasattr(self, 'node_history') or not self.node_history:
            return 0.0
        
        max_cv = 0.0             
        
        for node_id, demands in self.node_history.items():
            if len(demands) >= 2:
                mean_demand = np.mean(demands)
                if mean_demand > 1e-8:        
                    cv = np.std(demands) / mean_demand
                    if cv > max_cv:
                        max_cv = cv
        
        return min(max_cv, 3.0) 
    
    def render(self, mode: str = "human"):
        if mode == "human":
            t = int(self.state[0])
            total_demand = np.sum(self.state[1:])
            print(f"周期: {t}/{self.t_max}, 总需求: {total_demand}")
            if hasattr(self, 'route_imbalances') and self.route_imbalances:
                print(f"路由不均衡: {self.route_imbalances[-1]:.3f}")
            if hasattr(self, 'all_demands') and self.all_demands:
                print(f"包裹不均衡: {np.std(self.all_demands):.3f}")
    
    def close(self):
        pass

