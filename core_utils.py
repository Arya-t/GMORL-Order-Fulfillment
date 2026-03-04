import csv
import os

import numpy as np
import torch

from MORL_BM import PSL_MLP_Agent
from PSL_GCN import PSL_GCN_Agent


def sample_pref(batch_size: int = 1, num_objectives: int = 3, alpha: float = 1.0, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dist = torch.distributions.Dirichlet(torch.full((num_objectives,), alpha, device=device))
    prefs = dist.sample((batch_size,))
    return prefs.float()


def export_all_results_to_csv(all_results, csv_file_path: str):
    all_metrics = set()
    for param_group in all_results.values():
        for res in param_group.values():
            all_metrics.update(res.keys())
    all_metrics = sorted(all_metrics)

    with open(csv_file_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Parameter_Group", "Policy/Agent"] + all_metrics)

        for param_group_name, policies in all_results.items():
            for policy_name, metrics in policies.items():
                row = [param_group_name, policy_name]
                for metric in all_metrics:
                    value = metrics.get(metric, "")
                    if isinstance(value, (list, tuple, np.ndarray)):
                        value = ",".join([str(x) for x in value])
                    row.append(value)
                writer.writerow(row)


def load_agent_model(agent_name: str, model_path: str, env, mean_demand, models, num_objectives: int = 3, batch_size: int = 64):
    if agent_name == "PSL_GCN_Agent":
        agent = PSL_GCN_Agent(models=models, env=env, mean_demand=mean_demand, num_objectives=num_objectives, batch_size=batch_size)
    elif agent_name == "PSL_MLP_Agent":
        agent = PSL_MLP_Agent(models=models, env=env, mean_demand=mean_demand, num_objectives=num_objectives, batch_size=batch_size)
    else:
        raise ValueError(f"Unsupported agent name: {agent_name}")

    save_dir = os.path.dirname(model_path)
    agent.hypernetwork.load_state_dict(torch.load(os.path.join(save_dir, "hypernetwork.pth")))
    agent.primary_policy.load_state_dict(torch.load(os.path.join(save_dir, "primary_policy.pth")))
    agent.base_policy.load_state_dict(torch.load(os.path.join(save_dir, "base_policy.pth")))
    return agent


def evaluate_pareto_agent(agent, env, demand_t, current_pref, num_episodes: int = 10, print_freq: int = 2):
    candidates = []

    for ep in range(num_episodes):
        state, _ = env.reset(demand_t)
        done = False

        nor_total_cost = 0.0
        nor_route_rewards = []
        nor_parcel_rewards = []

        episode_total_cost = 0.0
        episode_route_imbalance = []
        episode_parcel_imbalance = []
        episode_postpone_cost = 0.0
        episode_distribution_cost = 0.0
        episode_CO2_cost = 0.0
        episode_additional_cost = 0.0
        episode_loading_rate = []

        pref = current_pref.squeeze(0)

        while not done:
            action, _ = agent._select_action(state, pref, training=False, exploration_noise=0.1)
            next_state, reward_vec, done, info = env.step(action)

            nor_total_cost += reward_vec[0]
            nor_route_rewards.append(reward_vec[1])
            nor_parcel_rewards.append(reward_vec[2])

            episode_total_cost += info["total_cost"]
            episode_route_imbalance.append(info["route_imbalance"])
            episode_parcel_imbalance.append(info["parcel_imbalance"])
            episode_postpone_cost += info["postpone_cost"]
            episode_distribution_cost += info["distribution_cost"]
            episode_CO2_cost += info["CO2_cost"]
            episode_additional_cost += info["additional_cost"]
            episode_loading_rate.append(info["loading_rate"])

            state = next_state

        nor_cost_metric = nor_total_cost / env.t_max
        nor_route_metric = float(np.mean(nor_route_rewards)) if nor_route_rewards else 0.0
        nor_parcel_metric = float(np.mean(nor_parcel_rewards)) if nor_parcel_rewards else 0.0
        episode_rewards = np.array([nor_cost_metric, nor_route_metric, nor_parcel_metric], dtype=float)

        metrics = {
            "total_cost": episode_total_cost,
            "route_imbalance": float(np.max(episode_route_imbalance)) if episode_route_imbalance else 0.0,
            "parcel_imbalance": float(episode_parcel_imbalance[-1]) if episode_parcel_imbalance else 0.0,
            "postpone_cost": episode_postpone_cost,
            "distribution_cost": episode_distribution_cost,
            "CO2_cost": episode_CO2_cost,
            "additional_cost": episode_additional_cost,
            "loading_rate": float(np.mean(episode_loading_rate)) if episode_loading_rate else 0.0,
        }

        candidates.append({"reward": episode_rewards, "metrics": metrics})

        if ep % max(1, print_freq) == 0:
            print(
                f"[Pareto Eval] Episode {ep}: "
                f"Total_Cost={metrics['total_cost']:.4f}, "
                f"Route_Imb={metrics['route_imbalance']:.4f}, "
                f"Parcel_Imb={metrics['parcel_imbalance']:.4f}"
            )

    rewards = np.vstack([c["reward"] for c in candidates])

    if isinstance(current_pref, torch.Tensor):
        pref = current_pref.detach().cpu().numpy().reshape(-1)
    else:
        pref = np.asarray(current_pref, dtype=float).reshape(-1)

    scores = rewards @ pref
    best_idx = int(np.argmax(scores))

    best_result = candidates[best_idx]["metrics"].copy()
    best_result["reward"] = candidates[best_idx]["reward"].copy()
    best_result["picked_episode_index"] = best_idx
    return best_result
