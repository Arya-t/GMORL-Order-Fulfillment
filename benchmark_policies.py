from abc import ABC, abstractmethod

import numpy as np


class BenchmarkPolicy(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def get_action(self, state: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class NoPostponementPolicy(BenchmarkPolicy):
    def __init__(self):
        super().__init__("No_Postponement")

    def get_action(self, state: np.ndarray) -> np.ndarray:
        num_hubs = len(state) - 1
        return np.zeros(num_hubs, dtype=np.float32)


class StaticPostponementPolicy(BenchmarkPolicy):
    def __init__(self, mean_demand, postpone_rate: float = 0.05, max_action: float = 0.25):
        super().__init__(f"Static_Postponement_{int(postpone_rate * 100)}%")
        self.postpone_rate = postpone_rate
        self.mean_demand = np.array(mean_demand, dtype=np.float32)
        self.max_action = max_action

    def get_action(self, state: np.ndarray) -> np.ndarray:
        t = int(state[0])
        num_hubs = len(state) - 1
        if t in (2, 6):
            action = np.full(num_hubs, self.postpone_rate, dtype=np.float32)
            return np.clip(action, 0.0, self.max_action)
        return np.zeros(num_hubs, dtype=np.float32)


def evaluate_benchmark_policy(policy, env, demand_t, num_episodes: int = 1, print_freq: int = 1):
    records = {
        "total_cost": [],
        "route_imbalance": [],
        "parcel_imbalance": [],
        "postpone_cost": [],
        "distribution_cost": [],
        "CO2_cost": [],
        "additional_cost": [],
        "loading_rate": [],
    }

    for ep in range(num_episodes):
        state, _ = env.reset(demand_t)
        done = False

        episode_total_cost = 0.0
        episode_route_imbalance = []
        episode_parcel_imbalance = []
        episode_postpone_cost = 0.0
        episode_distribution_cost = 0.0
        episode_CO2_cost = 0.0
        episode_additional_cost = 0.0
        episode_loading_rate = []

        while not done:
            action = policy.get_action(state)
            next_state, _, done, info = env.step(action)

            episode_total_cost += info["total_cost"]
            episode_route_imbalance.append(info["route_imbalance"])
            episode_parcel_imbalance.append(info["parcel_imbalance"])
            episode_postpone_cost += info["postpone_cost"]
            episode_distribution_cost += info["distribution_cost"]
            episode_CO2_cost += info["CO2_cost"]
            episode_additional_cost += info["additional_cost"]
            episode_loading_rate.append(info["loading_rate"])

            state = next_state

        metrics = {
            "total_cost": episode_total_cost,
            "route_imbalance": float(np.mean(episode_route_imbalance)) if episode_route_imbalance else 0.0,
            "parcel_imbalance": float(episode_parcel_imbalance[-1]) if episode_parcel_imbalance else 0.0,
            "postpone_cost": episode_postpone_cost,
            "distribution_cost": episode_distribution_cost,
            "CO2_cost": episode_CO2_cost,
            "additional_cost": episode_additional_cost,
            "loading_rate": float(np.mean(episode_loading_rate)) if episode_loading_rate else 0.0,
        }

        for k, v in metrics.items():
            records[k].append(v)

        if ep % max(1, print_freq) == 0:
            print(
                f"[{policy.name}] Episode {ep}: "
                f"Total_Cost={metrics['total_cost']:.4f}, "
                f"Route_Imb={metrics['route_imbalance']:.4f}, "
                f"Parcel_Imb={metrics['parcel_imbalance']:.4f}"
            )

    return {k: float(np.mean(v)) for k, v in records.items()}
