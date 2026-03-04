import argparse
import copy
import os
import pickle
import random
from typing import Dict

import numpy as np
import torch

from ENSGAII import Model, readCSVFile
from MORL_BM import PSL_MLP_Agent
from PSL_GCN import PSL_GCN_Agent
from Postpone import MO_PostponeEnv
from SAA import SAA_func
from benchmark_policies import (
    NoPostponementPolicy,
    StaticPostponementPolicy,
    evaluate_benchmark_policy,
)
from core_utils import (
    evaluate_pareto_agent,
    export_all_results_to_csv,
    load_agent_model,
    sample_pref,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_models(period: int, size_id: int, density_id: int) -> Dict[int, Model]:
    models = {}
    for i in range(1, period + 1):
        m = Model()
        m.model_id = i
        models[i] = m

    if size_id != 1:
        raise ValueError("This core script is configured for size_id=1 (161 clients) only.")

    client_file = "./client161.csv"
    depot_file = "./depot161.csv"
    regulartruck_num = 20
    for m in models.values():
        m.regulartruck_num = regulartruck_num

    if density_id == 1:
        readCSVFile(client_file, depot_file, models, 100)
        veh_capacity = 258
    elif density_id == 2:
        readCSVFile(client_file, depot_file, models, 200, 0)
        veh_capacity = 515
    elif density_id == 3:
        readCSVFile(client_file, depot_file, models, 300)
        veh_capacity = 772
    else:
        raise ValueError("density_id must be one of {1, 2, 3}.")

    for m in models.values():
        m.vehCapacity = veh_capacity
        m.deliver_fee = 3

    return models


def load_or_create_mean_demand(models: Dict[int, Model], size_id: int, density_id: int, simu_num: int):
    cache_path = f"mean_demand({size_id}-{density_id}).pkl"
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    _, _, mean_demand, _ = SAA_func(models[1], models, 1, simu_num)
    with open(cache_path, "wb") as f:
        pickle.dump(mean_demand, f)
    return mean_demand


def build_env(models: Dict[int, Model], train: bool) -> MO_PostponeEnv:
    t = 1
    t_max = len(models)
    observation_num = len(models[1].client_dict) + 1
    return MO_PostponeEnv(t, t_max, models, observation_num, train)


def train_agents(models: Dict[int, Model], env: MO_PostponeEnv, mean_demand, output_root: str, batch_size: int) -> None:
    agents = {
        "PSL_GCN": PSL_GCN_Agent,
        "PSL_MLP": PSL_MLP_Agent,
    }

    for name, agent_cls in agents.items():
        local_models = copy.deepcopy(models)
        agent = agent_cls(
            models=local_models,
            env=env,
            mean_demand=mean_demand,
            num_objectives=3,
            batch_size=batch_size,
        )

        model_dir = os.path.join(output_root, name)
        plot_path = os.path.join(output_root, f"{name}.png")
        log_path = os.path.join(output_root, f"training_log({name}).pkl")

        os.makedirs(model_dir, exist_ok=True)
        agent.train(plot_path, model_dir, log_path)


def evaluate_all(
    models: Dict[int, Model],
    env: MO_PostponeEnv,
    mean_demand,
    output_root: str,
    eval_episodes: int,
    result_prefix: str,
):
    demand_t, _, _, _ = SAA_func(models[1], models, 1, 1)

    results = {}
    custom_policies = {
        "no_postpone": NoPostponementPolicy(),
        "static_5%": StaticPostponementPolicy(mean_demand, 0.05),
        "static_15%": StaticPostponementPolicy(mean_demand, 0.15),
        "static_25%": StaticPostponementPolicy(mean_demand, 0.25),
    }

    for name, policy in custom_policies.items():
        results[name] = evaluate_benchmark_policy(
            policy,
            env,
            demand_t,
            num_episodes=eval_episodes,
            print_freq=max(1, eval_episodes // 2),
        )

    pref = sample_pref()
    learned_agents = {
        "PSL_GCN_Agent": "PSL_GCN",
        "PSL_MLP_Agent": "PSL_MLP",
    }

    for agent_name, folder in learned_agents.items():
        model_path = os.path.join(output_root, folder) + os.sep
        if not os.path.exists(model_path):
            print(f"[WARN] Skip {agent_name}: model path not found -> {model_path}")
            continue

        agent = load_agent_model(agent_name, model_path, env, mean_demand, models)
        results[agent_name] = evaluate_pareto_agent(
            agent,
            env,
            demand_t,
            pref,
            num_episodes=eval_episodes,
            print_freq=max(1, eval_episodes // 2),
        )

    all_results = {result_prefix: results}

    pkl_path = f"{result_prefix}_comparison.pkl"
    csv_path = f"{result_prefix}_comparison.csv"

    with open(pkl_path, "wb") as f:
        pickle.dump(all_results, f)
    export_all_results_to_csv(all_results, csv_path)

    print(f"Saved: {pkl_path}")
    print(f"Saved: {csv_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Core reproducible experiment for PSL_GCN_Agent vs PSL_MLP_Agent and benchmark policies."
    )
    parser.add_argument("--mode", choices=["train", "eval", "all"], default="all")
    parser.add_argument("--period", type=int, default=8)
    parser.add_argument("--size-id", type=int, default=1)
    parser.add_argument("--density-id", type=int, default=2)
    parser.add_argument("--simu-num", type=int, default=200, help="Simulation count used when mean demand cache does not exist.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    models = build_models(args.period, args.size_id, args.density_id)
    mean_demand = load_or_create_mean_demand(models, args.size_id, args.density_id, args.simu_num)

    output_root = os.path.join("Training_models", f"{args.size_id}_{args.density_id}")
    os.makedirs(output_root, exist_ok=True)

    if args.mode in ("train", "all"):
        train_env = build_env(models, train=True)
        train_agents(models, train_env, mean_demand, output_root, args.batch_size)

    if args.mode in ("eval", "all"):
        eval_env = build_env(models, train=False)
        result_prefix = f"size{args.size_id}_density{args.density_id}"
        evaluate_all(models, eval_env, mean_demand, output_root, args.eval_episodes, result_prefix)


if __name__ == "__main__":
    main()
