# Core Experiment: Multi-Period Delivery Network Optimization with Postponement (RL)

This folder is a streamlined standalone package for reproducing the core comparison:

- `PSL_GCN_Agent` (proposed)
- `PSL_MLP_Agent`
- Benchmark policies: `no_postpone`, `static_5%`, `static_15%`, `static_25%`

## Minimal Files Included

- `Run_experiment.py` (entry: train/eval/all)
- `benchmark_policies.py` (benchmark policies + evaluation)
- `core_utils.py` (model loading, Pareto-style evaluation, CSV export)
- `PSL_GCN.py`, `MORL_BM.py` (RL agents)
- `Postpone.py` (environment)
- `SAA.py`, `ENSGAII.py`, `GreedyS.py` (demand simulation + route solver)
- `common/pareto.py` (utility imported by `PSL_GCN.py`)
- Dataset: `client161.csv`, `depot161.csv`
- `requirements.txt`

## Installation

```bash
pip install -r requirements.txt
```

## Run

Train + evaluate:

```bash
python Run_experiment.py --mode all --size-id 1 --density-id 2
```

Train only:

```bash
python Run_experiment.py --mode train --size-id 1 --density-id 2
```

Evaluate only:

```bash
python Run_experiment.py --mode eval --size-id 1 --density-id 2 --eval-episodes 5
```

## Outputs

- Model checkpoints and logs in `Training_models/<size_id>_<density_id>/`
- Comparison results:
  - `size1_density2_comparison.pkl`
  - `size1_density2_comparison.csv`

## Notes

- `mean_demand(1-2).pkl` is loaded if present; otherwise generated automatically.
- The core package focuses on `size-id=1` (161 clients) for concise reproduction.
