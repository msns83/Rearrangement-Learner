# MAJ: Neural-Heuristic Rearrangement Planner

MAJ is the practical, non-optimal learned planner next to BARG.

- BARG uses learned ordering plus an analytical proof mechanism.
- MAJ uses a neural cost-to-go estimate and limited buffer generation to find
  good plans quickly.
- MAJ **never claims global optimality**, even if its returned plan happens to
  match an optimal one.

The environment still computes all geometry and rejects invalid placements.
The neural network only decides which search state MAJ should explore next.

## Simple flow

```text
small exact teacher problems
        ↓
state and exact remaining-cost labels
        ↓
train MAJHeuristicNet
        ↓
save maj_heuristic.pt
        ↓
load checkpoint and run MAJ
```

MAJ reuses the exact/bounded dataset format introduced for BARG. Only states
whose remaining cost was actually proven exact are used for MAJ regression.

## Smoke test

From the repository root:

```bash
PYTHONPATH=src python -m rearranger.planners.MAJ.data_generation \
  --output artifacts/maj/datasets/smoke.pt \
  --num-problems 2 --grid-size 4 4 \
  --min-objects 2 --max-objects 2 \
  --states-per-problem 3 --teacher-time-limit 3

PYTHONPATH=src python -m rearranger.planners.MAJ.train \
  --data artifacts/maj/datasets/smoke.pt \
  --output-dir artifacts/maj/checkpoints/smoke \
  --epochs 2 --device auto
```

This creates:

```text
artifacts/maj/checkpoints/smoke/
├── maj_heuristic.pt
└── training_summary.json
```

## Run MAJ

```python
from rearranger.planners.MAJ import MAJ

planner = MAJ(
    env,
    checkpoint="artifacts/maj/checkpoints/smoke/maj_heuristic.pt",
)
result = planner.solve(
    time_limit=5,
    buffers_per_object=8,
    heuristic_weight=1.5,
)

print(result.plan)
print(result.cost)
print(result.model_status)
print(result.optimality_proven)  # always False
```

If the checkpoint is missing, MAJ remains runnable with the analytical fallback
and reports `model_status="untrained-fallback"`. Use
`require_checkpoint=True` when a trained network is mandatory.

## Meaningful training

```bash
PYTHONPATH=src python -m rearranger.planners.MAJ.data_generation \
  --output artifacts/maj/datasets/train_2to3_grid7.pt \
  --num-problems 200 --grid-size 7 7 \
  --min-objects 2 --max-objects 3 \
  --states-per-problem 12 \
  --teacher-time-limit 30 --successor-time-limit 5 \
  --max-expansions 100000 --seed 3101

PYTHONPATH=src python -m rearranger.planners.MAJ.train \
  --data artifacts/maj/datasets/train_2to3_grid7.pt \
  --output-dir artifacts/maj/checkpoints/train_2to3_grid7 \
  --epochs 50 --batch-size 32 --learning-rate 3e-4 \
  --hidden-dim 64 --device auto --seed 3101
```

Then execute `src/AllPlannersVsMAJ.ipynb`. The notebook:

1. Runs every currently runnable algorithmic planner on the same selection
   problem.
2. Reports failures and exclusions explicitly.
3. Selects the best successful algorithmic planner by measured plan cost, then
   elapsed time.
4. Compares that selected planner with MAJ on separate fixed-seed problems.
5. Displays the measured result; it does not assume that MAJ wins.

## Current limitations

- Stationary, move-only scenes only.
- Temporary positions are analytically ranked and limited by
  `buffers_per_object`; they are not exhaustively generated.
- No lower bound, optimality gap, or proof is reported.
- Real improvement over an algorithmic baseline depends on representative
  training data and must be established by the comparison notebook.

