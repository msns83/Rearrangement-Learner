# BARG: Buffer-Ranked Anytime Rearrangement Graph Search

BARG is a move-only tabletop rearrangement planner. It combines two learned
ordering signals with an analytical proof queue:

- `BufferRankNet` scores every object center accepted by
  `EnvironmentManager.valid_center_mask()`. Invalid centers are hard-masked to
  `+inf`; the network cannot make an invalid action valid. A valid direct target
  move is always considered first.
- `HeuristicNet` shares an MLP across objects, mean/max pools the encodings, and
  predicts a non-negative residual above the analytical heuristic.
- The anchor queue uses only pickup cost plus direct object-to-target distance.
  Learned values never contribute to a lower bound or optimality certificate.

Partially expanded nodes retain their anchor priority while progressive
widening reveals lower-ranked buffers. Buffers are delayed, never deleted.
States are reopened whenever a smaller real `g` is found, and the state hash
includes the manipulator position.

## Search guarantees

- `mode="fast"`: returns the first solution. It is feasible but generally not
  certified optimal.
- `mode="anytime"`: alternates learned and anchor work, keeps the best solution
  as `UB`, and reports the current analytical `LB` and gap on timeout.
- `mode="proof"`: selects states by the anchor priority while retaining learned
  buffer ordering. It declares optimality only after all relevant ungenerated
  work is represented and `UB <= LB`.

These guarantees currently apply to stationary, move-only scenes. BARG rejects
initial, current, or target stacking relationships with a concise error. In a
collision-free move-only target, moving an already satisfied object is strictly
dominated, so the exhaustive action set contains every valid center for every
unfinished object. Mobile manipulation and learned support-object ranking are
future extensions.

Without checkpoints, BARG uses the environment's analytical buffer score and
the anchor heuristic. Results are labeled `untrained-fallback`.

## Quick smoke workflow

Run from the repository root:

```bash
PYTHONPATH=src python -m rearranger.planners.BARG.data_generation \
  --output artifacts/barg/datasets/smoke.pt \
  --num-problems 2 --grid-size 4 4 --min-objects 2 --max-objects 2 \
  --states-per-problem 3 --teacher-time-limit 3 --successor-time-limit 0.5

PYTHONPATH=src python -m rearranger.planners.BARG.train \
  --data artifacts/barg/datasets/smoke.pt \
  --output-dir artifacts/barg/checkpoints/smoke \
  --epochs 2 --batch-size 8 --device auto
```

Load checkpoints explicitly:

```python
from rearranger.planners.BARG import BARG

planner = BARG(
    env,
    buffer_checkpoint="artifacts/barg/checkpoints/smoke/buffer_rank.pt",
    heuristic_checkpoint="artifacts/barg/checkpoints/smoke/heuristic.pt",
)
result = planner.solve(time_limit=10, mode="anytime")
print(result.plan, result.cost, result.lower_bound, result.upper_bound)
print(result.optimality_gap, result.optimality_proven, result.model_status)
```

Missing paths fall back analytically with a warning. Pass
`require_checkpoints=True` to turn that into an actionable error.

## Meaningful training run

The exact teacher is intentionally slow. Start with 2–3 objects, then increase
the limits only after measuring generation time on the target machine:

```bash
PYTHONPATH=src python -m rearranger.planners.BARG.data_generation \
  --output artifacts/barg/datasets/train_2to3_grid7.pt \
  --num-problems 200 --grid-size 7 7 --min-objects 2 --max-objects 3 \
  --states-per-problem 12 --teacher-time-limit 30 \
  --successor-time-limit 5 --max-expansions 100000 --seed 1701

PYTHONPATH=src python -m rearranger.planners.BARG.train \
  --data artifacts/barg/datasets/train_2to3_grid7.pt \
  --output-dir artifacts/barg/checkpoints/train_2to3_grid7 \
  --epochs 50 --batch-size 32 --learning-rate 3e-4 \
  --buffer-hidden 32 --heuristic-hidden 64 --device auto --seed 1701
```

The generator stratifies easy, blocked, dense, and hard roots with deterministic
seeds. Train/validation/test assignment is by complete root problem. It gathers
optimal-path states, teacher-expanded alternatives, and buffer hard negatives.

## Artifact formats

Datasets are versioned PyTorch payloads (`.pt`) containing:

- root problem metadata, initial/target tensors, grid size, density, stratum,
  seed, split, and normalization information;
- full search states and state hashes;
- exact `V*` only when proven, otherwise separate lower/upper bounds and an
  `exact` flag;
- sparse action codes, object IDs, buffer coordinates, immediate costs, exact
  `Q*` values when proven, per-action bounds, and `q_exact` flags.

Checkpoints contain the architecture configuration, normalization statistics,
model state, seed, and validation metrics. The training command also writes a
human-readable `training_summary.json`.

## Comparison and tests

Open or execute `src/AlgoVsAi.ipynb`. It recreates identical fixed-seed scenes
for STRAP and BARG, optionally loads the checkpoints above, displays measured
success/cost/runtime/expansion/first-solution/bound/gap values, and plots the
measured comparisons. It labels fallback BARG separately.

```bash
PYTHONPATH=src pytest -q tests/test_barg.py
jupyter nbconvert --to notebook --execute src/AlgoVsAi.ipynb \
  --output /tmp/AlgoVsAi.executed.ipynb --ExecutePreprocessor.timeout=180
```

Top-K STRAP and `mode="fast"` BARG runs are not globally optimality-certified.
Only the analytical anchor frontier plus exhaustive progressive generation can
certify `optimality_proven=True`.

