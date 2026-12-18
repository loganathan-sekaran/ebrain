# Horizon 1: Split-MNIST Smoke Test

- **Date**: December 18, 2026
- **Purpose**: show that the Month 1 harness works end to end, with fine-tuning as the lower bound, joint training as the upper bound and experience replay (ER) in between. It is not a gate result.
- **Code**: commit `22b6aee`, clean tree. 5 seeds (0–4), Apple MPS, PyTorch 2.16.0. 30 runs, about 11 minutes of training time in total.
- **Configuration**: the defaults in `configs/` with `growth=none`: learning rate 0.03, no weight decay, 1 epoch per task, 500 exemplars. Nothing was tuned; tuning is Month 2 work ([14 §3.5](../14-horizon-1-spec.md#35-tuning)).

## Results

Percent, mean ± half-width of the 95% Student-t interval over seeds. Metrics are defined in [14 §3.2](../14-horizon-1-spec.md#32-metrics).

| Scenario | Method | ACC | BWT | Forgetting | Learning accuracy |
|---|---|---|---|---|---|
| Class-incremental | Fine-tune | 19.9 ± 0.0 | −99.7 ± 0.1 | 99.7 ± 0.1 | 99.7 ± 0.1 |
| Class-incremental | ER | 94.5 ± 0.9 | −6.3 ± 1.1 | 6.3 ± 1.1 | 99.6 ± 0.2 |
| Class-incremental | Joint | 97.8 ± 1.8 | n/a | n/a | n/a |
| Task-incremental | Fine-tune | 69.1 ± 20.3 | −38.3 ± 25.4 | 38.3 ± 25.4 | 99.7 ± 0.1 |
| Task-incremental | ER | 99.3 ± 0.3 | −0.5 ± 0.4 | 0.5 ± 0.4 | 99.7 ± 0.1 |
| Task-incremental | Joint | 99.7 ± 0.1 | n/a | n/a | n/a |

Every run took 1,685 optimizer steps. ER uses 0.4 MB more memory than the 4.4 MB of the others, for its exemplars.

## What it shows

- **The harness behaves as expected.** Class-incremental fine-tuning keeps only the last of the five tasks, which puts it at about 20%. ER recovers most of the gap to joint training. Every method learns each new task almost perfectly, so the differences are forgetting, not learning.
- **Split-MNIST is too easy to separate good methods.** Once there is replay, ACC is within a few points of the joint ceiling. It stays a smoke test; conclusions come from Split-CIFAR-100.
- **Task-incremental fine-tuning varies widely between seeds**: ACC ranges from 46% to 88%. Comparisons there need the pairing by seed, or more seeds.

## What it does not show

- **No baseline has passed its reproduction check** ([14 §3.3](../14-horizon-1-spec.md#33-baselines)). That needs a published reference's own configuration, which differs from ours.
- **Split-CIFAR-100 has not been run on real data.** Only its code path is tested, on synthetic images.

## Reproduce

```bash
python -m ebrain.cl -m benchmark=split_mnist growth=none scenario=class_incremental,task_incremental cl_method=finetune,er,joint seed=0,1,2,3,4 log_dir=logs/mnist-smoke
```

```bash
python -m ebrain.cl.report logs/mnist-smoke
```
