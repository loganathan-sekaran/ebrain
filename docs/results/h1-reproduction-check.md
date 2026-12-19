# Horizon 1: Baseline Reproduction Check

- **Date**: December 19, 2026
- **Purpose**: the check in [14 §3.3](../14-horizon-1-spec.md#33-baselines). A baseline is trusted only once it reproduces a published number to within 3 points, on that reference's own configuration.
- **Reference**: Buzzega et al., "Dark Experience for General Continual Learning" (NeurIPS 2020, [arXiv 2004.07211](https://arxiv.org/abs/2004.07211)), Table 4, Sequential MNIST. 10 runs per cell. Settings come from the authors' code (`aimagelab/mammoth`, tag `neurips2020`, `utils/best_args.py`).
- **Ours**: commits `4c7baa3` and, for A-GEM, `3919f21`; clean tree. 10 seeds (0–9), and 40 seeds (0–39) for A-GEM. CPU. Configs are in `configs/reference/`.

## Protocol

Five tasks of two digits in label order, one epoch, batches of 10, no augmentation, pixels in [0, 1], all training data. MLP with two hidden layers of 100 ReLU units, Xavier initialization, all 10 outputs present from the start. SGD without momentum.

The reference trains one class-incremental model and reports two scores for it: **Class-IL** over all 10 outputs, and **Task-IL** with the other tasks' outputs masked at test time. The second is our `masked_acc`. It is not our task-incremental scenario, which also trains with the mask. Progressive Nets is the exception: it has a column per task, so it runs in our task-incremental scenario.

## Results

Accuracy in percent. Published: mean ± standard deviation. Ours: mean ± half-width of the 95% interval.

| Method | Buffer | Class-IL published | Class-IL ours | Gap | Task-IL published | Task-IL ours | Gap | Within 3 points |
|---|---|---|---|---|---|---|---|---|
| SGD (fine-tune) | – | 19.60 ± 0.04 | 19.6 ± 0.1 | 0.0 | 94.94 ± 2.18 | 96.2 ± 1.1 | +1.3 | ✅ |
| Joint | – | 95.57 ± 0.24 | 95.4 ± 0.2 | −0.2 | 99.51 ± 0.07 | 99.4 ± 0.1 | −0.1 | ✅ |
| Online EWC | – | 20.46 ± 1.01 | 20.2 ± 1.2 | −0.3 | 98.39 ± 0.48 | 98.0 ± 0.6 | −0.4 | ✅ |
| SI | – | 19.27 ± 0.30 | 20.2 ± 1.0 | +0.9 | 96.00 ± 2.04 | 97.2 ± 0.8 | +1.2 | ✅ |
| ER | 200 | 80.43 ± 1.89 | 79.4 ± 0.9 | −1.0 | 97.86 ± 0.35 | 98.0 ± 0.1 | +0.1 | ✅ |
| ER | 500 | 86.12 ± 1.89 | 86.7 ± 1.8 | +0.6 | 99.04 ± 0.18 | 99.1 ± 0.1 | +0.1 | ✅ |
| DER++ | 200 | 85.61 ± 1.40 | 85.5 ± 0.9 | −0.1 | 98.76 ± 0.28 | 98.8 ± 0.1 | 0.0 | ✅ |
| DER++ | 500 | 91.00 ± 1.49 | 91.1 ± 0.7 | +0.1 | 98.94 ± 0.27 | 98.9 ± 0.1 | 0.0 | ✅ |
| Progressive Nets | – | – | – | – | 99.23 ± 0.20 | 99.3 ± 0.1 | +0.1 | ✅ |
| A-GEM | 200 | 45.72 ± 4.26 | 48.4 ± 1.9 | +2.7 | 98.61 ± 0.24 | 98.7 | +0.1 | ✅ |
| A-GEM | 500 | 46.66 ± 5.85 | 50.2 ± 1.7 | +3.5 | 98.93 ± 0.21 | 98.8 | −0.1 | ❌ Class-IL |

**Seven of the eight methods pass in full.** A-GEM passes at a buffer of 200 and misses by half a point at 500.

## The A-GEM gap

- **First 10 seeds.** With our reservoir memory, A-GEM scored 49.0 (buffer 200) and 52.9 (buffer 500) in Class-IL, above the published values.
- **Memory rule.** The reference fills its memory with an equal share per task at each task's end. We added that rule (`sampling: per_task`) and use it in the reference configs. It does not explain the gap: the same 10 seeds scored 49.0 and 51.8.
- **Code comparison.** The reference's projection, memory rule and replay draw are the same as ours. We found no difference in the algorithm.
- **More seeds.** The score varies a lot between seeds (standard deviation 5 to 6 points, in the paper and here). These seeds were added after seeing the first 10. With 40 seeds, both gaps are 1.7 standard errors, so chance could explain them. It could also be a difference we have not found.

A-GEM is not part of any gate comparison. It is reported with this caveat.

## Not covered

- **ER-ACE, PackNet and DER (Yan et al.)** are not in this reference, so they have not been checked yet.
- **The residual network and CIFAR-100** are not covered. The check shows that the methods are right, not that the CIFAR pipeline is.
- **Joint**: the reference does not state its learning rate. We used the one for plain SGD, 0.03.
- **Online EWC**: the reference has no factor ½ in its penalty, so its λ = 90 is 180 in our configs. It also weights each sample's squared gradient by the predicted probability of the label; we use the plain empirical Fisher of [14 §4.4](../14-horizon-1-spec.md#44-online-ewc-with-growth).

## Reproduce

One configuration, 10 seeds (about a minute on a laptop CPU):

```bash
python -m ebrain.cl -m +reference=derpp_500 seed=0,1,2,3,4,5,6,7,8,9 device=cpu log_dir=logs/reference/derpp_500
```

The configurations are `sgd`, `joint`, `oewc`, `si`, `er_200`, `er_500`, `derpp_200`, `derpp_500`, `agem_200`, `agem_500` and `pnn`.

```bash
python -m ebrain.cl.report logs/reference
```
