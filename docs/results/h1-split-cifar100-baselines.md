# Horizon 1: Split-CIFAR-100 Baselines, Untuned

- **Date**: December 19, 2026
- **Purpose**: the first runs of the gated benchmark on real data. They check the pipeline and show where the baselines stand before tuning. This is not a gate result.
- **Setup**: [14 §3.1](../14-horizon-1-spec.md#31-streams) protocol: 10 tasks of 10 classes, 5 epochs per task, 2,000 exemplars, reduced ResNet-18 (1.09M parameters). 5 seeds (0–4), Apple MPS, clean trees at commits `3919f21` and `f007f69`. The expansion methods ran at `95705d3` (DER, Progressive Nets) and `61d5607` (PackNet), both before a rebase; their code is unchanged since.
- **Nothing is tuned.** Every method uses the placeholder settings in `configs/` (learning rate 0.03, no weight decay). Tuning is Month 2 work ([14 §3.5](../14-horizon-1-spec.md#35-tuning)), so do not read the ranking as final.

## Class-incremental (the gated scenario)

Percent, mean ± half-width of the 95% interval over seeds. "Masked" is the same model scored with the other tasks' outputs masked. Memory is parameters plus continual-learning state plus exemplars.

| Method | ACC | BWT | Learning accuracy | Masked ACC | Memory (MB) |
|---|---|---|---|---|---|
| Joint (upper bound) | 38.5 ± 2.1 | n/a | n/a | 73.8 ± 1.4 | 4.4 |
| ER-ACE | 34.7 ± 1.2 | −13.9 ± 2.7 | 47.2 ± 2.8 | 70.8 ± 1.5 | 10.6 |
| ER | 29.2 ± 1.8 | −41.5 ± 0.6 | 66.5 ± 1.7 | 69.6 ± 1.3 | 10.6 |
| DER++ | 28.2 ± 2.3 | −46.7 ± 1.9 | 70.2 ± 2.1 | 73.2 ± 1.9 | 11.4 |
| DER (Yan et al.), not at equal memory | 18.3 ± 0.9 | −14.4 ± 1.7 | 31.2 ± 1.5 | 50.5 ± 1.6 | 50.5 |
| Online EWC + ER (λ = 100) | 14.4 ± 2.1 | −41.5 ± 2.8 | 51.7 ± 0.8 | 57.7 ± 0.8 | 19.5 |
| A-GEM | 7.4 ± 0.7 | −67.6 ± 1.6 | 68.2 ± 2.1 | 41.5 ± 5.0 | 10.6 |
| Fine-tune (lower bound) | 7.0 ± 0.8 | −64.2 ± 1.8 | 64.8 ± 2.3 | 27.1 ± 3.0 | 4.4 |
| SI | 6.0 ± 0.6 | −58.3 ± 1.2 | 58.4 ± 1.4 | 33.2 ± 1.2 | 17.7 |
| Online EWC (λ = 100) | 5.4 ± 0.4 | −54.0 ± 1.1 | 54.0 ± 1.3 | 48.4 ± 1.6 | 13.3 |

## Task-incremental

| Method | ACC | BWT | Backbone parameters | Memory (MB) |
|---|---|---|---|---|
| ER | 70.3 ± 0.9 | −1.2 ± 1.6 | 1.09M | 10.6 |
| PackNet | 69.5 ± 2.0 | 0.0 | 1.09M | 5.8 |
| Progressive Nets | 59.9 ± 2.0 | 0.0 | 12.46M | 49.9 |
| Fine-tune | 39.5 ± 3.5 | −33.3 ± 4.6 | 1.09M | 4.4 |

## What this means for Horizon 1

1. **EWC hurts replay here, and the planned growth method uses both.** At λ = 100, adding online EWC to ER costs 14.8 points of ACC (paired 95% interval 12.5 to 17.1).
   - To see whether that is only a bad λ, we ran one seed per value on the *tuning* stream (class order 1000), scored on validation data:

     | λ | 0 (ER only) | 1 | 10 |
     |---|---|---|---|
     | ACC | 30.0 | 24.8 | 21.6 |

   - Accuracy falls as λ grows. One seed per value is thin evidence, but the direction agrees with the 5-seed result.
   - The tuning grid now includes λ = 0, so tuning can drop EWC from every gate arm ([14 §3.5](../14-horizon-1-spec.md#35-tuning)).
2. **There is little headroom above replay.** Joint training reaches only 38.5% in 5 epochs per task, 9.3 points above ER (paired interval 5.9 to 12.7) and 3.8 above ER-ACE (1.0 to 6.7). Gate 1 asks growth to beat the pre-allocated network by a margin inside that gap. If the Month 2 pilot shows that the budget, not forgetting, is the limit, raise the epochs per task *before* the `prereg/gate-1` tag.
3. **ER-ACE is the baseline to beat.** It is 5.5 points above ER (paired interval 3.3 to 7.7) for the same memory, by giving up plasticity: its learning accuracy is 47% against 67%.

4. **More parameters did not mean more accuracy.** Progressive Nets and DER train a fresh network for each task, about 10 times the parameters of ER, and both score below it. A likely reason is that each new network sees only one task for 5 epochs, while ER's single network keeps training through all ten. This matters for growth, because new blocks also get little training time.
5. **PackNet matches ER with no forgetting and about half the memory** (paired difference −0.9, interval −3.3 to 1.5), but it needs the task ID, so it cannot run in the gated scenario.

## Caveats on the expansion methods

- **DER has no reproduction check.** Its published results are far above plain replay, in settings with much longer training. Treat 18.3% as unverified until a check on a published configuration is done. It also ran at 50.5 MB, not at equal memory. That comparison needs the grown runs' final size, so it is Month 3 work.
- **PackNet keeps BatchNorm per task.** The paper fixes it after the first task, starting from a pretrained network. From scratch, that version diverged on all 5 seeds.
- **Progressive Nets** reproduces its published score on Sequential MNIST ([reproduction check](h1-reproduction-check.md)).

## Gradient-form EWC diverges

The first EWC runs added the penalty's gradient to the task gradient, as published. All 10 diverged. Measured on seed 0, lr·λ·F passed the stability limit of 3.8 for three first-layer weights after task 3, and training blew up in task 4. The penalty is now applied as a proximal step ([14 §4.4](../14-horizon-1-spec.md#44-online-ewc-with-growth)), which is stable for every λ tried, up to 1,000. The table uses that version.

## Reproduce

```bash
python -m ebrain.cl -m growth=none cl_method=finetune,joint,er,er_ace,derpp,agem,si,ewc,ewc_replay seed=0,1,2,3,4 log_dir=logs/cifar100
```

```bash
python -m ebrain.cl -m growth=none scenario=task_incremental cl_method=finetune,er,packnet,progressive seed=0,1,2,3,4 log_dir=logs/cifar100-til
```

DER runs like the first command, with `cl_method=der`. A run takes 1.5 to 5 minutes on an Apple laptop GPU.
