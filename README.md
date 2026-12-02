# bai lab: making the brain-like AI learn better from reward alone

bai lab is the follow-up to bai. The old bai brain had 100,000 spiking neurons and learned only from "right" or "wrong". After 8 hours and about 52,000 lessons it plateaued at **30.2%** on 8×8 handwritten digits.

This lab asks why it plateaued, and what fixes it, while keeping the same rule: **no correct answers are ever shown**. Each lesson is one image, one guess, and one right/wrong signal. The lab tests 18 reward-only methods on the same task, with the same lesson budget, against ceilings that do get the labels. Each method is brain-inspired, borrowed from modern AI, or a mix of the two.

- Full results: [RESULTS.md](RESULTS.md) (generated from the result files)
- The math for every method: [MATH.md](MATH.md)
- Running it on the GPU desktop: [RUN_ON_PC.md](RUN_ON_PC.md)
- Open problems: [PROBLEMS.md](PROBLEMS.md)

## Headline (digits, 56,000 lessons, 3 seeds each, laptop CPU)

| | test accuracy |
|---|---|
| Old bai brain (8 hours) | 30.2% |
| Old bai rule, re-run small and fast here | 43.9% |
| Same old rule, but on features learned by spike-timing plasticity | 85.6% |
| Dopamine as a reward *prediction error* (actor-critic) | 96.9% |
| Attention-gated reward learning (AGREL) + sleep replay | **98.0%** |
| Fully spiking, fully local: STDP features + spiking AGREL with eligibility traces | 93.1% |
| Ceiling: backprop network trained with the labels | 98.3% |

![digits](results/figures/digits_bars.png)

## What made the difference

1. **Dopamine should report surprise, not just reward.** The old rule treated every right answer as equally good news, even ones the network already knew. Adding a critic that predicts the reward, and learning from reward minus prediction, gave the biggest single jump: the old rule on pixels gets 79%, actor-critic on pixels gets 97%.
2. **Measure each neuron against its usual activity.** Spiking features fire for every image, so their raw activity barely changes between images. If each neuron is measured relative to its own average, actor-critic on random spiking features gets 95.3%. Without that, it collapses to 10.7%, and all 3 seeds blew up.
3. **Telling the hidden layer what it did.** In AGREL, the chosen output sends "attention" feedback down the network, so the synapses that caused the choice get tagged, and dopamine then changes only those. A check in `tests/` shows this is exactly backpropagation for the chosen answer, computed from local signals. Reward-only AGREL reached 97.9%, about the same as the label-trained network.
4. **Learned features beat random ones for the old rule.** The old brain's cortex never learned. Giving it a layer that teaches itself with spike-timing plasticity (no labels, no reward) took the old rule from 44% to 86%. That layer only worked once it had a retina-like ON/OFF front end. Without one, every digit looks the same to the neurons.
5. **Sleep replay helps.** Replaying stored past lessons between real ones gave 98.0% vs 97.9% on digits, and 95.3% vs 93.2% on MNIST (3 seeds).

**The honest catch:** digits are easy. A plain linear model trained with labels also gets 98%, so most methods here bunch up near the top. The old 30% was a real failure, but this dataset can't separate the good methods from each other. MNIST (60,000 images, 28×28) is the real test; results below.

## MNIST (60,000 training images, 5 passes, 3 seeds each)

Seed 0 ran on CPU in the cloud workspace, seeds 1 and 2 on the GPU desktop (RTX 3060 Ti). Mean ± standard deviation over the 3 seeds; full table in [RESULTS.md](RESULTS.md).

| method | learns from | MNIST test accuracy |
|---|---|---|
| Old bai rule on a random spiking layer (like the old brain) | right/wrong | 13.9% ± 0.7 |
| Old rule + self-taught STDP features | right/wrong | 65.1% ± 0.6 |
| Actor-critic + STDP features | right/wrong | 82.1% ± 0.2 |
| Reward e-prop (spiking, symmetric feedback) | right/wrong | 78.9% ± 5.0 |
| Spiking AGREL (eligibility traces, all local) | right/wrong | 93.0% ± 0.3 |
| AGREL + sleep replay | right/wrong | **95.3% ± 0.2** |
| Hybrid: spiking net with surrogate gradients | right/wrong | 92.0% ± 5.5 |
| Ceiling: logistic regression | labels | 92.5% ± 0.2 |
| Ceiling: backprop MLP | labels | 97.7% ± 0.1 |
| Ceiling: spiking net with surrogate gradients | labels | 97.7% ± 0.2 |

What MNIST shows that digits couldn't:
- **The old rule really does collapse on a harder task: 13.9%.** That's even worse than the old brain's 30% on the easy digits.
- **A fully local spiking learner, told only right or wrong, matches a linear model that's given the answers:** spiking AGREL gets 93.0% vs 92.5%, on all 3 seeds. The best reward-only method, AGREL + sleep replay (95.3%), is about 2.4 points behind backprop.
- **More seeds changed one conclusion.** With 1 seed the hybrid (surrogate gradients, reward only) looked best at 95.5%. Its 3 seeds gave 95.5%, 85.7% and 94.9%, so it is not reliable; e-prop varies the same way (84.7%, 75.8%, 76.1%). AGREL + sleep replay is both the best and the most consistent.
- **The self-taught STDP features are now the bottleneck.** With 1,600 neurons and 2 passes, a perfect label-trained readout of them only reaches about 83%. Every reward learner on top of them lands at 79–84%, right at that ceiling. A first try at the published size (Diehl & Cook: 6,400 neurons, 95%) failed: with 6,400 neurons, 3 STDP passes and AGREL + sleep at the usual step size (eta 0.05), the weights blew up after 224 lessons, and the probe of those features was 78.3%, below the 1,600-neuron layer (PROBLEMS.md #3).

## Experiment B: why didn't learning during life help the ecosystem?

The old ecosystem found that creatures learning during their life did no better than evolution alone. The guess: their world never changed, so evolution could simply hard-wire "eat food". `bailab/evolve_rules.py` tests this. Each step, a creature sees a red or blue item and decides whether to eat it. Food gives +1 and poison gives -1, and the best possible score is about +0.5 per step.

2,000 generations, 3 seeds, averaged:

| world | no learning (fixed) | hand-made reward rule | evolved learning rule |
|---|---|---|---|
| stable: same food color every life | +0.50 | +0.50 | +0.50 |
| switching: food color picked at birth | 0.00 | +0.49 | +0.49 |
| reversal: random at birth, flips halfway | 0.00 | +0.31 | **+0.38** |

- **Stable world:** learning is useless. That's the old ecosystem result again.
- **Switching world:** a brain that can't learn scores zero, and a learning brain nearly maxes out within about 6 steps of life.
- **Reversal world:** learning, then *un*learning, is the hard part. The hand-made rule only partly recovers after the flip. Evolution found a rule that does in some runs: in the seed plotted below, it relearns in about 8 steps after the flip. On average, though, it's still short of +0.5. See [PROBLEMS.md](PROBLEMS.md) #1.

![life curves](results/figures/evolve_life_curves.png)

## What's in the folder

| path | contents |
|---|---|
| `bailab/core.py` | data loading, spiking neurons (LIF), spike encoding, surrogate gradient |
| `bailab/features.py` | stage 1: pixels, random spiking layer (like old bai), self-teaching STDP layer |
| `bailab/learners.py` | stage 2: every learning rule (old rule, actor-critic, AGREL, sleep replay, spiking AGREL, e-prop, surrogate gradients, ceilings) |
| `bailab/run.py` | runs one experiment and saves `results/<name>.json` |
| `bailab/grid.py` | the full list of experiments (skips finished ones, so it's safe to stop and restart) |
| `bailab/evolve_rules.py` | Experiment B |
| `bailab/report.py` | builds RESULTS.md and the charts |
| `tests/` | 5 checks, including that AGREL equals backprop of the chosen output |
| `scripts/` | PowerShell: setup, flash-drive prep, run digits / MNIST / evolution / everything |
| `results_preview/` | the first short MNIST runs (2 passes), kept for reference |
| `data/` | 8×8 UCI digits (CC BY 4.0) and MNIST, included so the PC needs no internet |

## How it was made

Mo directed the project and chose what to try. The code was written with Claude from the papers' equations (sources in MATH.md); no code was copied from the papers. All numbers come from the saved result files.
