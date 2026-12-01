# The math behind every method

Same symbols as the code. One lesson = show one image, the network picks an answer, it gets told only right or wrong.

## Notation

| symbol | meaning |
|---|---|
| x | input image, pixels scaled to [0, 1] |
| h | activity of the layer below (pixels, or spike rates of a feature layer), scaled to about [0, 1] |
| a | the answer the network picked (one of A = 10 digits) |
| y | the correct digit. **Reward-only learners never see y.** |
| r | reward: 1 if a = y, else 0 (the old rule uses R = +1 / -1) |
| π_a | probability of answering a, a softmax: π_a = exp(z_a / τ) / Σ_b exp(z_b / τ) |
| η | learning rate |
| δ | the dopamine signal (what it means depends on the method) |
| 1[a] | 1 for the chosen answer, 0 for the others |

## Spiking neurons (used by every spiking layer)

Leaky integrate-and-fire, 1 time step = 1 ms, T = 20–25 steps per image:

    v_j(t) = β v_j(t-1) + I_j(t) - θ s_j(t-1)          β = 0.9 (leak), θ = 1 (threshold), reset by subtraction
    s_j(t) = 1 if v_j(t) ≥ θ else 0                      (a spike)

Input pixels become spikes by rate coding: pixel brightness x_k means a spike with probability 0.5·x_k each step.
A neuron's output to the next stage is its rate, h_j = (1/T) Σ_t s_j(t).

## Stage 1: features (how the image becomes activity)

**random**: I(t) = W s_in(t) + b with W random and fixed. The old bai cortex worked like this: it never learned.

**stdp** (competitive spike-timing plasticity, simplified Diehl & Cook 2015). It uses no labels and no reward.

1. Retina: c = (x - mean image) / scale, then ON channel = max(c, 0) and OFF channel = max(-c, 0).
2. Each step: v_j = β v_j + 4 · (w_j / |w_j|) · s_in(t) - θ_j.
3. Lateral inhibition: only the k = 4 neurons with the highest v above 1 spike. They reset, and everyone else is pushed down.
4. Spike-timing learning, only for neurons that just spiked:

       Δw_j = η · s_j(t) · ( x̄(t) / |x̄(t)| - w_j )        x̄ = input spikes low-pass filtered (decay 0.8)

   The weights move toward the input pattern that made the neuron fire, so it becomes a detector for that pattern.
5. Homeostasis: θ_j ← θ_j + α (rate_j - target). Neurons that win too often get harder to fire, so every neuron gets used.

## Stage 2: learners

### Old rule (the old bai brain)

    Δw_ai = η · R · (1[a] - 1/A) · (h_i - h̄_i)          R = +1 right, -1 wrong
    then each row w_a is rescaled to its starting length (synaptic scaling)

It has no reward prediction. Every right answer is equally good news, even after the network already knows the answer.

### Actor-critic: dopamine as a reward prediction error

A critic neuron learns to predict the reward, and dopamine reports the surprise:

    V(x) = v · h + c                         (expected reward)
    δ = r - V(x)                             (reward prediction error: dopamine)
    Δw_ai = η · δ · (1[a] - π_a) · (h_i - h̄_i)    actor: pre activity × (chosen - expected) × dopamine
    Δv_i  = η_v · δ · (h_i - h̄_i)                 critic

The actor rule is the policy gradient (REINFORCE with a baseline), written as a three-factor synaptic rule. **Centering** (h_i - h̄_i, each neuron measured against its own running average) turned out to be essential. Without it, actor-critic on random spiking features collapses to about 10%.

### AGREL / Q-AGREL: attention-gated reinforcement learning

From Roelfsema & van Ooyen 2005, and Pozzi, Bohte & Roelfsema 2018/2020. The outputs are action values Q_a, and the hidden layers use ReLU:

    h^(l+1) = max(0, V^(l) h^(l) + b^(l)),      Q = W h^(L) + c
    pick a with probability softmax(Q / τ),     δ = r - Q_a          (dopamine)

The chosen output unit sends feedback down the network ("attention"). The feedback tags the synapses that took part:

    g^(L)   = W_a                                         (feedback from the chosen unit only)
    tag^(l) = g^(l) ⊙ 1[h^(l) > 0]                        (feedback × "was this neuron active")
    ΔW_a    = η · δ · h^(L)
    ΔV^(l)  = η · δ · tag^(l) ⊗ h^(l-1)
    g^(l-1) = tag^(l) V^(l)

Each synapse only uses its own pre activity, its own post activity, the feedback it receives and the global dopamine δ. Mathematically this is the gradient of ½ δ² for the chosen output, so it is backpropagation for one output at a time, carried out with local signals plus feedback.

**Sleep replay** (agrel_sleep): a buffer keeps the last 5,000 (h, a, r) lessons. After each real lesson, 2 batches of old lessons are replayed with the same update. δ = r - Q_a(h) is recomputed with the current weights, so replay stays correct for Q-learning. Replay adds no new experience, only more practice on old experience, which is roughly what hippocampal replay during sleep is thought to do.

### Spiking AGREL and reward e-prop (eligibility traces)

The hidden layer is spiking. Spikes are all-or-nothing, so the derivative ds/dv is replaced by a pseudo-derivative (Bellec et al. 2020):

    ψ_j(t) = 0.3 · max(0, 1 - |v_j(t) - θ| / θ)              how close neuron j was to firing

Each synapse keeps an **eligibility trace** during the trial, built only from local quantities:

    e_jk = (1/T) Σ_t ψ_j(t) · x̄_k(t)                        x̄ = input spikes filtered with β

When the outcome arrives, a learning signal L_j turns traces into weight changes: ΔV_jk = η · L_j · e_jk.

| method | δ | learning signal L_j |
|---|---|---|
| spiking AGREL | r - Q_a | δ · W_aj (feedback from the chosen unit) |
| reward e-prop, symmetric | r - V(x) (critic) | δ · Σ_a W_aj (1[a] - π_a) |
| reward e-prop, random feedback | r - V(x) | δ · Σ_a B_aj (1[a] - π_a), B random and fixed |

Random feedback (feedback alignment, Lillicrap et al. 2016) means the backward weights don't have to copy the forward ones. That's more brain-plausible, and it usually learns slower.

### Hybrid: surrogate gradients (sg_reinforce, sg_supervised)

The same LIF network, trained with backpropagation through time. The spike's derivative is replaced by a fast-sigmoid surrogate, ∂s/∂v ≈ 1 / (1 + 10|v - θ|)² (Neftci, Mostafa & Zenke 2019), and the optimizer is Adam.

- sg_reinforce (reward only): loss = -(r - V(x)) log π_a - 0.01 · entropy(π) + ½ (r - V(x))²
- sg_supervised (uses labels, a ceiling): cross-entropy with y

These are not brain-plausible, because they use non-local backprop. They show what spiking neurons can do when credit assignment is perfect.

## Experiment B: evolved learning rules

The network: inputs (2 colors, 2 noise, bias) → 8 tanh neurons → eat probability. The dopamine-like signal is m = taste after eating (+1 / -1), and 0 if it didn't eat.

| brain | plasticity during life |
|---|---|
| fixed | none |
| hand_rule | Δw = η · m · pre · post (only η evolves) |
| evolved | Δw = η · m · (A·pre·post + B·pre + C·post + D), with A, B, C, D and η evolved per layer (Najarro & Risi 2020) |

Evolution uses OpenAI-ES. Sample θ_i = μ + σ ε_i (mirrored), score every individual over 8 lives, rank the scores, then update μ ← μ + lr/(Nσ) Σ_i u_i ε_i.

## Sources

- Bellec et al. 2020, *A solution to the learning dilemma for recurrent networks of spiking neurons* (e-prop), Nature Communications 11:3625
- Diehl & Cook 2015, *Unsupervised learning of digit recognition using spike-timing-dependent plasticity*, Frontiers in Computational Neuroscience
- Frémaux & Gerstner 2016, *Neuromodulated spike-timing-dependent plasticity, and theory of three-factor learning rules*, Frontiers in Neural Circuits
- Lillicrap et al. 2016, *Random synaptic feedback weights support error backpropagation for deep learning*, Nature Communications
- Mozafari et al. 2019, *Bio-inspired digit recognition using reward-modulated STDP in deep convolutional networks*, Pattern Recognition (97.2% on MNIST with STDP + R-STDP)
- Najarro & Risi 2020, *Meta-learning through Hebbian plasticity in random networks*, NeurIPS
- Neftci, Mostafa & Zenke 2019, *Surrogate gradient learning in spiking neural networks*, IEEE Signal Processing Magazine
- Pozzi, Bohté & Roelfsema 2018/2020, *A biologically plausible learning rule for deep learning in the brain* (Q-AGREL) and *Attention-gated brain propagation* (NeurIPS 2020)
- Roelfsema & van Ooyen 2005, *Attention-gated reinforcement learning of internal representations for classification*, Neural Computation
- Salimans et al. 2017, *Evolution strategies as a scalable alternative to reinforcement learning* (OpenAI-ES)

The code was written from these papers' equations. No code was copied from them.
