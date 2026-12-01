"""Stage 2: how the network turns activity into an answer, and how it learns from the outcome.

Every reward-only learner plays the same game as the old bai brain: see an image, pick a digit, get
told only "right" (r=1) or "wrong" (r=0; the old rule used -1). It never sees the correct label.
Learners marked uses_labels=True are ceilings for comparison, not reward-only.

The math for each one is written out in MATH.md, with the same symbols as here.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import calibrate, lif, low_pass, poisson_encode, pseudo_derivative, spike


def onehot(a, A):
    return F.one_hot(a, A).float()


# ============================================================== ceilings (these see the labels)

class Supervised:
    """Logistic regression (hidden=0) or a backprop MLP. Trained with the correct label."""
    uses_labels = True
    needs_grad = True

    def __init__(self, d, A, hidden=0, lr=1e-3, device="cpu", **_):
        layers = [nn.Linear(d, A)] if not hidden else [nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, A)]
        self.net = nn.Sequential(*layers).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)

    def act(self, h, train):
        with torch.no_grad():
            return F.softmax(self.net(h), 1), None

    def learn(self, h, cache, a, r, y):
        loss = F.cross_entropy(self.net(h), y)
        self.opt.zero_grad(); loss.backward(); self.opt.step()


# ============================================================== reward-only, one learned layer

class OldRule:
    """The old bai rule: dw = eta * R * (post - mean post) * (pre - usual pre), R = +1 / -1,
    plus synaptic scaling. No reward prediction."""
    uses_labels = False

    def __init__(self, d, A, eta=0.01, tau=0.1, device="cpu", **_):
        self.W = 0.01 * torch.randn(A, d, device=device)
        self.norm0 = self.W.norm(dim=1, keepdim=True)
        self.hbar = None
        self.A, self.eta, self.tau = A, eta, tau

    def act(self, h, train):
        return F.softmax(h @ self.W.T / self.tau, 1), None

    def learn(self, h, cache, a, r, y):
        R = 2 * r - 1                                         # +1 right, -1 wrong
        if self.hbar is None:
            self.hbar = h.mean(0)
        self.hbar = 0.99 * self.hbar + 0.01 * h.mean(0)
        post = onehot(a, self.A) - 1.0 / self.A
        self.W += self.eta * (R[:, None] * post).T @ (h - self.hbar) / len(h)
        self.W *= self.norm0 / (self.W.norm(dim=1, keepdim=True) + 1e-8)   # synaptic scaling
        return (R).abs()


class ActorCritic:
    """Dopamine = reward prediction error. A critic neuron learns to predict the reward V(x);
    learning uses r - V(x) instead of r. The actor update is the policy gradient (REINFORCE),
    which is a three-factor rule: pre-activity * (chosen - expected) * dopamine.
        delta  = r - V(x),           V(x) = v . h + c
        dW_ai  = eta * delta * (1[a chosen] - pi_a) * h_i
        dv_i   = eta_v * delta * h_i
    """
    uses_labels = False

    def __init__(self, d, A, eta=1.0, eta_v=0.1, center=True, device="cpu", **_):
        # center=True: each input neuron's activity is measured relative to its own running
        # average (like the old rule's "pre - usual pre"). Without it, dense features that fire for
        # every image give the reward signal almost nothing to tell inputs apart.
        self.center, self.hbar = center, None
        self.W = torch.zeros(A, d, device=device)
        self.v = torch.zeros(d, device=device)
        self.c = torch.zeros((), device=device)
        self.A, self.eta, self.eta_v = A, eta, eta_v

    def _c(self, h):
        if not self.center:
            return h
        if self.hbar is None:
            self.hbar = h.mean(0)
        return h - self.hbar

    def act(self, h, train):
        return F.softmax(self._c(h) @ self.W.T, 1), None

    def learn(self, h, cache, a, r, y):
        if self.center:
            self.hbar = (h.mean(0) if self.hbar is None else 0.99 * self.hbar + 0.01 * h.mean(0))
        h = self._c(h)
        pi = F.softmax(h @ self.W.T, 1)
        delta = r - (h @ self.v + self.c)
        self.W += self.eta * (delta[:, None] * (onehot(a, self.A) - pi)).T @ h / len(h)
        self.v += self.eta_v * delta @ h / len(h)
        self.c += self.eta_v * delta.mean()
        return delta.abs()


# ============================================================== reward-only, deep credit assignment

class AGREL:
    """Q-AGREL (Roelfsema & van Ooyen 2005; Pozzi, Bohte & Roelfsema 2018/2020).

    Output units hold action values Q_a. The chosen unit sends "attention" feedback down the
    network, which tags the synapses that were responsible for the choice. Dopamine (the reward
    prediction error delta = r - Q_a) then turns tags into weight changes. In expectation this is
    the same as backpropagating the error of the chosen output only, but every quantity a synapse
    uses is local: its own pre activity, its own post activity, the feedback it receives, and the
    global dopamine signal.

    Optional "sleep" (replay>0): a small hippocampus-like buffer stores recent (input, action,
    reward) episodes and replays them between lessons. Because the target r - Q_a(x) is recomputed
    with the current network, replaying old episodes is still correct for Q-learning.
    """
    uses_labels = False

    def __init__(self, d, A, hidden=(256,), eta=0.05, tau=0.05, replay=0, buffer=5000, device="cpu", **_):
        sizes = [d, *hidden]
        self.V = [torch.randn(sizes[i + 1], sizes[i], device=device) * (2 / sizes[i]) ** 0.5
                  for i in range(len(hidden))]
        self.b = [torch.zeros(n, device=device) for n in hidden]
        self.W = torch.zeros(A, sizes[-1], device=device)
        self.c = torch.zeros(A, device=device)
        self.A, self.eta, self.tau, self.replay = A, eta, tau, replay
        self.buf_h = self.buf_a = self.buf_r = None
        self.cap, self.n_buf, self.ptr = buffer, 0, 0

    def forward(self, h):
        acts = [h]
        for V, b in zip(self.V, self.b):
            acts.append(torch.relu(acts[-1] @ V.T + b))
        return acts, acts[-1] @ self.W.T + self.c

    def act(self, h, train):
        _, Q = self.forward(h)
        return F.softmax(Q / self.tau, 1), None

    def update(self, h, a, r):
        acts, Q = self.forward(h)
        n = len(h)
        delta = r - Q.gather(1, a[:, None]).squeeze(1)             # dopamine
        g = self.W[a]                                               # attention feedback from the chosen unit
        self.W.index_add_(0, a, self.eta * delta[:, None] * acts[-1] / n)
        self.c.index_add_(0, a, self.eta * delta / n)
        for l in reversed(range(len(self.V))):
            tag = g * (acts[l + 1] > 0).float()                     # synaptic tag: feedback x post active
            g_next = tag @ self.V[l]
            self.V[l] += self.eta * (delta[:, None] * tag).T @ acts[l] / n
            self.b[l] += self.eta * (delta[:, None] * tag).mean(0)
            g = g_next
        return delta.abs()

    def learn(self, h, cache, a, r, y):
        surprise = self.update(h, a, r)
        if self.replay:
            self._store(h, a, r)
            for _ in range(self.replay):
                idx = torch.randint(0, self.n_buf, (len(h),), device=h.device)
                self.update(self.buf_h[idx], self.buf_a[idx], self.buf_r[idx])
        return surprise

    def _store(self, h, a, r):
        if self.buf_h is None:
            self.buf_h = torch.zeros(self.cap, h.shape[1], device=h.device)
            self.buf_a = torch.zeros(self.cap, dtype=torch.long, device=h.device)
            self.buf_r = torch.zeros(self.cap, device=h.device)
        for i in range(len(h)):
            self.buf_h[self.ptr], self.buf_a[self.ptr], self.buf_r[self.ptr] = h[i], a[i], r[i]
            self.ptr = (self.ptr + 1) % self.cap
            self.n_buf = min(self.n_buf + 1, self.cap)


class SpikingHidden:
    """A spiking hidden layer that learns from reward, with eligibility traces (e-prop style).

    Input rates are turned back into spikes; hidden neurons are LIF. For each synapse j<-k the
    eligibility trace is
        e_jk = (1/T) sum_t psi_j(t) * xbar_k(t)
    where psi is the pseudo-derivative (how close neuron j was to firing) and xbar the filtered
    input spikes. It is computed locally, during the trial. After the trial a learning signal L_j
    arrives and dV_jk = eta * L_j * e_jk.

    credit='agrel' : Q-values, L_j = delta * W_aj (dopamine x attention feedback from the chosen unit)
    credit='pg'    : actor-critic policy gradient, L_j = delta * sum_a B_ja (1[a chosen] - pi_a)
                     with delta = r - V(x) from a critic neuron (reward-based e-prop, Bellec 2020)
    feedback='sym' : B = W^T (the feedback weights match the forward weights)
    feedback='random': B is fixed and random (feedback alignment, Lillicrap 2016): no weight
                     transport needed, which is the more brain-plausible version
    """
    uses_labels = False

    def __init__(self, d, A, hidden=400, T=20, beta=0.9, eta=0.2, eta_out=None, tau=0.05, credit="agrel",
                 feedback="sym", h_scale=1.0, X=None, device="cpu", **_):
        self.T, self.beta, self.A, self.eta, self.tau = T, beta, A, eta, tau
        # output and critic learning rate; the policy-gradient readout needs a bigger one
        self.eta_out = eta_out if eta_out is not None else (eta if credit == "agrel" else 1.0)
        self.credit, self.feedback, self.h_scale = credit, feedback, h_scale
        V = torch.randn(hidden, d, device=device) / d ** 0.5
        self.V = V * calibrate(V, (X / h_scale).clamp(0, 1), T, beta, target=0.1)
        self.b = torch.zeros(hidden, device=device)
        self.W = torch.zeros(A, hidden, device=device)
        self.c = torch.zeros(A, device=device)
        self.v = torch.zeros(hidden, device=device)          # critic (pg only)
        self.cv = torch.zeros((), device=device)
        self.B = torch.randn(A, hidden, device=device) * 0.1 if feedback == "random" else None

    def _hidden(self, h):
        sin = poisson_encode((h / self.h_scale).clamp(0, 1), self.T)
        S, Vm = lif(sin @ self.V.T + self.b, self.beta)
        return sin, S, Vm

    def _out(self, rate):
        z = rate @ self.W.T + self.c
        return F.softmax(z / self.tau, 1) if self.credit == "agrel" else F.softmax(z, 1), z

    def act(self, h, train):
        sin, S, Vm = self._hidden(h)
        rate = S.mean(0)
        pi, z = self._out(rate)
        return pi, (sin, S, Vm, rate, z)

    def learn(self, h, cache, a, r, y):
        sin, S, Vm, rate, z = cache
        n = len(h)
        oh = onehot(a, self.A)
        if self.credit == "agrel":
            delta = r - z.gather(1, a[:, None]).squeeze(1)
            out_err = oh                                         # only the chosen unit learns
            fb = (self.W if self.B is None else self.B)[a]       # (n, H)
        else:
            delta = r - (rate @ self.v + self.cv)
            pi = F.softmax(z, 1)
            out_err = oh - pi
            Bm = self.W if self.B is None else self.B
            fb = out_err @ Bm
            self.v += 0.1 * delta @ rate / n
            self.cv += 0.1 * delta.mean()
        L = delta[:, None] * fb                                  # learning signal per hidden neuron
        psi = pseudo_derivative(Vm)                              # (T, n, H)
        xbar = low_pass(sin, self.beta)                          # (T, n, D)
        # dV_jk = eta * sum_b L_bj * (1/T) sum_t psi_tbj * xbar_tbk
        dV = torch.einsum("tbj,tbk->jk", psi * L.unsqueeze(0), xbar) / self.T
        self.V += self.eta * dV / n
        self.b += self.eta * (L * psi.mean(0)).mean(0)
        self.W += self.eta_out * (delta[:, None] * out_err).T @ rate / n
        self.c += self.eta_out * (delta[:, None] * out_err).mean(0)
        return delta.abs()


# ============================================================== hybrid: spiking net + modern optimizer

class SurrogateSNN(nn.Module):
    def __init__(self, d, A, hidden, T, beta):
        super().__init__()
        self.fc1, self.fc2, self.val = nn.Linear(d, hidden), nn.Linear(hidden, A), nn.Linear(hidden, 1)
        self.T, self.beta = T, beta

    def forward(self, x):
        sin = poisson_encode(x, self.T)
        I = self.fc1(sin)                                        # (T, B, H)
        v = torch.zeros_like(I[0]); s = torch.zeros_like(I[0]); total = 0
        for t in range(self.T):
            v = self.beta * v + I[t] - s.detach()                # reset by subtraction
            s = spike(v - 1.0)
            total = total + s
        rate = total / self.T
        return self.fc2(rate) * 5.0, self.val(rate).squeeze(1)


class SurrogateLearner:
    """Spiking network trained with surrogate gradients through time (BPTT).
    mode='reinforce': reward-only. Loss = -(r - V(x)) log pi_a - 0.01 H(pi) + 0.5 (r - V(x))^2
    mode='supervised': cross-entropy with the true label (a ceiling for spiking networks)."""

    def __init__(self, d, A, hidden=400, T=20, beta=0.9, lr=1e-3, mode="reinforce", h_scale=1.0,
                 device="cpu", **_):
        self.net = SurrogateSNN(d, A, hidden, T, beta).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.mode, self.h_scale = mode, h_scale
        self.uses_labels = mode == "supervised"
        self.needs_grad = True

    def act(self, h, train):
        with torch.no_grad():
            logits, _ = self.net((h / self.h_scale).clamp(0, 1))
        return F.softmax(logits, 1), None

    def learn(self, h, cache, a, r, y):
        logits, V = self.net((h / self.h_scale).clamp(0, 1))
        if self.mode == "supervised":
            loss = F.cross_entropy(logits, y)
            adv = None
        else:
            logp = F.log_softmax(logits, 1)
            adv = (r - V).detach()
            ent = -(logp.exp() * logp).sum(1)
            loss = (-(adv * logp.gather(1, a[:, None]).squeeze(1)) - 0.01 * ent + 0.5 * (r - V) ** 2).mean()
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        return None if adv is None else adv.abs()


def build_learner(name, d, A, X, device, h_scale, **kw):
    common = dict(device=device, X=X, h_scale=h_scale)
    table = {
        "logreg":       lambda: Supervised(d, A, hidden=0, **common, **kw),
        "mlp":          lambda: Supervised(d, A, hidden=kw.pop("hidden_n", 256), **common, **kw),
        "old_rule":     lambda: OldRule(d, A, **common, **kw),
        "actor_critic": lambda: ActorCritic(d, A, **common, **kw),
        "agrel":        lambda: AGREL(d, A, **common, **kw),
        "agrel_deep":   lambda: AGREL(d, A, hidden=(256, 128), **common, **kw),
        "agrel_sleep":  lambda: AGREL(d, A, replay=kw.pop("replay", 2), **common, **kw),
        "agrel_snn":    lambda: SpikingHidden(d, A, credit="agrel", feedback="sym", **common, **kw),
        "eprop_sym":    lambda: SpikingHidden(d, A, credit="pg", feedback="sym", eta=kw.pop("eta", 0.3), **common, **kw),
        "eprop_random": lambda: SpikingHidden(d, A, credit="pg", feedback="random", eta=kw.pop("eta", 0.3), **common, **kw),
        "sg_reinforce": lambda: SurrogateLearner(d, A, mode="reinforce", **common, **kw),
        "sg_supervised": lambda: SurrogateLearner(d, A, mode="supervised", **common, **kw),
    }
    return table[name]()
