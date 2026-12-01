"""Stage 1: how an image becomes neural activity (the "eyes and visual cortex").

pixels  : no neurons, the raw image (for the non-spiking methods and ceilings)
random  : a fixed, randomly wired spiking layer. This is what the old bai brain had: its cortex never
          learned, only the connections to the voice did.
stdp    : a spiking layer that learns its own features with no labels and no reward: competitive
          spike-timing plasticity with lateral inhibition and adaptive thresholds
          (a simplified Diehl & Cook 2015).
"""
from __future__ import annotations

import torch

from .core import calibrate, lif, low_pass, poisson_encode


class Pixels:
    spiking = False

    def __init__(self, d_in, **_):
        self.dim = d_in

    def __call__(self, x):
        return x, None


class RandomSNN:
    """Fixed random spiking layer. Output: spike count / T per neuron (a firing rate)."""
    spiking = True

    def __init__(self, d_in, n=1000, T=25, beta=0.9, X=None, device="cpu", **_):
        self.dim, self.T, self.beta = n, T, beta
        W = torch.randn(n, d_in, device=device) / d_in ** 0.5
        self.bias = 0.05 * torch.randn(n, device=device)
        self.W = W * calibrate(W, X, T, beta, bias=self.bias)

    def __call__(self, x):
        S, V = lif(poisson_encode(x, self.T) @ self.W.T + self.bias, self.beta)
        return S.mean(0), (S, V)


class STDPLayer:
    """Competitive spike-timing plasticity (no labels, no reward).

    Each time step:
      v_j(t)   = beta * v_j(t-1) + sum_k w_jk s_k(t) - theta_j        (theta_j: adaptive threshold)
      winners  = the k neurons with the highest v above 1 (lateral inhibition, k-winners-take-all)
      s_j(t)   = 1 for winners; their v resets to 0, everyone else is pushed down by `inh`
      xbar_k(t)= decay * xbar_k(t-1) + s_k(t)                          (presynaptic trace)
    Learning (only when a neuron spikes, so it is spike-timing based):
      dw_jk    = eta * s_j(t) * (xbar_k(t)/|xbar(t)| - w_jk) -> w_j drifts toward the input pattern
                                                               that just made it fire
      dtheta_j = alpha * (rate_j - target)                  -> neurons that win too often get harder
                                                               to fire, so all neurons get used
    Input first passes a retina: ON and OFF channels around the average image (no labels).
    Without it, every digit looks about the same to the neurons and they all learn the average.
    The result: each neuron becomes a detector for one kind of stroke or digit shape.
    """
    spiking = True

    def __init__(self, d_in, n=400, T=25, beta=0.9, k=4, device="cpu", eta=0.5, alpha=0.02,
                 inh=0.5, target=None, X=None, init="random", **_):
        self.dim, self.T, self.beta = n, T, beta
        # retina: ON and OFF channels around the average image (no labels used), like the old
        # bai retina's centre-surround cells. Doubles the input size.
        self.mu = X.mean(0) if X is not None else torch.full((d_in,), 0.3, device=device)
        self.span = (X - self.mu).abs().quantile(0.99).item() if X is not None else 1.0
        d_in = 2 * d_in
        self.d_in = d_in
        self.k = k
        self.eta, self.alpha, self.inh = eta, alpha, inh
        self.target = target if target is not None else self.k / n
        if init == "data" and X is not None:
            # each neuron starts as a noisy copy of a random training image (no labels used)
            idx = torch.randint(0, len(X), (n,), device=X.device)
            self.W = (self.retina(X[idx]) + 0.2 * torch.rand(n, d_in, device=device)).clamp(min=0)
        else:
            self.W = torch.rand(n, d_in, device=device) * 0.3
        self.theta = torch.zeros(n, device=device)
        self.gain = 4.0
        self.decay = 0.8

    def retina(self, x):
        c = (x - self.mu) / self.span
        return torch.cat([c.clamp(min=0), (-c).clamp(min=0)], 1).clamp(max=1)

    def run(self, x, learn=False, eta_scale=None):
        T, B = self.T, x.shape[0]
        x = self.retina(x)
        sin = poisson_encode(x, T)
        xbar = low_pass(sin, self.decay)
        v = torch.zeros(B, self.dim, device=x.device)
        counts = torch.zeros_like(v)
        dW = torch.zeros_like(self.W) if learn else None
        Wn = self.W / (self.W.norm(dim=1, keepdim=True) + 1e-6) * self.gain
        for t in range(T):
            v = self.beta * v + sin[t] @ Wn.T - self.theta
            above = v - 1.0
            top = torch.topk(above, self.k, dim=1)
            s = torch.zeros_like(v)
            s.scatter_(1, top.indices, (top.values > 0).float())
            fired = s.sum(1, keepdim=True)
            v = torch.where(s > 0, torch.zeros_like(v), v - self.inh * fired)
            counts += s
            if learn:
                post = s if eta_scale is None else s * eta_scale[:, None]
                xb = xbar[t] / (xbar[t].norm(dim=1, keepdim=True) + 1e-6)
                dW += post.T @ xb - post.sum(0)[:, None] * self.W
        return counts / T, dW

    def learn_batch(self, x, eta_scale=None):
        rate, dW = self.run(x, learn=True, eta_scale=eta_scale)
        self.W += self.eta * dW / x.shape[0]
        self.W.clamp_(min=0)
        self.theta += self.alpha * (rate.mean(0) - self.target) * self.T
        return rate

    def pretrain(self, X, epochs=1, batch=64, log=None):
        for ep in range(epochs):
            perm = torch.randperm(len(X), device=X.device)
            for i in range(0, len(X), batch):
                self.learn_batch(X[perm[i:i + batch]])
            if log:
                log(f"  stdp pretrain epoch {ep + 1}/{epochs}: "
                    f"{(self.theta > 0).float().mean().item():.0%} of neurons have raised thresholds")

    def __call__(self, x):
        rate, _ = self.run(x)
        return rate, None


FEATURES = {"pixels": Pixels, "random": RandomSNN, "stdp": STDPLayer}
