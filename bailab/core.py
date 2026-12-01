"""Shared pieces: data, device, spiking neurons, input encoding.

Everything is PyTorch so the same code runs on a laptop CPU or an NVIDIA GPU (the 3060 Ti).
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_all(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


@dataclass
class Dataset:
    name: str
    Xtr: torch.Tensor   # (N, D) float in [0, 1]
    ytr: torch.Tensor   # (N,) int
    Xte: torch.Tensor
    yte: torch.Tensor
    n_classes: int = 10


def load_dataset(name: str, device: torch.device, n_train: int | None = None) -> Dataset:
    """digits: the same 8x8 UCI digits the old bai brain learned (1,400 train / 397 test, fixed split).
    mnist: 28x28 MNIST (60,000 train / 10,000 test)."""
    if name == "digits":
        d = np.load(os.path.join(DATA, "digits.npz"))
        X, y = d["X"].astype(np.float32), d["y"].astype(np.int64)
        idx = np.random.RandomState(0).permutation(len(X))   # fixed split, independent of the run seed
        tr, te = idx[:1400], idx[1400:]
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    elif name == "mnist":
        d = np.load(os.path.join(DATA, "mnist.npz"))
        Xtr, ytr = d["Xtr"].astype(np.float32) / 255.0, d["ytr"].astype(np.int64)
        Xte, yte = d["Xte"].astype(np.float32) / 255.0, d["yte"].astype(np.int64)
    else:
        raise ValueError(name)
    if n_train:
        Xtr, ytr = Xtr[:n_train], ytr[:n_train]
    t = lambda a: torch.from_numpy(a).to(device)
    return Dataset(name, t(Xtr), t(ytr), t(Xte), t(yte))


# ------------------------------------------------------------------ spiking neurons

def poisson_encode(x: torch.Tensor, T: int, p_max: float = 0.5) -> torch.Tensor:
    """Rate coding: pixel brightness x in [0,1] -> spike probability x*p_max per time step.
    Returns (T, B, D) spikes in {0,1}."""
    return (torch.rand((T,) + tuple(x.shape), device=x.device) < x.unsqueeze(0) * p_max).float()


def low_pass(s: torch.Tensor, decay: float) -> torch.Tensor:
    """Presynaptic trace xbar(t) = decay * xbar(t-1) + s(t), over the time axis 0."""
    out = torch.empty_like(s)
    acc = torch.zeros_like(s[0])
    for t in range(s.shape[0]):
        acc = decay * acc + s[t]
        out[t] = acc
    return out


def lif(current: torch.Tensor, beta: float = 0.9, thr: float = 1.0):
    """Leaky integrate-and-fire, no gradient. current: (T, B, N) input current per step.
    v(t) = beta * v(t-1) + I(t) - thr * s(t-1);  s(t) = [v(t) >= thr]   (reset by subtraction)
    Returns spikes (T,B,N) and membrane potentials (T,B,N)."""
    T = current.shape[0]
    v = torch.zeros_like(current[0])
    s = torch.zeros_like(current[0])
    S, V = torch.empty_like(current), torch.empty_like(current)
    for t in range(T):
        v = beta * v + current[t] - thr * s
        s = (v >= thr).float()
        S[t], V[t] = s, v
    return S, V


def pseudo_derivative(v: torch.Tensor, thr: float = 1.0, gamma: float = 0.3) -> torch.Tensor:
    """e-prop pseudo-derivative psi = gamma * max(0, 1 - |v - thr| / thr). Stands in for ds/dv,
    which is zero almost everywhere for a real spike."""
    return gamma * torch.clamp(1.0 - (v - thr).abs() / thr, min=0.0)


class SpikeFn(torch.autograd.Function):
    """Heaviside spike in the forward pass, fast-sigmoid surrogate gradient in the backward pass
    (Zenke & Ganguli 2018; Neftci, Mostafa & Zenke 2019)."""

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v >= 0).float()

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g / (1.0 + 10.0 * v.abs()) ** 2


spike = SpikeFn.apply


def calibrate(W: torch.Tensor, X: torch.Tensor, T: int, beta: float, target: float = 0.08,
              bias: torch.Tensor | None = None, iters: int = 12) -> float:
    """Find a gain g so that LIF neurons driven by g*W reach about `target` spikes per step."""
    lo, hi = 0.01, 50.0
    x = X[: min(256, len(X))]
    for _ in range(iters):
        g = (lo * hi) ** 0.5
        I = poisson_encode(x, T) @ (g * W).T
        if bias is not None:
            I = I + bias
        rate = lif(I, beta)[0].mean().item()
        lo, hi = (g, hi) if rate < target else (lo, g)
    return (lo * hi) ** 0.5
