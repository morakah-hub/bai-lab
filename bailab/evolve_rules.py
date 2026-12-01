"""Experiment B: when does learning during life pay off, and can evolution invent the learning rule?

The old bai ecosystem found that learning during life gave no benefit: evolution alone did as well.
Our guess: the world never changed between or within lives, so evolution could simply hard-wire
"eat the food" and there was nothing left to learn. This experiment tests that directly.

The world: each step a creature sees an item of one of two colors and decides to eat it or not.
Eating good food: +1. Eating poison: -1. Not eating: 0. Which color is food depends on the world:
  stable    : the same color is food in every life (like the old ecosystem)
  switching : at birth, the food color is picked at random. The creature must find out by tasting.
  reversal  : random at birth, and it flips halfway through life.

The brains (evolved with an evolution strategy, OpenAI-ES):
  fixed     : weights evolved, no plasticity at all.
  hand_rule : weights evolved, plus the old bai-style reward-modulated Hebbian rule
              dw = eta * m * pre * post, where only eta is evolved.
  evolved   : weights evolved AND the learning rule itself evolved, per layer
              dw = eta * m * (A*pre*post + B*pre + C*post + D)        (Najarro & Risi 2020, ABCD rule)
  m is the dopamine-like signal: the taste after eating (+1/-1), 0 if it didn't eat.

Run: python -m bailab.evolve_rules --gens 300
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from .core import HERE, pick_device, seed_all

I, H = 5, 8            # inputs: 2 color channels, 2 noise channels, bias; hidden neurons
N_W = H * I + H        # weights: input->hidden, hidden->output


def n_params(brain):
    return N_W + {"fixed": 0, "hand_rule": 2, "evolved": 10}[brain]


def live(theta, brain, world, K, L, device, record=False):
    """Run K lives of length L for every individual. theta: (P, n_params). Returns fitness (P,)
    and, if record, the mean reward at each step of life (L,)."""
    P = theta.shape[0]
    B = P * K
    th = theta.repeat_interleave(K, 0)
    W1 = th[:, : H * I].reshape(B, H, I).clone()
    W2 = th[:, H * I: N_W].reshape(B, 1, H).clone()
    rule = th[:, N_W:]
    food = torch.randint(0, 2, (B,), device=device) if world != "stable" else torch.zeros(B, dtype=torch.long, device=device)
    total = torch.zeros(B, device=device)
    per_step = torch.zeros(L, device=device)
    for t in range(L):
        if world == "reversal" and t == L // 2:
            food = 1 - food
        color = torch.randint(0, 2, (B,), device=device)
        x = torch.zeros(B, I, device=device)
        x[torch.arange(B), color] = 1.0
        x[:, 2:4] = torch.randn(B, 2, device=device) * 0.5
        x[:, 4] = 1.0
        h = torch.tanh(torch.bmm(W1, x[:, :, None])).squeeze(2)          # (B, H)
        p = torch.sigmoid(torch.bmm(W2, h[:, :, None]).squeeze(2).squeeze(1) * 3)
        eat = (torch.rand(B, device=device) < p).float()
        m = eat * torch.where(color == food, 1.0, -1.0)                  # taste = dopamine
        total += m
        per_step[t] = m.mean()
        if brain == "hand_rule":
            e1, e2 = rule[:, 0:1, None], rule[:, 1:2, None]
            W1 += e1 * m[:, None, None] * h[:, :, None] * x[:, None, :]
            W2 += e2 * m[:, None, None] * eat[:, None, None] * h[:, None, :]
        elif brain == "evolved":
            A1, B1, C1, D1, e1, A2, B2, C2, D2, e2 = [rule[:, i, None, None] for i in range(10)]
            pre1, post1 = x[:, None, :], h[:, :, None]
            W1 += e1 * m[:, None, None] * (A1 * pre1 * post1 + B1 * pre1 + C1 * post1 + D1)
            pre2, post2 = h[:, None, :], eat[:, None, None]
            W2 += e2 * m[:, None, None] * (A2 * pre2 * post2 + B2 * pre2 + C2 * post2 + D2)
        if brain != "fixed":
            W1.clamp_(-5, 5); W2.clamp_(-5, 5)
    fit = (total / L).reshape(P, K).mean(1)
    return (fit, per_step) if record else fit


def evolve(brain, world, gens, pop, K, L, sigma, lr, device, log):
    n = n_params(brain)
    mu = torch.zeros(n, device=device)
    mu[:N_W] = 0.1 * torch.randn(N_W, device=device)
    history = []
    for g in range(gens):
        eps = torch.randn(pop // 2, n, device=device)
        eps = torch.cat([eps, -eps])                                         # mirrored sampling
        fit = live(mu + sigma * eps, brain, world, K, L, device)
        rank = fit.argsort().argsort().float()
        util = rank / (len(rank) - 1) - 0.5                                  # rank-normalized fitness
        mu += lr / (pop * sigma) * (util @ eps)
        if g % max(1, gens // 10) == 0 or g == gens - 1:
            score = live(mu[None], brain, world, 256, L, device).item()
            history.append({"gen": g, "fitness": score})
            log(f"    gen {g:4d}  mean reward per step {score:+.3f}")
    final, curve = live(mu[None], brain, world, 2000, L, device, record=True)
    return final.item(), curve.tolist(), history


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--gens", type=int, default=300)
    p.add_argument("--pop", type=int, default=256)
    p.add_argument("--lives", type=int, default=8, help="lives per individual per generation")
    p.add_argument("--life", type=int, default=60, help="steps per life")
    p.add_argument("--sigma", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--worlds", nargs="*", default=["stable", "switching", "reversal"])
    p.add_argument("--brains", nargs="*", default=["fixed", "hand_rule", "evolved"])
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    a = p.parse_args(argv)
    device = pick_device(a.device)
    seed_all(a.seed)
    log = lambda m: print(m, flush=True)
    out = {"settings": vars(a), "device": str(device), "runs": []}
    for world in a.worlds:
        for brain in a.brains:
            t0 = time.time()
            log(f"== world={world} brain={brain}")
            final, curve, hist = evolve(brain, world, a.gens, a.pop, a.lives, a.life, a.sigma, a.lr, device, log)
            L = len(curve)
            first, last = sum(curve[:L // 4]) / (L // 4), sum(curve[-L // 4:]) / (L // 4)
            log(f"   final {final:+.3f} per step | first quarter of life {first:+.3f} -> last quarter {last:+.3f}"
                f" | {time.time() - t0:.0f}s")
            out["runs"].append({"world": world, "brain": brain, "final": final, "early": first, "late": last,
                                "life_curve": curve, "history": hist, "seconds": round(time.time() - t0, 1)})
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"evolve_rules_s{a.seed}.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    main()
