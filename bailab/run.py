"""Run one experiment: features + learner on a dataset, reward-only lessons, test on unseen images.

Example:
    python -m bailab.run --dataset digits --features stdp --learner agrel --epochs 40
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from .core import HERE, load_dataset, pick_device, seed_all
from .features import FEATURES
from .learners import build_learner


def probe(feat, ds, device, epochs=60):
    """Diagnostic, uses labels: how well could a perfect trained readout do on these features?
    (Same idea as the old bai brain's 'perfect offline readout ~45%'.) Not a reward-only result."""
    with torch.no_grad():
        Htr = torch.cat([feat(ds.Xtr[i:i + 512])[0] for i in range(0, len(ds.Xtr), 512)])
        Hte = torch.cat([feat(ds.Xte[i:i + 512])[0] for i in range(0, len(ds.Xte), 512)])
    lin = torch.nn.Linear(Htr.shape[1], ds.n_classes).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
    for _ in range(epochs):
        perm = torch.randperm(len(Htr), device=device)
        for i in range(0, len(Htr), 256):
            idx = perm[i:i + 256]
            loss = F.cross_entropy(lin(Htr[idx]), ds.ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (lin(Hte).argmax(1) == ds.yte).float().mean().item()


def evaluate(feat, learner, X, y, batch=512):
    correct = 0
    with torch.no_grad():
        for i in range(0, len(X), batch):
            h, _ = feat(X[i:i + batch])
            pi, _ = learner.act(h, train=False)
            correct += (pi.argmax(1) == y[i:i + batch]).sum().item()
    return correct / len(X)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="digits", choices=["digits", "mnist"])
    p.add_argument("--features", default="pixels", choices=list(FEATURES))
    p.add_argument("--learner", default="agrel")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--n-feat", type=int, default=None, help="neurons in the feature layer")
    p.add_argument("--stdp-epochs", type=int, default=3)
    p.add_argument("--online-stdp", action="store_true",
                   help="keep the STDP layer learning during the reward lessons, gated by surprise |delta|")
    p.add_argument("--n-train", type=int, default=None)
    p.add_argument("--evals", type=int, default=20, help="test points along the run")
    p.add_argument("--set", nargs="*", default=[], help="learner settings, e.g. eta=0.02 tau=0.1")
    p.add_argument("--tag", default="")
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    a = p.parse_args(argv)

    device = pick_device(a.device)
    seed_all(a.seed)
    ds = load_dataset(a.dataset, device, a.n_train)
    d_in = ds.Xtr.shape[1]
    t0 = time.time()
    log = lambda m: print(m, flush=True)
    name = f"{a.dataset}_{a.features}_{a.learner}{('_' + a.tag) if a.tag else ''}_s{a.seed}"
    log(f"== {name} on {device}")

    fkw = {"device": device, "X": ds.Xtr}
    if a.n_feat:
        fkw["n"] = a.n_feat
    elif a.features != "pixels":
        fkw["n"] = 400 if a.dataset == "digits" else 1600
    feat = FEATURES[a.features](d_in, **fkw)
    if a.features == "stdp":
        feat.pretrain(ds.Xtr, epochs=a.stdp_epochs, log=log)


    with torch.no_grad():
        H = torch.cat([feat(ds.Xtr[i:i + 512])[0] for i in range(0, min(len(ds.Xtr), 2048), 512)])
    h_scale = max(H.quantile(0.99).item(), 1e-3)

    kw = {}
    for s in a.set:
        k, v = s.split("=")
        kw[k] = eval(v)
    # every learner sees activity scaled to about [0, 1] (rate / its 99th percentile)
    learner = build_learner(a.learner, feat.dim, ds.n_classes, H / h_scale, device, 1.0, **kw)
    featfn = feat
    feat = lambda x: (lambda h: (h[0] / h_scale, h[1]))(featfn(x))
    feat_dim = featfn.dim

    n = len(ds.Xtr)
    total = a.epochs * n
    every = max(total // a.evals, a.batch)
    curve, lessons, next_eval, correct_run, seen_run = [], 0, every, 0, 0
    diverged = False
    for ep in range(a.epochs):
        if diverged:
            break
        perm = torch.randperm(n, device=device)
        for i in range(0, n, a.batch):
            idx = perm[i:i + a.batch]
            x, y = ds.Xtr[idx], ds.ytr[idx]
            with torch.no_grad():
                h, _ = feat(x)
            pi, cache = learner.act(h, train=True)
            if not torch.isfinite(pi).all():
                log(f"  DIVERGED at {lessons} lessons (weights blew up); stopping this run")
                diverged = True
                break
            act = torch.multinomial(pi, 1).squeeze(1)              # try an answer
            r = (act == y).float()                                  # right or wrong: the only feedback
            if learner.uses_labels or getattr(learner, "needs_grad", False):
                surprise = learner.learn(h, cache, act, r, y)
            else:
                with torch.no_grad():
                    surprise = learner.learn(h, cache, act, r, None)
            if a.online_stdp and a.features == "stdp" and surprise is not None:
                with torch.no_grad():
                    featfn.learn_batch(x, eta_scale=surprise)
            correct_run += r.sum().item(); seen_run += len(r)
            lessons += len(idx)
            if lessons >= next_eval or (ep == a.epochs - 1 and i + a.batch >= n):
                acc = evaluate(feat, learner, ds.Xte, ds.yte)
                curve.append({"lessons": lessons, "test_acc": acc, "train_reward": correct_run / seen_run})
                log(f"  {lessons:>8} lessons | test {acc:6.1%} | reward while learning {correct_run / seen_run:6.1%}"
                    f" | {time.time() - t0:5.0f}s")
                correct_run = seen_run = 0
                next_eval += every

    if not curve:
        curve.append({"lessons": lessons, "test_acc": 0.0, "train_reward": 0.0})
    pr = probe(feat, ds, device) if a.features != "pixels" else None
    res = {
        "name": name, "dataset": a.dataset, "features": a.features, "learner": a.learner, "tag": a.tag,
        "seed": a.seed, "epochs": a.epochs, "lessons": lessons, "batch": a.batch,
        "uses_labels": learner.uses_labels, "diverged": diverged, "online_stdp": a.online_stdp, "settings": kw,
        "n_feat": feat_dim, "final_test_acc": curve[-1]["test_acc"],
        "best_test_acc": max(c["test_acc"] for c in curve), "probe_acc": pr, "curve": curve,
        "seconds": round(time.time() - t0, 1), "device": str(device),
    }
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, name + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    log(f"== done: final {res['final_test_acc']:.1%}, best {res['best_test_acc']:.1%}"
        + (f", feature probe {pr:.1%}" if pr is not None else "") + f", {res['seconds']}s")
    return res


if __name__ == "__main__":
    main()
