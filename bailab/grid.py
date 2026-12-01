"""The full set of experiments. Skips any run whose result file already exists, so it can be
stopped and restarted at any time.

    python -m bailab.grid --dataset digits            # about 15 min on a laptop CPU
    python -m bailab.grid --dataset mnist             # hours: meant for the GPU desktop
"""
from __future__ import annotations

import argparse
import os
import traceback

from .core import HERE
from . import run as runmod

# (label, features, learner, extra args)  -- label is what the report calls it
DIGITS = [
    ("Old bai, replicated small", "random", "old_rule", ["--set", "eta=0.003"]),
    ("Old rule, faster", "random", "old_rule", ["--set", "eta=0.03", "--tag", "fast"]),
    ("Old rule on pixels", "pixels", "old_rule", ["--set", "eta=0.03"]),
    ("Old rule + STDP features", "stdp", "old_rule", ["--set", "eta=0.03"]),
    ("Dopamine = prediction error (actor-critic), pixels", "pixels", "actor_critic", []),
    ("Actor-critic, random spiking features", "random", "actor_critic", []),
    ("Actor-critic, random spiking features, NOT centered", "random", "actor_critic", ["--set", "center=False", "--tag", "nocenter"]),
    ("Actor-critic + STDP features", "stdp", "actor_critic", []),
    ("Actor-critic + STDP features that keep learning, gated by surprise", "stdp", "actor_critic", ["--online-stdp", "--tag", "online"]),
    ("AGREL (attention-gated), 1 hidden layer", "pixels", "agrel", ["--set", "eta=0.05"]),
    ("AGREL, 2 hidden layers", "pixels", "agrel_deep", ["--set", "eta=0.05"]),
    ("AGREL + sleep replay", "pixels", "agrel_sleep", ["--set", "eta=0.05"]),
    ("AGREL + STDP features", "stdp", "agrel", ["--set", "eta=0.1"]),
    ("AGREL + STDP features + sleep replay", "stdp", "agrel_sleep", ["--set", "eta=0.1"]),
    ("Spiking AGREL (eligibility traces)", "pixels", "agrel_snn", []),
    ("Spiking AGREL + STDP features (all spiking, all local)", "stdp", "agrel_snn", []),
    ("Reward e-prop, symmetric feedback", "pixels", "eprop_sym", []),
    ("Reward e-prop, random feedback", "pixels", "eprop_random", []),
    ("Hybrid: spiking net, surrogate gradients, reward only", "pixels", "sg_reinforce", []),
    ("CEILING: logistic regression (uses labels)", "pixels", "logreg", ["--set", "lr=1e-2"]),
    ("CEILING: backprop MLP (uses labels)", "pixels", "mlp", []),
    ("CEILING: spiking net, surrogate gradients (uses labels)", "pixels", "sg_supervised", []),
]

MNIST = [
    ("Old bai, replicated small", "random", "old_rule", ["--set", "eta=0.003"]),
    ("Old rule + STDP features", "stdp", "old_rule", ["--set", "eta=0.03"]),
    ("Actor-critic + STDP features", "stdp", "actor_critic", []),
    ("AGREL (attention-gated), 1 hidden layer", "pixels", "agrel", ["--set", "eta=0.02"]),
    ("AGREL + sleep replay", "pixels", "agrel_sleep", ["--set", "eta=0.02"]),
    ("AGREL + STDP features + sleep replay", "stdp", "agrel_sleep", ["--set", "eta=0.05"]),
    ("Spiking AGREL (eligibility traces)", "pixels", "agrel_snn", ["--set", "eta=0.05"]),
    ("Spiking AGREL + STDP features (all spiking, all local)", "stdp", "agrel_snn", ["--set", "eta=0.05"]),
    ("Reward e-prop, symmetric feedback", "pixels", "eprop_sym", ["--set", "eta=0.1"]),
    ("Hybrid: spiking net, surrogate gradients, reward only", "pixels", "sg_reinforce", []),
    ("CEILING: logistic regression (uses labels)", "pixels", "logreg", []),
    ("CEILING: backprop MLP (uses labels)", "pixels", "mlp", []),
    ("CEILING: spiking net, surrogate gradients (uses labels)", "pixels", "sg_supervised", []),
]


def result_name(dataset, feat, learner, extra, seed):
    tag = extra[extra.index("--tag") + 1] if "--tag" in extra else ""
    return f"{dataset}_{feat}_{learner}{('_' + tag) if tag else ''}_s{seed}"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="digits", choices=["digits", "mnist"])
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--quick", action="store_true", help="tiny version to check everything runs")
    p.add_argument("--only", default="", help="run only labels containing this text")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    a = p.parse_args(argv)
    grid = DIGITS if a.dataset == "digits" else MNIST
    seeds = a.seeds if a.seeds is not None else ([0] if a.quick or a.dataset == "mnist" else [0, 1, 2])
    epochs = a.epochs or (2 if a.quick else (40 if a.dataset == "digits" else 5))
    extra_common = ["--n-train", "5000", "--stdp-epochs", "1"] if a.quick and a.dataset == "mnist" else []
    if a.dataset == "mnist" and not a.quick:
        extra_common = ["--stdp-epochs", "2"]
    failed = []
    for label, feat, learner, extra in grid:
        if a.only and a.only.lower() not in label.lower():
            continue
        for seed in seeds:
            name = result_name(a.dataset, feat, learner, extra, seed)
            if os.path.exists(os.path.join(a.out, name + ".json")) and not a.quick:
                print(f"-- skip {name} (already done)")
                continue
            args = ["--dataset", a.dataset, "--features", feat, "--learner", learner, "--epochs", str(epochs),
                    "--seed", str(seed), "--device", a.device, "--out", a.out, *extra_common, *extra]
            try:
                runmod.main(args)
            except Exception:
                traceback.print_exc()
                failed.append(name)
    print("\nFAILED: " + ", ".join(failed) if failed else "\nAll runs finished.")


if __name__ == "__main__":
    main()
