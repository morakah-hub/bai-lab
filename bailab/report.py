"""Collect every result file into RESULTS.md plus charts in results/figures/.

    python -m bailab.report
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st

from .core import HERE
from .grid import DIGITS, MNIST, result_name

OLD_BAI = 0.302   # the old 100,000-neuron brain, 51,938 lessons, 8 hours (brain/runs/lesson1)


def _load(out):
    res = {}
    for f in glob.glob(os.path.join(out, "*.json")):
        if os.path.basename(f).startswith("evolve_rules"):
            continue
        with open(f) as fh:
            r = json.load(fh)
        res[r["name"]] = r
    return res


def _fmt(xs):
    if not xs:
        return "-"
    m = st.mean(xs)
    return f"{m:.1%}" + (f" ± {st.stdev(xs):.1%}" if len(xs) > 1 else "")


def table(dataset, grid, res):
    rows = []
    for label, feat, learner, extra in grid:
        runs = [r for s in range(10) if (r := res.get(result_name(dataset, feat, learner, extra, s)))]
        if not runs:
            continue
        rows.append({
            "label": label, "features": feat, "learner": learner, "n": len(runs),
            "final": [r["final_test_acc"] for r in runs], "best": [r["best_test_acc"] for r in runs],
            "probe": [r["probe_acc"] for r in runs if r.get("probe_acc") is not None],
            "lessons": runs[0]["lessons"], "sec": st.mean(r["seconds"] for r in runs),
            "labels": runs[0]["uses_labels"], "diverged": sum(r.get("diverged", False) for r in runs),
            "curves": [r["curve"] for r in runs],
        })
    return rows


def plot(dataset, rows, figdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    os.makedirs(figdir, exist_ok=True)
    files = []
    reward_rows = [r for r in rows if not r["labels"]]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.2))
    labels = [r["label"] for r in rows][::-1]
    vals = [st.mean(r["final"]) for r in rows][::-1]
    cols = ["#9aa5b1" if r["labels"] else ("#c0504d" if "Old" in r["label"] else "#2f6db5") for r in rows][::-1]
    ax.barh(labels, vals, color=cols)
    if dataset == "digits":
        ax.axvline(OLD_BAI, color="#c0504d", ls="--", lw=1)
        ax.text(OLD_BAI, -0.9, " old bai brain 30.2%", color="#c0504d", fontsize=8, va="center")
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.1%}", va="center", fontsize=8)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("accuracy on images never used for learning")
    ax.set_title(f"{dataset}: blue = reward only, red = old bai rule, grey = sees labels", fontsize=10)
    fig.tight_layout()
    p = os.path.join(figdir, f"{dataset}_bars.png"); fig.savefig(p, dpi=130); plt.close(fig); files.append(p)

    fig, ax = plt.subplots(figsize=(9, 5))
    for r in reward_rows:
        c = r["curves"][0]
        xs = [pt["lessons"] for pt in c]
        ys = [st.mean(cv[i]["test_acc"] for cv in r["curves"] if i < len(cv)) for i in range(len(c))]
        ax.plot(xs, ys, label=r["label"], lw=1.2)
    if dataset == "digits":
        ax.axhline(OLD_BAI, color="k", ls="--", lw=1, label="old bai brain (8 h)")
    ax.set_xlabel("lessons (one image, one try, one right/wrong)")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=6, ncol=2)
    ax.set_title(f"{dataset}: learning from right/wrong only")
    fig.tight_layout()
    p = os.path.join(figdir, f"{dataset}_curves.png"); fig.savefig(p, dpi=130); plt.close(fig); files.append(p)
    return files


def evolve_section(out, figdir):
    files = sorted(glob.glob(os.path.join(out, "evolve_rules_s*.json")))
    if not files:
        return []
    ds = []
    for fpath in files:
        with open(fpath) as fh:
            ds.append(json.load(fh))
    d = ds[-1]
    lines = ["## Experiment B: when does learning during life pay off?", "",
             f"Evolution strategy, {d['settings']['gens']} generations, population {d['settings']['pop']}, "
             f"{len(ds)} seed(s), averaged. "
             "Score = average taste per step (+1 food eaten, -1 poison eaten). The best possible is about +0.5, "
             "because half the items are food.", "",
             "| world | brain | score | first quarter of life | last quarter of life |",
             "|---|---|---|---|---|"]
    for i, r in enumerate(d["runs"]):
        same = [dd["runs"][i] for dd in ds if i < len(dd["runs"])]
        f = lambda k: st.mean(x[k] for x in same)
        lines.append(f"| {r['world']} | {r['brain']} | {f('final'):+.3f} | {f('early'):+.3f} | {f('late'):+.3f} |")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        worlds = list(dict.fromkeys(r["world"] for r in d["runs"]))
        fig, axs = plt.subplots(1, len(worlds), figsize=(4 * len(worlds), 3.2), sharey=True)
        for ax, w in zip(axs if len(worlds) > 1 else [axs], worlds):
            for r in d["runs"]:
                if r["world"] == w:
                    c = r["life_curve"]
                    k = 5
                    sm = [sum(c[max(0, i - k):i + 1]) / len(c[max(0, i - k):i + 1]) for i in range(len(c))]
                    ax.plot(sm, label=r["brain"])
            ax.set_title(w); ax.set_xlabel("step of life")
        axs[0].set_ylabel("taste per step"); axs[0].legend(fontsize=7)
        fig.tight_layout()
        os.makedirs(figdir, exist_ok=True)
        fig.savefig(os.path.join(figdir, "evolve_life_curves.png"), dpi=130); plt.close(fig)
        lines += ["", f"Reward at each step of life, one seed ({os.path.basename(files[-1])}):", "",
                  "![life curves](results/figures/evolve_life_curves.png)"]
    except Exception:
        pass
    return lines


def main(out=None):
    out = out or os.path.join(HERE, "results")
    figdir = os.path.join(out, "figures")
    res = _load(out)
    lines = ["# bai lab results", "",
             "_Generated by `python -m bailab.report` from the files in `results/`. Do not edit by hand._", ""]
    for dataset, grid in (("digits", DIGITS), ("mnist", MNIST)):
        rows = table(dataset, grid, res)
        if not rows:
            continue
        lines += [f"## {dataset}", ""]
        if dataset == "digits":
            lines += [f"Old bai brain for comparison: **{OLD_BAI:.1%}** after 51,938 lessons (8 hours, 100,000 neurons).", ""]
        lines += ["| method | features | learns from | final test accuracy | best | feature probe* | lessons | time per run |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            src = "labels (ceiling)" if r["labels"] else "right/wrong only"
            div = f" ({r['diverged']} diverged)" if r["diverged"] else ""
            lines.append(f"| {r['label']}{div} | {r['features']} | {src} | {_fmt(r['final'])} | {_fmt(r['best'])} | "
                         f"{_fmt(r['probe'])} | {r['lessons']:,} | {r['sec']:.0f} s |")
        lines += ["", f"Seeds per row: {max(r['n'] for r in rows)}. "
                  "*Feature probe: a label-trained readout on the same features, i.e. the most a perfect readout "
                  "could get. It is a diagnostic, not a reward-only result.", ""]
        for p in plot(dataset, rows, figdir):
            lines.append(f"![{os.path.basename(p)}](results/figures/{os.path.basename(p)})")
        lines.append("")
    lines += evolve_section(out, figdir)
    path = os.path.join(HERE, "RESULTS.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
