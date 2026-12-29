"""Compare arms across seeds.

python -m geonav report runs/*/eval_10000000.json

A seed is the unit of evidence: episodes are averaged within a run first, and the intervals are
Student-t intervals over seeds. Differences between arms are paired by seed, because the arms
share initial weights, episode list and evaluation noise for a given seed.
"""
import argparse
import collections
import json

import numpy as np
from scipy import stats


def interval(values, level=0.95):
    """Mean and half-width. The half-width is NaN with fewer than two values."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), float("nan")
    return float(v.mean()), float(stats.t.ppf(0.5 + level / 2, len(v) - 1) * stats.sem(v))


def load(paths) -> dict:
    """{(arm, teacher): {seed: run}}, refusing runs that cannot be compared."""
    runs, setups, loaded = collections.defaultdict(dict), set(), []
    for path in paths:
        with open(path) as f:
            run = json.load(f)
        loaded.append((path, run))
        setups.add(
            (run["network"], run["steps"], run["episodes_file"], run["greedy"], len(run["results"]))
        )
    if len(setups) != 1:
        raise ValueError(
            f"runs differ in network, steps, episodes or action choice: {sorted(setups)}"
        )
    for path, run in loaded:
        key = run["arm"] + (f" ({run['teacher']})" if run["arm"] == "F" else "")
        if run["seed"] in runs[key]:
            raise ValueError(f"two results for arm {key} seed {run['seed']}: {path}")
        runs[key][run["seed"]] = run
    return dict(sorted(runs.items()))


def compare(runs, metric="success", group="all") -> list:
    value = lambda run: 100 * run["summary"][group][metric]
    references = "AFCD"
    rows = []
    for a in runs:
        for b in runs:
            if b[0] not in references:
                continue
            if a[0] in references and references.index(a[0]) <= references.index(b[0]):
                continue
            seeds = sorted(set(runs[a]) & set(runs[b]))
            if seeds:
                d = [value(runs[a][s]) - value(runs[b][s]) for s in seeds]
                rows.append((a, b, len(seeds), *interval(d)))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("files", nargs="+")
    runs = load(p.parse_args(argv).files)

    print("Mean over seeds, with 95% interval\n")
    print("| Arm | Seeds | Success % | SPL % | Easy | Medium | Hard | Stop error | Heading error |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm, by_seed in runs.items():
        cells = []
        for group, metric in [("all", "success"), ("all", "spl")]:
            m, h = interval([100 * r["summary"][group][metric] for r in by_seed.values()])
            cells.append(f"{m:.1f} ± {h:.1f}")
        for group in ("easy", "medium", "hard"):
            v = [100 * r["summary"][group]["success"] for r in by_seed.values()
                 if group in r["summary"]]  # fmt: skip
            cells.append(f"{np.mean(v):.1f}" if v else "-")
        for key, unit in [("stop_error", "m"), ("heading_error", "deg")]:
            v = [r["summary"]["all"][key] for r in by_seed.values() if key in r["summary"]["all"]]
            cells.append(f"{np.mean(v):.2f} {unit}" if v else "-")
        print(f"| {arm} | {len(by_seed)} | " + " | ".join(cells) + " |")

    print("\nStop and heading errors are averages over successful episodes only.")
    print("\nSuccess difference in points, paired by seed, with 95% interval\n")
    print("| Comparison | Seeds | Difference | Interval excludes 0 |")
    print("|---|---|---|---|")
    for a, b, n, m, h in compare(runs):
        clear = "yes" if abs(m) > h else "no"
        print(f"| {a} minus {b} | {n} | {m:+.1f} ± {h:.1f} | {clear} |")
