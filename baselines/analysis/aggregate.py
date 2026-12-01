"""Collect per-trial metrics into results/baselines/<experiment>/summary.csv (+ summary.md).

    python3 -m baselines.analysis.aggregate results/baselines/E1_circle_center

Rows: one per trial, plus one "mean" row per baseline (mean, and std when >1 seed).
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from baselines.common import BASELINES, load_json

KEY_METRICS = ("rms_cte", "max_cte", "final_pos_err", "rms_cte_lap1", "rms_cte_lap2",
               "final_est_err", "mean_solve_ms")


def collect(exp_dir):
    rows = []
    for mfile in sorted(Path(exp_dir).glob("trials/*/metrics.json")):
        baseline, seed = mfile.parent.name.split("__s")
        rows.append({"baseline": baseline, "seed": int(seed), **load_json(mfile)})
    order = {b: i for i, b in enumerate(BASELINES)}
    rows.sort(key=lambda r: (order.get(r["baseline"], 99), r["seed"]))
    return rows


def write_summary(exp_dir):
    exp_dir = Path(exp_dir)
    rows = collect(exp_dir)
    if not rows:
        print(f"no finished trials in {exp_dir}")
        return []
    keys = list(dict.fromkeys(k for r in rows for k in r))
    means = []
    for b in dict.fromkeys(r["baseline"] for r in rows):
        group = [r for r in rows if r["baseline"] == b]
        m = {"baseline": b, "seed": "mean"}
        for k in keys[2:]:
            vals = [r[k] for r in group if isinstance(r.get(k), (int, float))]
            if vals:
                m[k] = float(np.mean(vals))
                if len(vals) > 1:
                    m[f"{k}_std"] = float(np.std(vals))
        means.append(m)
    all_keys = list(dict.fromkeys(k for r in rows + means for k in r))
    with open(exp_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        for r in rows + means:
            w.writerow(r)

    # readable table (errors in cm)
    cols = [k for k in KEY_METRICS if any(k in m for m in means)]
    lines = ["| baseline | n | " + " | ".join(cols) + " |", "|---" * (len(cols) + 2) + "|"]
    for m in means:
        n = sum(r["baseline"] == m["baseline"] for r in rows)
        cells = []
        for k in cols:
            if k not in m:
                cells.append("")
                continue
            scale = 1.0 if k.endswith("_ms") else 100.0
            cell = f"{scale * m[k]:.1f}"
            if f"{k}_std" in m:
                cell += f" ± {scale * m[f'{k}_std']:.1f}"
            cells.append(cell)
        lines.append(f"| {m['baseline']} | {n} | " + " | ".join(cells) + " |")
    (exp_dir / "summary.md").write_text(
        f"# {exp_dir.name}\n\nErrors in cm (solve time in ms), mean over seeds.\n\n" + "\n".join(lines) + "\n")
    return rows + means


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp_dir")
    args = ap.parse_args()
    write_summary(args.exp_dir)
    print((Path(args.exp_dir) / "summary.md").read_text())


if __name__ == "__main__":
    main()
