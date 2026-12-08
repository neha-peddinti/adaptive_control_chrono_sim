"""Figures for one experiment, saved as PNG + PDF in results/baselines/<experiment>/figures/.

    python3 -m baselines.analysis.figures results/baselines/E1_circle_center

  trajectories      true paths of every baseline over the stiffness map
  error_vs_time     cross-track error vs time, with the left/right Kphi ratio under the rover
  per_lap           RMS cross-track error per lap
  summary_bars      RMS / max cross-track error and final position error
  model_params      B1 disturbance estimate and B2b slip coefficients vs time
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines.analysis.aggregate import collect
from baselines.common import BASELINE_COLORS, BASELINE_LABELS, load_yaml, read_csv
from baselines.paths.reference import path_from_config
from baselines.terrain.maps import load_map, render_map


def _trials(exp_dir):
    out = {}
    for d in sorted(Path(exp_dir).glob("trials/*")):
        if (d / "control_log.csv").exists() and (d / "metrics.json").exists():
            out[d.name] = (d.name.split("__s")[0], read_csv(d / "control_log.csv"))
    return out


def _save(fig, fig_dir, name):
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{name}.png", dpi=150)
    fig.savefig(fig_dir / f"{name}.pdf")
    plt.close(fig)


def trajectories(exp_dir, trials, cfg, fig_dir):
    smap = load_map(cfg["map"])
    path = path_from_config(cfg["path"], smap)
    fig, ax = plt.subplots(figsize=(7, 6))
    render_map(ax, smap, alpha=0.6)
    ax.plot(path.xy[:, 0], path.xy[:, 1], "k--", lw=1.2, label="reference")
    for name, (b, log) in trials.items():
        ax.plot(log["x"], log["y"], color=BASELINE_COLORS.get(b), lw=1.2, label=name)
    pad = 1.0
    ax.set_xlim(path.xy[:, 0].min() - pad, path.xy[:, 0].max() + pad)
    ax.set_ylim(path.xy[:, 1].min() - pad, path.xy[:, 1].max() + pad)
    ax.set_title(f"{cfg['name']}: true trajectories")
    ax.legend(fontsize=8, loc="upper right")
    _save(fig, fig_dir, "trajectories")


def error_vs_time(exp_dir, trials, cfg, fig_dir):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for name, (b, log) in trials.items():
        ax.plot(log["t"], 100 * log["cte_true"], color=BASELINE_COLORS.get(b), lw=1, label=name)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(ylabel="cross-track error (cm)\n+ = left of path", title=f"{cfg['name']}: tracking error")
    ax.legend(fontsize=8)
    # stiffness asymmetry under the rover (same for all trials up to path deviation; use the first)
    _, log = next(iter(trials.values()))
    left = 0.5 * (log["w0_kphi"] + log["w2_kphi"])
    right = 0.5 * (log["w1_kphi"] + log["w3_kphi"])
    ax2.plot(log["t"], right / left, color="k", lw=1)
    ax2.axhline(1, color="k", lw=0.5, ls=":")
    ax2.set(xlabel="time (s)", ylabel="Kphi right / left")
    _save(fig, fig_dir, "error_vs_time")


def per_lap(exp_dir, rows, fig_dir, name):
    lap_keys = sorted(k for k in rows[0] if k.startswith("rms_cte_lap"))
    bases = list(dict.fromkeys(r["baseline"] for r in rows))
    width = 0.8 / max(1, len(bases))
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, b in enumerate(bases):
        group = [r for r in rows if r["baseline"] == b]
        means = [100 * np.mean([r[k] for r in group]) for k in lap_keys]
        stds = [100 * np.std([r[k] for r in group]) if len(group) > 1 else 0 for k in lap_keys]
        x = np.arange(len(lap_keys)) + i * width
        ax.bar(x, means, width, yerr=stds if any(stds) else None, color=BASELINE_COLORS.get(b),
               label=BASELINE_LABELS.get(b, b))
    ax.set_xticks(np.arange(len(lap_keys)) + width * (len(bases) - 1) / 2)
    ax.set_xticklabels([k.replace("rms_cte_lap", "lap ") for k in lap_keys])
    ax.set(ylabel="RMS cross-track error (cm)", title=f"{name}: error per lap")
    ax.legend(fontsize=8)
    _save(fig, fig_dir, "per_lap")


def summary_bars(exp_dir, rows, fig_dir, name):
    metrics = [("rms_cte", "RMS cross-track"), ("max_cte", "max cross-track"), ("final_pos_err", "final position")]
    bases = list(dict.fromkeys(r["baseline"] for r in rows))
    fig, axes = plt.subplots(1, len(metrics), figsize=(11, 3.5))
    for ax, (k, label) in zip(axes, metrics):
        vals = [100 * np.mean([r[k] for r in rows if r["baseline"] == b]) for b in bases]
        ax.bar(bases, vals, color=[BASELINE_COLORS.get(b) for b in bases])
        ax.set(title=label, ylabel="cm")
    fig.suptitle(name)
    _save(fig, fig_dir, "summary_bars")


def model_params(exp_dir, trials, fig_dir, name):
    have = {b: log for _, (b, log) in trials.items() if b in ("B1", "B2b")}
    if not have:
        return
    fig, axes = plt.subplots(len(have), 1, figsize=(9, 3.2 * len(have)), squeeze=False)
    for ax, (b, log) in zip(axes[:, 0], have.items()):
        if b == "B1":
            ax.plot(log["t"], log["b0"], label="d_hat v (m/s)")
            ax.plot(log["t"], log["b1"], label="d_hat omega (rad/s)")
            ax.set_title("B1 disturbance estimate")
        else:
            for k in ("A00", "A01", "A10", "A11"):
                ax.plot(log["t"], log[k] / log[k][0], label=f"{k} / initial")
            ax.set_title("B2b slip coefficients (relative to B2a fit)")
        ax.legend(fontsize=8, ncol=4)
        ax.set_xlabel("time (s)")
    fig.suptitle(name)
    _save(fig, fig_dir, "model_params")


def make_all(exp_dir):
    exp_dir = Path(exp_dir)
    trials = _trials(exp_dir)
    rows = collect(exp_dir)
    if not trials or not rows:
        print(f"no finished trials to plot in {exp_dir}")
        return
    cfg = load_yaml(exp_dir / "experiment.yaml")
    fig_dir = exp_dir / "figures"
    trajectories(exp_dir, trials, cfg, fig_dir)
    error_vs_time(exp_dir, trials, cfg, fig_dir)
    per_lap(exp_dir, rows, fig_dir, cfg["name"])
    summary_bars(exp_dir, rows, fig_dir, cfg["name"])
    model_params(exp_dir, trials, fig_dir, cfg["name"])
    print(f"figures written to {fig_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp_dir")
    make_all(ap.parse_args().exp_dir)


if __name__ == "__main__":
    main()
