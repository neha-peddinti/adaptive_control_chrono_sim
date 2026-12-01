"""Run every (baseline, seed) trial of an experiment, then aggregate and plot.

    python3 -m baselines.runs.run_experiment baselines/configs/experiments/E1_circle_center.yaml \
        --baselines B0 B1 B2a --seeds 42

Trials that already have metrics.json are skipped (rerun with --force), so an
interrupted experiment can be resumed with the same command. Progress goes to
the console and to results/baselines/<experiment>/status.json.
"""

import argparse
import time
import traceback

from baselines.analysis import aggregate, figures
from baselines.common import RESULTS_ROOT, load_yaml, save_json, save_yaml
from baselines.runs.run_single import run_trial, trial_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", help="experiment yaml")
    ap.add_argument("--baselines", nargs="+", help="override the yaml's baseline list")
    ap.add_argument("--seeds", nargs="+", type=int, help="override the yaml's seed list")
    ap.add_argument("--noise-scale", type=float)
    ap.add_argument("--force", action="store_true", help="rerun trials that already finished")
    args = ap.parse_args()

    cfg = load_yaml(args.experiment)
    baselines = args.baselines or cfg["baselines"]
    seeds = args.seeds or cfg["seeds"]
    exp_dir = RESULTS_ROOT / cfg["name"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, exp_dir / "experiment.yaml")

    trials = [(b, s) for s in seeds for b in baselines]
    status = {"experiment": cfg["name"], "trials": {f"{b}__s{s}": "pending" for b, s in trials}}
    t_start = time.time()
    for i, (b, s) in enumerate(trials, 1):
        key = f"{b}__s{s}"
        if (trial_dir(cfg["name"], b, s) / "metrics.json").exists() and not args.force:
            print(f"[{i}/{len(trials)}] {key}: already done, skipping", flush=True)
            status["trials"][key] = "done (cached)"
            continue
        print(f"[{i}/{len(trials)}] {key}: starting ({(time.time() - t_start) / 60:.0f} min elapsed)", flush=True)
        status["trials"][key] = "running"
        save_json(status, exp_dir / "status.json")
        try:
            run_trial(cfg, b, s, args.noise_scale)
            status["trials"][key] = "done"
        except Exception:
            traceback.print_exc()
            status["trials"][key] = "failed"
        save_json(status, exp_dir / "status.json")

    aggregate.write_summary(exp_dir)
    figures.make_all(exp_dir)
    print(f"Finished {cfg['name']} in {(time.time() - t_start) / 60:.0f} min. "
          f"Summary: {exp_dir / 'summary.csv'}  Figures: {exp_dir / 'figures'}", flush=True)


if __name__ == "__main__":
    main()
