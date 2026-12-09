#!/usr/bin/env python3
"""
Export a trained KNODE model to a plain-text file for the C++ MPC
(include/sim_tools/KnodeModel.h), so C++ needs no JSON / torch dependency.

Format (whitespace separated, one block per line):
  knode_model 1
  dt context_s
  tau_v k_v tau_w k_w
  n_feat  feat_name ...
  n_in    input_mean ...
          input_std ...
          out_scale(3)
  n_layers
  rows cols  W (row-major) ...  b ...        (one line per layer)
  test_x (n_in raw inputs)  test_out (3)     (self-check: f_NN(test_x))

Usage:  ~/knode-venv/bin/python -m knode.export_model proprio_seed0 [none_seed0 ...]
Writes knode/models/<name>/model.txt
"""

import os
import sys

import numpy as np
import torch

from knode.compare import load_model
from knode.train import MODELS_DIR


def export(name):
    d = os.path.join(MODELS_DIR, name)
    spec, m = load_model(d)
    feats = spec["context_features"]
    n_in = len(spec["input_mean"])
    fk = spec["f_known"]
    rng = np.random.default_rng(0)
    x = (np.array(spec["input_mean"]) + rng.standard_normal(n_in) * np.array(spec["input_std"]))
    with torch.no_grad():
        xt = torch.tensor(x[None], dtype=torch.float32)
        out = m(xt[:, :3], xt[:, 3:5], xt[:, 5:]).numpy()[0]
    f = lambda a: " ".join(f"{v:.9g}" for v in np.ravel(a))
    lines = ["knode_model 1",
             f"{spec['dt']:.9g} {spec['context_s']:.9g}",
             f"{fk['tau_v']:.9g} {fk['k_v']:.9g} {fk['tau_w']:.9g} {fk['k_w']:.9g}",
             f"{len(feats)} " + " ".join(feats),
             f"{n_in} " + f(spec["input_mean"]), f(spec["input_std"]), f(spec["out_scale"]),
             str(len(spec["layers"]))]
    for L in spec["layers"]:
        W = np.array(L["W"])
        lines.append(f"{W.shape[0]} {W.shape[1]} " + f(W) + " " + f(L["b"]))
    lines.append(f(x) + " " + f(out))
    path = os.path.join(d, "model.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {path}  ({len(feats)} context features, {len(spec['layers'])} layers)")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["proprio_seed0"]:
        export(n)
