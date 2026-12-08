"""Baseline twist models. make_model(name, cfg) builds one from configs/models.yaml."""

from baselines.models.dob import DOBModel
from baselines.models.nominal import NominalModel
from baselines.models.slip_ls import SlipLSModel
from baselines.models.slip_rls import SlipRLSModel


def make_model(name, cfg):
    if name == "B0":
        return NominalModel()
    if name == "B1":
        return DOBModel(**cfg["B1"])
    if name == "B2a":
        return SlipLSModel(**cfg["B2a"])
    if name == "B2b":
        return SlipRLSModel(**cfg["B2b"])
    raise ValueError(f"unknown baseline {name!r}; expected B0, B1, B2a or B2b")
