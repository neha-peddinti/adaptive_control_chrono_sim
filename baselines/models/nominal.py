"""B0: nominal no-slip differential drive."""

from baselines.models.base import TwistModel


class NominalModel(TwistModel):
    name = "B0"
