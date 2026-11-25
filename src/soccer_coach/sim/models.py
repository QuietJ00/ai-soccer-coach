"""Choose the transition model the coach plans with: hand-set toy or StatsBomb-fitted data.

The data model reads only the committed ``data/fitted/params.json`` (numpy, no network).
"""

from __future__ import annotations

from typing import Literal, get_args

from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.mdp.transition import TransitionModel

ModelName = Literal["toy", "data"]
MODEL_NAMES: tuple[str, ...] = get_args(ModelName)
DEFAULT_MODEL: ModelName = "toy"
MODEL_KO = {"toy": "toy (손으로 정한 파라미터)", "data": "data (StatsBomb 230경기 학습)"}


def load_model(name: ModelName = DEFAULT_MODEL) -> TransitionModel:
    """Return a fresh TransitionModel by name."""
    if name == "toy":
        return ToyTransitionModel()
    if name == "data":
        from soccer_coach.data.transition_model import DataTransitionModel

        return DataTransitionModel.load()
    raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
