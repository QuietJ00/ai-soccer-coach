"""Choose the transition model the coach plans with: hand-set toy, StatsBomb-fitted data,
or the prior-anchored hybrid (data fit with a Gaussian prior centred on the toy effects).

The data/hybrid models read only the committed ``data/fitted/params*.json`` (numpy, no network).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, get_args

from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.mdp.transition import TransitionModel

ModelName = Literal["toy", "data", "hybrid"]
MODEL_NAMES: tuple[str, ...] = get_args(ModelName)
DEFAULT_MODEL: ModelName = "toy"
MODEL_KO = {
    "toy": "toy (손으로 정한 파라미터)",
    "data": "data (StatsBomb 230경기 학습)",
    "hybrid": "hybrid (toy 사전분포 + StatsBomb MAP)",
}
HYBRID_PARAMS_FILE = "params_hybrid.json"


def load_model(name: ModelName = DEFAULT_MODEL) -> TransitionModel:
    """Return a fresh TransitionModel by name."""
    if name == "toy":
        return ToyTransitionModel()
    if name in ("data", "hybrid"):
        from soccer_coach.data.transition_model import DEFAULT_PARAMS, DataTransitionModel

        if name == "data":
            return DataTransitionModel.load()
        return DataTransitionModel.load(DEFAULT_PARAMS.with_name(HYBRID_PARAMS_FILE))
    raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")


def load_models(names: Sequence[str] = MODEL_NAMES) -> dict[str, TransitionModel]:
    """Return fresh TransitionModels keyed by model name."""
    return {name: load_model(name) for name in names}  # type: ignore[arg-type]
