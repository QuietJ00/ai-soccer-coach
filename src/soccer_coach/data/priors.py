"""Toy-centred Gaussian log-rate priors (ML 6 p.35-36; Deep Learning 7).

Only action effects use toy knowledge. Score, manpower, workload and time have
zero prior means and are estimated from data. These priors encode assumptions;
they do not identify causal effects from confounded observations (Bayes Net 3).
"""

from __future__ import annotations

import math

import numpy as np

from soccer_coach.data.transition_model import FEATURE_NAMES
from soccer_coach.mdp.spaces import Stance, SubType
from soccer_coach.mdp.toy_model import ToyParams


def toy_prior_means(params: ToyParams | None = None) -> np.ndarray:
    """Return (for/against, feature) means in the serialized reference coding.

    Multipliers are relative to BALANCED/NONE, as in the regression. Sub effects
    exclude the separate fatigue reset, already encoded by the goal features.
    The intercept remains unpenalized, preserving training-mean calibration.
    """
    params = params or ToyParams()
    means = np.zeros((2, len(FEATURE_NAMES)))
    for side, (stance, sub) in enumerate(
        ((params.stance_us, params.sub_us), (params.stance_them, params.sub_them))
    ):
        for j, name in enumerate(FEATURE_NAMES):
            if name.startswith("stance:"):
                means[side, j] = math.log(
                    stance[Stance[name.split(":")[1]]] / stance[Stance.BALANCED]
                )
            elif name.startswith("sub:"):
                means[side, j] = math.log(sub[SubType[name.split(":")[1]]] / sub[SubType.NONE])
    return means
