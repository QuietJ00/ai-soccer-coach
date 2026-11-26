import pytest

from soccer_coach.mdp.spaces import initial_state, legal_actions
from soccer_coach.mdp.toy_model import ToyParams, ToyTransitionModel
from soccer_coach.solver.mixture import MixtureModel


def test_weights_within_tolerance_are_renormalised():
    m = MixtureModel(
        [ToyTransitionModel(), ToyTransitionModel(ToyParams(base_rate=0.1))], [0.3, 0.7 + 5e-10]
    )
    assert sum(m.weights) == pytest.approx(1.0, abs=1e-15)
    s = initial_state()
    for a in legal_actions(s):
        assert sum(p for _, p in m.outcomes(s, a)) == pytest.approx(1.0, abs=1e-12)


def test_weights_off_by_more_than_tolerance_are_rejected():
    with pytest.raises(ValueError):
        MixtureModel([ToyTransitionModel()], [0.9])
