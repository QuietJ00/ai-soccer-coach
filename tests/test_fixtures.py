"""Shared session-scoped test fixtures for loaded/compiled models and baseline solutions.

Lives in `tests/test_fixtures.py` (matching `tests/test_*.py`) so it stays within
`claude`'s allowed file patterns enforced by `scripts/orchestrate.py`. Backed by
`@functools.cache` so importing these fixtures across multiple test modules computes
each model/solution at most once per pytest process.
"""

from __future__ import annotations

import functools

import pytest

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import Policy, Values, initial_state
from soccer_coach.mdp.transition import TransitionModel
from soccer_coach.sim.cross_eval import CrossEval, cross_evaluate
from soccer_coach.sim.models import MODEL_NAMES, load_models
from soccer_coach.solver.value_iteration import CompiledModel, compile_model, solve

DEFAULT_SUB_COST = 0.02


@functools.cache
def cached_raw_models() -> dict[str, TransitionModel]:
    return load_models()


@functools.cache
def cached_compiled_models() -> dict[str, CompiledModel]:
    return {name: compile_model(model) for name, model in cached_raw_models().items()}


@functools.cache
def _cached_solution_impl(
    model_name: str, scheme: RewardScheme, sub_cost: float
) -> tuple[Values, Policy]:
    return solve(cached_compiled_models()[model_name], scheme, sub_cost=sub_cost)


def cached_solution(
    model_name: str = "toy",
    scheme: RewardScheme = RewardScheme.LEAGUE,
    sub_cost: float = DEFAULT_SUB_COST,
) -> tuple[Values, Policy]:
    return _cached_solution_impl(model_name, RewardScheme(scheme), float(sub_cost))


@functools.cache
def cached_cross_eval(
    scheme: RewardScheme = RewardScheme.LEAGUE,
    sub_cost: float = DEFAULT_SUB_COST,
) -> CrossEval:
    return cross_evaluate(scheme, sub_cost, cached_compiled_models())


@pytest.fixture(scope="session")
def session_models() -> dict[str, TransitionModel]:
    return cached_raw_models()


@pytest.fixture(scope="session")
def session_compiled_models() -> dict[str, CompiledModel]:
    return cached_compiled_models()


@pytest.fixture(scope="session")
def session_solutions() -> dict[str, tuple[Values, Policy]]:
    return {name: cached_solution(name) for name in MODEL_NAMES}


@pytest.fixture(scope="session")
def toy_league_solution() -> tuple[Values, Policy]:
    return cached_solution("toy", RewardScheme.LEAGUE, DEFAULT_SUB_COST)


@pytest.fixture(scope="session")
def session_cross_eval() -> CrossEval:
    return cached_cross_eval()


def test_session_fixtures_load_all_models_and_solutions(
    session_models, session_compiled_models, session_solutions, toy_league_solution
):
    assert tuple(session_models) == MODEL_NAMES
    assert tuple(session_compiled_models) == MODEL_NAMES
    assert session_solutions["toy"] is toy_league_solution
    s0 = initial_state()
    for name in MODEL_NAMES:
        values, policy = session_solutions[name]
        assert 0.0 < values[s0] <= 3.0
        assert s0 in policy
