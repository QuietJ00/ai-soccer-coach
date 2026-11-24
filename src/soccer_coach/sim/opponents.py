"""Random opponents: every match is played against a differently parameterised toy world.

An opponent is a `ToyParams` drawn at random around the hand-set defaults: how strong both
attacks are, how well they counter when we attack, how hard they push when behind, how
quickly our team tires, how often cards fly. The coach never sees these numbers; it can
only learn from what happens on the pitch.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from soccer_coach.mdp.spaces import Stance
from soccer_coach.mdp.toy_model import ToyParams


@dataclass(frozen=True)
class Opponent:
    """The hidden profile behind one match (shown to the viewer after the match)."""

    attack_us: float  # multiplier on our goal rate
    attack_them: float  # multiplier on their goal rate
    counter: float  # how much more they score when we attack
    low_block: float  # how much our attacking stance is blunted (<1 = blunted)
    press_when_behind: float  # score_effect_them
    fatigue_first_half: float
    fatigue_second_half: float
    red_card: float

    def params(self) -> ToyParams:
        base = ToyParams()
        stance_us = {k: v * self.attack_us for k, v in base.stance_us.items()}
        stance_us[Stance.ATTACKING] *= self.low_block
        stance_them = {k: v * self.attack_them for k, v in base.stance_them.items()}
        stance_them[Stance.ATTACKING] *= self.counter
        return replace(
            base,
            stance_us=stance_us,
            stance_them=stance_them,
            score_effect_them=self.press_when_behind,
            fatigue_rise_prob=(self.fatigue_first_half, self.fatigue_second_half),
            red_card_prob_us=self.red_card,
            red_card_prob_them=self.red_card,
        )

    def describe(self) -> str:
        def level(x: float, low: float, high: float, words: tuple[str, str, str]) -> str:
            return words[0] if x < low else words[2] if x > high else words[1]

        parts = [
            f"우리 공격력 x{self.attack_us:.2f}",
            f"상대 공격력 x{self.attack_them:.2f}",
            "역습 " + level(self.counter, 0.95, 1.1, ("약함", "보통", "강함")),
            "밀집수비 " + level(self.low_block, 0.92, 1.05, ("강함", "보통", "약함")),
            "지면 압박 " + level(self.press_when_behind, 0.08, 0.18, ("약함", "보통", "강함")),
            "체력 소모 " + level(self.fatigue_second_half, 0.16, 0.25, ("느림", "보통", "빠름")),
        ]
        return " · ".join(parts)


def random_opponent(rng: random.Random) -> Opponent:
    return Opponent(
        attack_us=math.exp(rng.gauss(0, 0.25)),
        attack_them=math.exp(rng.gauss(0, 0.25)),
        counter=rng.uniform(0.85, 1.25),
        low_block=rng.uniform(0.85, 1.15),
        press_when_behind=rng.uniform(0.0, 0.3),
        fatigue_first_half=rng.uniform(0.02, 0.1),
        fatigue_second_half=rng.uniform(0.1, 0.35),
        red_card=rng.uniform(0.002, 0.008),
    )


def held_out_opponents(n: int = 40, seed: int = 2024) -> list[Opponent]:
    """A fixed set of opponents the coach never trains against, for measuring its level."""
    rng = random.Random(f"held-out-{seed}")
    return [random_opponent(rng) for _ in range(n)]
