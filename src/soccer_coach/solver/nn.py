"""Minimal numpy neural network: a ReLU MLP, backprop, Adam, weight averaging."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np


class MLP:
    """Fully connected network with ReLU hidden layers and a linear output layer."""

    def __init__(self, n_in: int, hidden: Sequence[int], n_out: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        sizes = [n_in, *hidden, n_out]
        pairs = zip(sizes[:-1], sizes[1:], strict=True)
        self.W = [rng.normal(0, np.sqrt(2 / m), (m, n)) for m, n in pairs]
        self.b = [np.zeros(n) for n in sizes[1:]]

    @property
    def hidden(self) -> tuple[int, ...]:
        return tuple(w.shape[1] for w in self.W[:-1])

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)[0]

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Output and the layer inputs needed by `backward`."""
        acts = [x]
        for w, b in zip(self.W[:-1], self.b[:-1], strict=True):
            acts.append(np.maximum(acts[-1] @ w + b, 0.0))
        return acts[-1] @ self.W[-1] + self.b[-1], acts

    def backward(
        self, acts: list[np.ndarray], d_out: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Gradients of the loss w.r.t. weights and biases, given dLoss/dOutput."""
        gW: list[np.ndarray] = [np.empty(0)] * len(self.W)
        gb: list[np.ndarray] = [np.empty(0)] * len(self.b)
        delta = d_out
        for k in reversed(range(len(self.W))):
            gW[k] = acts[k].T @ delta
            gb[k] = delta.sum(axis=0)
            if k:
                delta = (delta @ self.W[k].T) * (acts[k] > 0)
        return gW, gb

    def copy(self) -> MLP:
        net = self.__class__.__new__(self.__class__)
        net.W = [w.copy() for w in self.W]
        net.b = [b.copy() for b in self.b]
        return net

    def save(self, path: str | Path, **meta: str | float) -> None:
        arrays = {f"W{k}": w for k, w in enumerate(self.W)}
        arrays |= {f"b{k}": b for k, b in enumerate(self.b)}
        arrays |= {f"meta_{k}": np.array(v) for k, v in meta.items()}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> tuple[MLP, dict[str, str | float]]:
        with np.load(path) as data:
            n = sum(1 for k in data.files if k.startswith("W"))
            net = cls.__new__(cls)
            net.W = [data[f"W{k}"] for k in range(n)]
            net.b = [data[f"b{k}"] for k in range(n)]
            meta = {k[5:]: data[k].item() for k in data.files if k.startswith("meta_")}
        return net, meta


class Adam:
    def __init__(self, net: MLP, lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999) -> None:
        self.lr, self.b1, self.b2, self.t = lr, b1, b2, 0
        self.m = [np.zeros_like(p) for p in (*net.W, *net.b)]
        self.v = [np.zeros_like(p) for p in (*net.W, *net.b)]

    def step(self, net: MLP, gW: list[np.ndarray], gb: list[np.ndarray]) -> None:
        self.t += 1
        bias1, bias2 = 1 - self.b1**self.t, 1 - self.b2**self.t  # once per step, not per tensor
        for p, g, m, v in zip((*net.W, *net.b), (*gW, *gb), self.m, self.v, strict=True):
            m *= self.b1  # in place: same arithmetic as b1 * m + (1 - b1) * g
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * (m / bias1) / (np.sqrt(v / bias2) + 1e-8)


def blend(avg: MLP, net: MLP, decay: float) -> None:
    """avg <- decay * avg + (1 - decay) * net (exponential moving average of weights)."""
    for a, p in zip((*avg.W, *avg.b), (*net.W, *net.b), strict=True):
        a *= decay
        a += (1 - decay) * p
