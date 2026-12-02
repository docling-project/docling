# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""A gradient-boosted tree ensemble for binary classification, evaluated with numpy.

The trees are stored as flat arrays in a ``.npz`` file, so no training
library is needed at run time. A sample goes left at a node when its
feature is at most the node's threshold, and a missing (NaN) feature goes to
the side the node learned for missing values. The probability is the
logistic function of the baseline plus the leaf values of all trees.

The file holds only numeric arrays and a JSON list of feature names, and it
is read with ``allow_pickle=False``, so it cannot run code. Its arrays are
checked when the ensemble is built, so a bad file fails at load time.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
# Rows scored at once: predict's temporary arrays take about 30 KB per row,
# so its memory stays near 65 MB on any page (measured with 400 trees).
CHUNK_ROWS = 2048

_ARRAYS = ("feature", "threshold", "left", "right", "missing_left", "leaf", "value")


@dataclass(frozen=True)
class TreeEnsemble:
    """Trees as arrays of shape (trees, nodes); unused nodes are leaves of value 0.

    A split node's children come after it in its tree, so every path ends at
    a leaf in at most ``nodes - 1`` steps.
    """

    names: tuple[str, ...]  # Feature names, in column order.
    baseline: float
    feature: np.ndarray  # Feature column of each node (any column at a leaf).
    threshold: np.ndarray
    left: np.ndarray  # Child node indices.
    right: np.ndarray
    missing_left: np.ndarray  # Where a NaN feature goes.
    leaf: np.ndarray
    value: np.ndarray  # Leaf values.
    no_key: float = 0.0  # Below this probability, a value keeps no key.
    levels: int = field(init=False, repr=False)  # Steps to reach every leaf.

    def __post_init__(self) -> None:
        self._check()
        object.__setattr__(self, "levels", self.depth)

    def _check(self) -> None:
        """Raise ValueError unless the arrays describe valid trees over ``names``."""
        if len(set(self.names)) != len(self.names) or not self.names:
            raise ValueError("feature names must be non-empty and distinct")
        shape = self.leaf.shape
        if len(shape) != 2 or 0 in shape:
            raise ValueError(f"trees must be a non-empty 2-d array, got {shape}")
        for name in _ARRAYS:
            if getattr(self, name).shape != shape:
                raise ValueError(
                    f"{name} has shape {getattr(self, name).shape}, expected {shape}"
                )
        if not np.isfinite(self.baseline) or not np.isfinite(self.value).all():
            raise ValueError("baseline and leaf values must be finite")
        if not 0.0 <= self.no_key <= 1.0:
            raise ValueError(f"no_key {self.no_key} is not a probability")
        if ((self.feature < 0) | (self.feature >= len(self.names))).any():
            raise ValueError("a feature index is out of range")
        split = ~self.leaf
        parent = np.broadcast_to(np.arange(shape[1]), shape)[split]
        for name in ("left", "right"):
            child = getattr(self, name)[split]
            if ((child <= parent) | (child >= shape[1])).any():
                raise ValueError(f"a {name} child index is out of range")

    @property
    def depth(self) -> int:
        """Longest root-to-leaf path, in edges."""
        trees, nodes = self.leaf.shape
        depth = np.zeros((trees, nodes), dtype=np.int64)
        # Children come after their parent, so one pass in node order suffices.
        for n in range(nodes):
            split = ~self.leaf[:, n]
            rows = np.flatnonzero(split)
            depth[rows, self.left[rows, n]] = depth[rows, n] + 1
            depth[rows, self.right[rows, n]] = depth[rows, n] + 1
        return int(depth.max())

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Probability of the positive class for each row of ``x``."""
        if x.ndim != 2 or x.shape[1] != len(self.names):
            raise ValueError(
                f"expected rows of {len(self.names)} features, got shape {x.shape}"
            )
        out = np.zeros(len(x))
        for start in range(0, len(x), CHUNK_ROWS):
            out[start : start + CHUNK_ROWS] = self._predict(
                x[start : start + CHUNK_ROWS]
            )
        return out

    def _predict(self, x: np.ndarray) -> np.ndarray:
        # The trees were fitted on float32 features.
        x = x.astype(np.float32).astype(np.float64)
        trees = self.leaf.shape[0]
        # One walker per (row, tree); only walkers not yet at a leaf move on.
        row = np.repeat(np.arange(len(x)), trees)
        tree = np.tile(np.arange(trees), len(x))
        node = np.zeros(len(row), dtype=np.int64)
        walking = np.flatnonzero(~self.leaf[tree, node])
        for _ in range(self.levels):
            if not len(walking):
                break
            t, n = tree[walking], node[walking]
            sample = x[row[walking], self.feature[t, n]]
            go_left = np.where(
                np.isnan(sample),
                self.missing_left[t, n],
                sample <= self.threshold[t, n],
            )
            n = np.where(go_left, self.left[t, n], self.right[t, n])
            node[walking] = n
            walking = walking[~self.leaf[t, n]]
        leaves = self.value[tree, node].reshape(len(x), trees)
        raw = self.baseline + leaves.sum(axis=1)
        return 1.0 / (1.0 + np.exp(-raw))

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            format_version=np.array(FORMAT_VERSION),
            names=np.array(json.dumps(list(self.names))),
            baseline=np.array(self.baseline),
            no_key=np.array(self.no_key),
            feature=self.feature,
            threshold=self.threshold,
            left=self.left,
            right=self.right,
            missing_left=self.missing_left,
            leaf=self.leaf,
            value=self.value,
        )

    @classmethod
    def load(cls, path: Path, names: Sequence[str] | None = None) -> TreeEnsemble:
        """Read and check a saved ensemble; with ``names``, its features must be these."""
        with np.load(path, allow_pickle=False) as data:
            missing = {"format_version", "names", "baseline", "no_key", *_ARRAYS}
            missing -= set(data.files)
            if missing:
                raise ValueError(f"{path}: not a tree file, missing {sorted(missing)}")
            version = int(data["format_version"])
            if version != FORMAT_VERSION:
                raise ValueError(
                    f"{path}: tree format {version}, expected {FORMAT_VERSION}"
                )
            stored = json.loads(str(data["names"]))
            if not isinstance(stored, list) or not all(
                isinstance(n, str) for n in stored
            ):
                raise ValueError(f"{path}: feature names are not a list of strings")
            if names is not None and list(stored) != list(names):
                raise ValueError(
                    f"{path}: the trees were fitted on other features than this "
                    "version of Docling computes"
                )
            try:
                return cls(
                    names=tuple(stored),
                    baseline=float(data["baseline"]),
                    feature=data["feature"].astype(np.int64),
                    threshold=data["threshold"].astype(np.float64),
                    left=data["left"].astype(np.int64),
                    right=data["right"].astype(np.int64),
                    missing_left=data["missing_left"].astype(bool),
                    leaf=data["leaf"].astype(bool),
                    value=data["value"].astype(np.float64),
                    no_key=float(data["no_key"]),
                )
            except ValueError as error:
                raise ValueError(f"{path}: {error}") from error
