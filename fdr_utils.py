#!/usr/bin/env python3
"""Lightweight BH-FDR fallback utilities (no statsmodels dependency)."""

import numpy as np


def multipletests_fdr_bh(p_values, alpha=0.05):
    """
    Statsmodels-like Benjamini-Hochberg correction.

    Returns:
        reject, p_adjusted, _, _
    """
    p = np.asarray(p_values, dtype=float)
    n = p.size
    if n == 0:
        return np.array([], dtype=bool), np.array([], dtype=float), alpha, alpha

    order = np.argsort(p)
    p_sorted = p[order]
    rank = np.arange(1, n + 1, dtype=float)

    p_adj_sorted = p_sorted * n / rank
    p_adj_sorted = np.minimum.accumulate(p_adj_sorted[::-1])[::-1]
    p_adj_sorted = np.clip(p_adj_sorted, 0.0, 1.0)

    p_adj = np.empty_like(p_adj_sorted)
    p_adj[order] = p_adj_sorted
    reject = p_adj <= alpha
    return reject, p_adj, alpha, alpha
