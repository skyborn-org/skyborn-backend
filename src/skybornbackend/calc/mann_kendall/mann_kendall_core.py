"""Pure-Rust backend compiled via ``_backend_rs`` for Mann-Kendall trend kernels."""

from __future__ import annotations

from skybornbackend._backend_rs.mann_kendall import (
    grouped_correlated_stats_batch,
    grouped_sen_slope_batch,
    mk_batch_v2,
    mk_grouped_batch_v2,
    mk_hamed_rao_score_var_sen_batch,
    mk_partial_batch_v2,
    mk_score_var_batch,
    mk_score_var_sen_batch,
    mk_yue_wang_score_var_sen_batch,
    partial_stats_batch,
    partial_stats_sen_batch,
    sen_slope_batch,
)

__all__ = [
    "grouped_correlated_stats_batch",
    "grouped_sen_slope_batch",
    "mk_batch_v2",
    "mk_grouped_batch_v2",
    "mk_hamed_rao_score_var_sen_batch",
    "mk_partial_batch_v2",
    "mk_score_var_batch",
    "mk_score_var_sen_batch",
    "mk_yue_wang_score_var_sen_batch",
    "partial_stats_batch",
    "partial_stats_sen_batch",
    "sen_slope_batch",
]
