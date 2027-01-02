"""Pure-Rust stats (causality, lanczos, mann_kendall) tests and differential parity checks."""

from __future__ import annotations

import numpy as np
import pytest
from _oracle_helpers import load_oracle

from skybornbackend.calc.causality._causality_core import (
    ar1_filter_batch,
    liang_batch,
    liang_single,
)
from skybornbackend.calc.filter._lanczos_core import (
    apply_filter_1d,
    apply_filter_1d_batch,
    apply_filter_1d_batch_skipna,
    apply_filter_1d_periodic,
    apply_filter_2d,
    apply_filter_3d,
    compute_lanczos_weights,
)
from skybornbackend.calc.mann_kendall.mann_kendall_core import (
    grouped_correlated_stats_batch,
    grouped_sen_slope_batch,
    mk_hamed_rao_score_var_sen_batch,
    mk_score_var_batch,
    mk_score_var_sen_batch,
    mk_yue_wang_score_var_sen_batch,
    partial_stats_batch,
    partial_stats_sen_batch,
    sen_slope_batch,
)


def test_causality_and_lanczos_functional():
    # Causality
    t = np.linspace(0.0, 20.0, 80)
    y1 = np.sin(t)
    y2 = np.cos(t)
    t21, tau21 = liang_batch(np.column_stack([y1, y1]), np.column_stack([y2, 0.5 * y2]), 1)
    s_t21, s_tau21, _, _, _ = liang_single(y1, y2, 1)
    assert np.isclose(t21[0], s_t21) and np.isclose(tau21[0], s_tau21)

    rng = np.random.default_rng(11)
    inn = rng.standard_normal((120, 4))
    ar1 = ar1_filter_batch(inn, 0.5, 40)
    assert ar1.shape == (40, 4) and ar1.flags.f_contiguous

    # Lanczos batched parity vs 1D loop
    w, ierr = compute_lanczos_weights(0.2, 11, 1)
    assert ierr == 0 and np.isclose(np.sum(w), 1.0)
    mat = rng.standard_normal((12, 64))
    bat_ref = apply_filter_1d_batch(mat, w, periodic=False)
    bat_per = apply_filter_1d_batch(mat, w, periodic=True)
    for r in range(mat.shape[0]):
        assert np.allclose(bat_ref[r], apply_filter_1d(mat[r], w), atol=1e-14)
        assert np.allclose(bat_per[r], apply_filter_1d_periodic(mat[r], w), atol=1e-14)

    f2d = rng.standard_normal((16, 20))
    out2d = apply_filter_2d(f2d, w, w)
    assert out2d.shape == f2d.shape
    f3d = rng.standard_normal((6, 10, 12))
    w3, _ = compute_lanczos_weights(0.25, 3, 1)
    out3d = apply_filter_3d(f3d, w3, w3, w3)
    assert out3d.shape == f3d.shape


def test_mann_kendall_ci_and_ties():
    rng = np.random.default_rng(7)
    data = np.asfortranarray(rng.normal(0.0, 1.0, size=(36, 5)))
    data[:, 0] += np.linspace(0.0, 5.0, 36)
    data[:4, 1] = 1.0  # ties

    s0, var0 = mk_score_var_batch(data, 0)
    s1, var1 = mk_score_var_batch(data, 1)
    assert s0.shape == (5,) and var0.shape == (5,)
    assert np.array_equal(s0, s1)
    assert s0[0] > 0.0 and np.all(var1 > 0.0)

    slopes = sen_slope_batch(data)
    gslopes = grouped_sen_slope_batch(data, 12)
    assert slopes.shape == (5,) and gslopes.shape == (5,)

    gs, gvar, denom = grouped_correlated_stats_batch(data, 12)
    assert gs.shape == (5,) and gvar.shape == (5,) and denom > 0.0

    cov = np.asfortranarray(rng.normal(0.0, 1.0, size=(36, 5)))
    ps, pvar, ptau = partial_stats_batch(data, cov)
    ps2, pvar2, ptau2, pslope = partial_stats_sen_batch(data, cov)
    assert np.allclose(ps, ps2) and np.allclose(pvar, pvar2) and np.allclose(ptau, ptau2)
    assert pslope.shape == (5,)

    # C-order equivalence
    s_c, v_c, sl_c = mk_score_var_sen_batch(np.ascontiguousarray(data), 1)
    s_f, v_f, sl_f = mk_score_var_sen_batch(data, 1)
    assert np.allclose(s_c, s_f) and np.allclose(v_c, v_f) and np.allclose(sl_c, sl_f)


def test_differential_oracle_causality():
    oracle = load_oracle("calc/causality/_causality_core*.so")
    rng = np.random.default_rng(99)
    y1 = np.sin(np.linspace(0.0, 20.0, 200)) + 0.1 * rng.standard_normal(200)
    y2 = np.roll(y1, 2) + 0.2 * rng.standard_normal(200)

    r_single = np.array(liang_single(y1, y2, 1))
    o_single = np.array(oracle.liang_single(y1, y2, 1))
    assert np.max(np.abs(r_single - o_single)) <= 1e-13

    m1 = rng.standard_normal((160, 25))
    m2 = rng.standard_normal((160, 25))
    rt, rtau = liang_batch(m1, m2, 2)
    ot, otau = oracle.liang_batch(np.asfortranarray(m1), np.asfortranarray(m2), 2)
    assert np.max(np.abs(rt - ot)) <= 1e-13
    assert np.max(np.abs(rtau - otau)) <= 1e-13

    inn = rng.standard_normal((220, 12))
    r_ar = ar1_filter_batch(inn, 0.72, 120)
    o_ar = oracle.ar1_filter_batch(np.asfortranarray(inn), 0.72, 120)
    assert np.max(np.abs(r_ar - o_ar)) <= 1e-13


def test_differential_oracle_lanczos():
    oracle = load_oracle("calc/filter/_lanczos_core*.so")
    rng = np.random.default_rng(55)

    for pt in (1, 2):
        w_r, i_r = compute_lanczos_weights(0.18, 15, pt)
        w_o, i_o = oracle.compute_lanczos_weights(0.18, 15, pt)
        assert i_r == i_o == 0
        assert np.max(np.abs(w_r - w_o)) <= 1e-14

    w, _ = compute_lanczos_weights(0.2, 11, 1)
    s1 = rng.standard_normal(128)
    assert np.max(np.abs(apply_filter_1d(s1, w) - oracle.apply_filter_1d(s1, w))) <= 1e-13
    assert np.max(np.abs(apply_filter_1d_periodic(s1, w) - oracle.apply_filter_1d_periodic(s1, w))) <= 1e-13

    f2 = rng.standard_normal((24, 30))
    r2 = apply_filter_2d(f2, w, w)
    o2 = oracle.apply_filter_2d(np.asfortranarray(f2), w, w)
    assert np.max(np.abs(r2 - o2)) <= 1e-13

    w3, _ = compute_lanczos_weights(0.25, 5, 1)
    f3 = rng.standard_normal((8, 14, 16))
    r3 = apply_filter_3d(f3, w3, w3, w3)
    o3 = oracle.apply_filter_3d(np.asfortranarray(f3), w3, w3, w3)
    assert np.max(np.abs(r3 - o3)) <= 1e-13


@pytest.mark.parametrize("modified", [0, 1])
def test_differential_oracle_mann_kendall(modified):
    oracle = load_oracle("calc/mann_kendall/mann_kendall_core*.so")
    rng = np.random.default_rng(42 + modified)
    data = np.asfortranarray(rng.normal(0.0, 1.0, size=(40, 8)))
    data[:, 0] += np.linspace(-2.0, 3.0, 40)
    data[5:10, 1] = 0.25  # ties
    data[12:15, 1] = -0.5
    cov = np.asfortranarray(rng.normal(0.0, 1.0, size=(40, 8)))

    s_r, v_r = mk_score_var_batch(data, modified)
    s_o, v_o = oracle.mk_score_var_batch(data, modified)
    assert np.allclose(s_r, s_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(v_r, v_o, rtol=1e-13, atol=1e-12)

    sl_r = sen_slope_batch(data)
    sl_o = oracle.sen_slope_batch(data)
    assert np.allclose(sl_r, sl_o, rtol=1e-13, atol=1e-12)

    gsl_r = grouped_sen_slope_batch(data, 8)
    gsl_o = oracle.grouped_sen_slope_batch(data, 8)
    assert np.allclose(gsl_r, gsl_o, rtol=1e-13, atol=1e-12)

    gs_r, gv_r, gd_r = grouped_correlated_stats_batch(data, 8)
    gs_o, gv_o, gd_o = oracle.grouped_correlated_stats_batch(data, 8)
    assert np.allclose(gs_r, gs_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(gv_r, gv_o, rtol=1e-13, atol=1e-12)
    assert np.isclose(gd_r, gd_o, rtol=1e-13, atol=1e-12)

    ps_r, pv_r, pt_r = partial_stats_batch(data, cov)
    ps_o, pv_o, pt_o = oracle.partial_stats_batch(data, cov)
    assert np.allclose(ps_r, ps_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(pv_r, pv_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(pt_r, pt_o, rtol=1e-13, atol=1e-12)

    ps2_r, pv2_r, pt2_r, psl_r = partial_stats_sen_batch(data, cov)
    ps2_o, pv2_o, pt2_o, psl_o = oracle.partial_stats_sen_batch(data, cov)
    assert np.allclose(ps2_r, ps2_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(pv2_r, pv2_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(pt2_r, pt2_o, rtol=1e-13, atol=1e-12)
    assert np.allclose(psl_r, psl_o, rtol=1e-13, atol=1e-12)

    svs_r = mk_score_var_sen_batch(data, modified)
    svs_o = oracle.mk_score_var_sen_batch(data, modified)
    for a, b in zip(svs_r, svs_o):
        assert np.allclose(a, b, rtol=1e-13, atol=1e-12)

    for lag in (-1, 2):
        yw_r = mk_yue_wang_score_var_sen_batch(data, lag)
        yw_o = oracle.mk_yue_wang_score_var_sen_batch(data, lag)
        for a, b in zip(yw_r, yw_o):
            assert np.allclose(a, b, rtol=1e-12, atol=1e-12)

        hr_r = mk_hamed_rao_score_var_sen_batch(data, 0.05, lag)
        hr_o = oracle.mk_hamed_rao_score_var_sen_batch(data, 0.05, lag)
        for a, b in zip(hr_r, hr_o):
            assert np.allclose(a, b, rtol=1e-12, atol=1e-12)


def test_lanczos_weights_oversized_window_raises_value_or_memory_error():
    import skybornbackend._backend_rs as backend_rs

    with pytest.raises((ValueError, MemoryError, OverflowError)):
        compute_lanczos_weights(0.25, (1 << 40) + 1, 1)

    with pytest.raises((ValueError, MemoryError, OverflowError)):
        backend_rs.lanczos.compute_lanczos_weights(0.25, (1 << 40) + 1, 1)


def test_lanczos_empty_weights_raise_value_error():
    empty_w = np.array([], dtype=np.float64)
    valid_w = np.array([1.0], dtype=np.float64)

    # 1D contiguous and non-contiguous
    data_1d = np.zeros(32, dtype=np.float64)
    for arr in (data_1d, data_1d[::2]):
        with pytest.raises(ValueError):
            apply_filter_1d(arr, empty_w)
        with pytest.raises(ValueError):
            apply_filter_1d_periodic(arr, empty_w)

    # 1D batch contiguous and non-contiguous, reflect and periodic
    data_batch = np.zeros((8, 16), dtype=np.float64)
    for arr in (data_batch, data_batch[:, ::2]):
        for periodic in (False, True):
            with pytest.raises(ValueError):
                apply_filter_1d_batch(arr, empty_w, periodic)

    # 2D C-order, F-order, and non-contiguous
    data_2d_c = np.zeros((8, 12), dtype=np.float64, order="C")
    data_2d_f = np.zeros((8, 12), dtype=np.float64, order="F")
    data_2d_nc = data_2d_c[:, ::2]
    for arr in (data_2d_c, data_2d_f, data_2d_nc):
        for wy, wx in ((empty_w, valid_w), (valid_w, empty_w), (empty_w, empty_w)):
            with pytest.raises(ValueError):
                apply_filter_2d(arr, wy, wx)

    # 3D C-order, F-order, and non-contiguous
    data_3d_c = np.zeros((4, 6, 8), dtype=np.float64, order="C")
    data_3d_f = np.zeros((4, 6, 8), dtype=np.float64, order="F")
    data_3d_nc = data_3d_c[:, ::2, ::2]
    for arr in (data_3d_c, data_3d_f, data_3d_nc):
        for wz, wy, wx in (
            (empty_w, valid_w, valid_w),
            (valid_w, empty_w, valid_w),
            (valid_w, valid_w, empty_w),
            (empty_w, empty_w, empty_w),
        ):
            with pytest.raises(ValueError):
                apply_filter_3d(arr, wz, wy, wx)


def test_lanczos_empty_data_with_valid_weights():
    valid_w = np.array([1.0], dtype=np.float64)
    assert apply_filter_1d(np.zeros(0, dtype=np.float64), valid_w).shape == (0,)
    assert apply_filter_1d_periodic(np.zeros(0, dtype=np.float64), valid_w).shape == (0,)
    assert apply_filter_1d_batch(np.zeros((0, 8), dtype=np.float64), valid_w, False).shape == (0, 8)
    assert apply_filter_1d_batch(np.zeros((4, 0), dtype=np.float64), valid_w, True).shape == (4, 0)
    assert apply_filter_2d(np.zeros((0, 6), dtype=np.float64), valid_w, valid_w).shape == (0, 6)
    assert apply_filter_2d(np.zeros((6, 0), dtype=np.float64, order="F"), valid_w, valid_w).shape == (6, 0)
    assert apply_filter_3d(np.zeros((0, 4, 4), dtype=np.float64), valid_w, valid_w, valid_w).shape == (
        0,
        4,
        4,
    )
    assert apply_filter_3d(
        np.zeros((4, 0, 4), dtype=np.float64, order="F"), valid_w, valid_w, valid_w
    ).shape == (4, 0, 4)


def test_lanczos_strided_and_reversed_1d_inputs():
    rng = np.random.default_rng(2027)
    w_base, ierr = compute_lanczos_weights(0.2, 9, 1)
    assert ierr == 0
    # Use asymmetric weights so reversal changes element order and catches stride bugs.
    w_asym = w_base * np.linspace(0.85, 1.15, len(w_base))
    w_rev = w_asym[::-1]
    w_buf = np.empty(2 * len(w_asym), dtype=np.float64)
    w_buf[::2] = w_asym
    w_strided = w_buf[::2]
    assert not w_rev.flags.c_contiguous
    assert not w_strided.flags.c_contiguous

    # 1D, periodic 1D, and batched 1D with reversed/strided data and weights
    s1 = rng.standard_normal(48)
    s1_rev = s1[::-1]
    s1_strided = s1[::2]
    assert not s1_rev.flags.c_contiguous and not s1_strided.flags.c_contiguous
    for d_view in (s1_rev, s1_strided):
        d_c = np.ascontiguousarray(d_view)
        for w_view in (w_rev, w_strided):
            w_c = np.ascontiguousarray(w_view)
            assert np.array_equal(apply_filter_1d(d_view, w_view), apply_filter_1d(d_c, w_c), equal_nan=True)
            assert np.array_equal(
                apply_filter_1d_periodic(d_view, w_view),
                apply_filter_1d_periodic(d_c, w_c),
                equal_nan=True,
            )

    mat = rng.standard_normal((6, 32))
    for w_view in (w_rev, w_strided):
        w_c = np.ascontiguousarray(w_view)
        for periodic in (False, True):
            assert np.array_equal(
                apply_filter_1d_batch(mat, w_view, periodic=periodic),
                apply_filter_1d_batch(mat, w_c, periodic=periodic),
                equal_nan=True,
            )

    # 2D Lanczos with reversed and strided weight views (C-order, F-order, and strided data)
    f2d = rng.standard_normal((16, 20))
    for arr2d in (f2d, np.asfortranarray(f2d), f2d[::2, ::2]):
        for wy, wx in ((w_rev, w_strided), (w_strided, w_rev), (w_rev, w_rev)):
            out = apply_filter_2d(arr2d, wy, wx)
            ref = apply_filter_2d(arr2d, np.ascontiguousarray(wy), np.ascontiguousarray(wx))
            assert np.array_equal(out, ref, equal_nan=True)

    # 3D Lanczos with reversed and strided weight views (C-order, F-order, and strided data)
    w3_base, _ = compute_lanczos_weights(0.25, 5, 1)
    w3_asym = w3_base * np.linspace(0.9, 1.1, len(w3_base))
    w3_rev = w3_asym[::-1]
    w3_buf = np.empty(2 * len(w3_asym), dtype=np.float64)
    w3_buf[::2] = w3_asym
    w3_strided = w3_buf[::2]
    assert not w3_rev.flags.c_contiguous and not w3_strided.flags.c_contiguous

    f3d = rng.standard_normal((8, 12, 14))
    for arr3d in (f3d, np.asfortranarray(f3d), f3d[:, ::2, ::2]):
        for wz, wy, wx in (
            (w3_rev, w3_strided, w3_rev),
            (w3_strided, w3_rev, w3_strided),
        ):
            out = apply_filter_3d(arr3d, wz, wy, wx)
            ref = apply_filter_3d(
                arr3d,
                np.ascontiguousarray(wz),
                np.ascontiguousarray(wy),
                np.ascontiguousarray(wx),
            )
            assert np.array_equal(out, ref, equal_nan=True)


def test_lanczos_apply_filter_1d_batch_skipna():
    w, ierr = compute_lanczos_weights(0.15, 11, 1)
    assert ierr == 0

    rng = np.random.default_rng(123)
    mat = rng.standard_normal((5, 40))

    # Exact parity with non-skipna on finite data
    np.testing.assert_allclose(
        apply_filter_1d_batch_skipna(mat, w, boundary="reflect"),
        apply_filter_1d_batch(mat, w, periodic=False),
        atol=1e-14,
    )
    np.testing.assert_allclose(
        apply_filter_1d_batch_skipna(mat, w, boundary="periodic"),
        apply_filter_1d_batch(mat, w, periodic=True),
        atol=1e-14,
    )

    # Interior NaN renormalization and min_periods
    simple_w = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    row = np.array([[10.0, np.nan, 30.0, 40.0, np.nan, np.nan]], dtype=np.float64)
    out_mp1 = apply_filter_1d_batch_skipna(
        row, simple_w, boundary="constant", fill_value=np.nan, min_periods=1
    )
    np.testing.assert_allclose(out_mp1[0, :5], [10.0, 20.0, 25.0 / 0.75, 27.5 / 0.75, 40.0], atol=1e-14)
    assert np.isnan(out_mp1[0, 5])

    out_mp2 = apply_filter_1d_batch_skipna(
        row, simple_w, boundary="constant", fill_value=np.nan, min_periods=2
    )
    assert np.isnan(out_mp2[0, 0])
    np.testing.assert_allclose(out_mp2[0, 1:4], [20.0, 25.0 / 0.75, 27.5 / 0.75], atol=1e-14)
    assert np.all(np.isnan(out_mp2[0, 4:]))

    # Non-contiguous input parity
    non_contig = mat[:, ::2]
    assert not non_contig.flags.c_contiguous
    np.testing.assert_allclose(
        apply_filter_1d_batch_skipna(non_contig, w, boundary="reflect"),
        apply_filter_1d_batch_skipna(np.ascontiguousarray(non_contig), w, boundary="reflect"),
        atol=1e-14,
    )

    # Empty data with valid weights
    assert apply_filter_1d_batch_skipna(np.zeros((0, 8), dtype=np.float64), simple_w).shape == (0, 8)
    assert apply_filter_1d_batch_skipna(np.zeros((4, 0), dtype=np.float64), simple_w).shape == (4, 0)

    # Validation errors
    with pytest.raises(ValueError, match="weights must be non-empty"):
        apply_filter_1d_batch_skipna(mat, np.array([], dtype=np.float64))
    even_w = np.full(4, 0.25, dtype=np.float64)
    row_5 = np.zeros((1, 5), dtype=np.float64)
    with pytest.raises(ValueError, match="weights must have odd length"):
        apply_filter_1d_batch_skipna(row_5, even_w)
    with pytest.raises(ValueError, match="weights must have odd length"):
        apply_filter_1d(row_5[0], even_w)
    with pytest.raises(ValueError, match="weights must have odd length"):
        apply_filter_1d_periodic(row_5[0], even_w)
    with pytest.raises(ValueError, match="weights must have odd length"):
        apply_filter_1d_batch(row_5, even_w, False)
    with pytest.raises(ValueError, match="min_periods must be >= 1"):
        apply_filter_1d_batch_skipna(mat, simple_w, min_periods=0)
    with pytest.raises(ValueError, match="Unknown boundary mode"):
        apply_filter_1d_batch_skipna(mat, simple_w, boundary="invalid")
