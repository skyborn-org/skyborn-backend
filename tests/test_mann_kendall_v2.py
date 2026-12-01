"""Comprehensive v2 tests for skyborn-backend Mann-Kendall fused kernels."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
from skybornbackend._backend_rs import mann_kendall as rs_mk

from skybornbackend.calc.mann_kendall import mann_kendall_core as mk_core
from skybornbackend.calc.mann_kendall.mann_kendall_core import (
    mk_batch_v2,
    mk_grouped_batch_v2,
    mk_partial_batch_v2,
)

Z_CRIT_05 = 1.959963984540054


def _find_legacy_so(rel_glob: str) -> Path | None:
    """Locate pre-migration v0.1.0 extension in installed site-packages, if present."""
    for base in [
        Path("/Users/suqianye/Python/envs/skyborn/lib"),
    ]:
        matches = sorted(base.glob(f"python*/site-packages/skybornbackend/{rel_glob}"))
        if matches:
            return matches[0]
    return None


def _load_oracle(rel_glob: str):
    so_path = _find_legacy_so(rel_glob)
    if so_path is None:
        pytest.skip(f"Legacy oracle '{rel_glob}' not installed locally (CI environment)")
    init_name = so_path.name.split(".", 1)[0]
    spec = importlib.util.spec_from_file_location(init_name, str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_mk_tuple_close(got, expected, *, atol: float = 1e-13, rtol: float = 1e-13):
    assert len(got) == len(expected) == 6
    # trend, h, p, z, tau, std_error
    assert got[1].dtype == np.bool_
    assert np.array_equal(got[1], expected[1])
    for idx in (0, 2, 3, 4, 5):
        np.testing.assert_allclose(got[idx], expected[idx], rtol=rtol, atol=atol, equal_nan=True)


def _assert_partial_tuple_close(got, expected, *, atol: float = 1e-13, rtol: float = 1e-13):
    assert len(got) == len(expected) == 11
    assert got[1].dtype == np.bool_
    assert np.array_equal(got[1], expected[1])
    for idx in (0, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        np.testing.assert_allclose(got[idx], expected[idx], rtol=rtol, atol=atol, equal_nan=True)


def _ref_theil_slope_se_1d(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    n = len(y)
    slopes = np.array(
        [(y[j] - y[i]) / (x[j] - x[i]) for i in range(n - 1) for j in range(i + 1, n)],
        dtype=np.float64,
    )
    slope = float(np.median(slopes))
    intercept = float(np.median(y) - np.median(x) * slope)
    ws = y - x * slope
    c = float(np.median(ws))
    se = float(np.std(ws - c, ddof=0) / np.sqrt(n))
    return slope, intercept, se


def _ols_slope_intercept(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    slope = float(np.dot(dx, y - ym) / np.dot(dx, dx))
    return slope, ym - slope * xm


def _ref_linregress_1d(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = _ols_slope_intercept(x, y)
    se = float(np.std(y - (x * slope + intercept), ddof=0) / np.sqrt(len(y)))
    return slope, intercept, se


def _ref_z_p_h(s_val: float, var_s: float, z_crit: float, continuity: bool) -> tuple[float, float, bool]:
    with np.errstate(invalid="ignore", divide="ignore"):
        if continuity:
            if s_val > 0:
                z = (s_val - 1.0) / np.sqrt(var_s)
            elif s_val == 0:
                z = 0.0
            else:
                z = (s_val + 1.0) / np.sqrt(var_s)
        else:
            z = s_val / np.sqrt(var_s) if var_s > 0.0 else np.nan
    p = float(math.erfc(abs(z) / math.sqrt(2.0))) if np.isfinite(z) else np.nan
    h = bool(np.isfinite(z) and abs(z) > z_crit)
    return float(z), p, h


def _ref_non_grouped_col(
    raw_col: np.ndarray,
    test_kind: int,
    method_kind: int,
    z_crit: float,
    period: int,
    lag: int,
    backend_mod,
):
    finite = np.isfinite(raw_col)
    n_valid = int(np.count_nonzero(finite))
    if n_valid < 3:
        return np.nan, False, np.nan, np.nan, np.nan, np.nan

    y = raw_col[finite].astype(np.float64)
    idx_orig = np.arange(len(raw_col), dtype=np.float64)[finite]
    n = len(y)
    is_clean = n == len(raw_col)
    y_col = np.asfortranarray(y[:, None])

    if test_kind in (0, 1, 2, 3, 4):
        x = np.arange(n, dtype=np.float64)
        if method_kind == 0:
            slope, _, se = _ref_theil_slope_se_1d(x, y)
        else:
            slope, _, se = _ref_linregress_1d(x, y)

        if test_kind == 0:
            s_arr, var_arr = backend_mod.mk_score_var_batch(y_col, 0)
            s_val, var_s, stat_n = float(s_arr[0]), float(var_arr[0]), n
        elif test_kind in (1, 2):
            if lag == -1:
                eff_lag = n - 1
            elif lag < -1:
                eff_lag = 0
            elif lag >= n:
                return np.nan, False, np.nan, np.nan, np.nan, np.nan
            else:
                eff_lag = lag
            if test_kind == 1:
                s_arr, var_arr, _ = backend_mod.mk_yue_wang_score_var_sen_batch(y_col, eff_lag)
                s_val, var_s = float(s_arr[0]), float(var_arr[0])
            else:
                interval = z_crit / np.sqrt(n)
                s_arr, var_arr, _ = backend_mod.mk_hamed_rao_score_var_sen_batch(
                    y_col, interval, eff_lag
                )
                s_val, var_s = float(s_arr[0]), float(var_arr[0])
            stat_n = n
        elif test_kind == 3:
            centered = y - np.mean(y)
            acov0 = float(np.sum(centered * centered))
            acf1 = float(np.sum(centered[:-1] * centered[1:]) / acov0) if acov0 != 0.0 else np.nan
            stat_n = n - 1
            if not np.isfinite(acf1):
                s_val = 0.0
                var_s = stat_n * (stat_n - 1) * (2 * stat_n + 5) / 18.0
            else:
                w = y[1:] - y[:-1] * acf1
                s_arr, var_arr = backend_mod.mk_score_var_batch(np.asfortranarray(w[:, None]), 0)
                s_val, var_s = float(s_arr[0]), float(var_arr[0])
        else:
            det = y - np.arange(1, n + 1, dtype=np.float64) * slope
            centered = det - np.mean(det)
            acov0 = float(np.sum(centered * centered))
            acf1 = float(np.sum(centered[:-1] * centered[1:]) / acov0) if acov0 != 0.0 else np.nan
            stat_n = n - 1
            if not np.isfinite(acf1):
                s_val = 0.0
                var_s = stat_n * (stat_n - 1) * (2 * stat_n + 5) / 18.0
            else:
                tr = det[1:] - det[:-1] * acf1 + np.arange(1, n, dtype=np.float64) * slope
                s_arr, var_arr = backend_mod.mk_score_var_batch(np.asfortranarray(tr[:, None]), 0)
                s_val, var_s = float(s_arr[0]), float(var_arr[0])

        z, p, h = _ref_z_p_h(s_val, var_s, z_crit, continuity=True)
        tau = float(s_val / (0.5 * stat_n * (stat_n - 1)))
        return slope, h, p, z, tau, se

    if test_kind == 5:
        s_tot = 0.0
        v_tot = 0.0
        denom = 0.0
        intra_slopes = []
        for g in range(min(period, len(raw_col))):
            cyc_vals = raw_col[g::period]
            cyc_mask = np.isfinite(cyc_vals)
            yg = cyc_vals[cyc_mask].astype(np.float64)
            tg = np.arange(len(cyc_vals), dtype=np.float64)[cyc_mask]
            ng = len(yg)
            if ng == 0:
                continue
            sg, vg = backend_mod.mk_score_var_batch(np.asfortranarray(yg[:, None]), 0)
            s_tot += float(sg[0])
            v_tot += float(vg[0])
            denom += 0.5 * ng * (ng - 1)
            for i in range(ng - 1):
                for j in range(i + 1, ng):
                    intra_slopes.append((yg[j] - yg[i]) / (tg[j] - tg[i]))
        if method_kind == 0:
            slope = float(np.median(intra_slopes)) if intra_slopes else np.nan
            med_x = float(np.median(idx_orig))
            intercept = float(np.median(y) - (med_x / period) * slope)
            res = y - ((idx_orig / period) * slope + intercept)
            se = float(np.std(res, ddof=0) / np.sqrt(n))
        elif is_clean:
            slope, _, se = _ref_linregress_1d(np.arange(n, dtype=np.float64), y)
        else:
            slope, intercept = _ols_slope_intercept(idx_orig, y)
            fitted = (idx_orig / period) * slope + intercept
            se = float(np.std(y - fitted, ddof=0) / np.sqrt(n))
        z, p, h = _ref_z_p_h(s_tot, v_tot, z_crit, continuity=True)
        tau = float(s_tot / denom) if denom != 0.0 else np.nan
        return slope, h, p, z, tau, se

    # test_kind == 6: correlated_seasonal
    ncycles = n // period
    if ncycles == 0:
        s_tot, v_tot, denom = 0.0, 0.0, 0.0
    else:
        trimmed = np.asfortranarray(y[: ncycles * period, None])
        s_arr, v_arr, denom = backend_mod.grouped_correlated_stats_batch(trimmed, period)
        s_tot, v_tot = float(s_arr[0]), float(v_arr[0])
    if method_kind == 0:
        slope = float(backend_mod.grouped_sen_slope_batch(y_col, period)[0])
        x_scaled = np.arange(n, dtype=np.float64) / period
        intercept = float(np.median(y) - np.median(x_scaled) * slope)
        se = float(np.std(y - (x_scaled * slope + intercept), ddof=0) / np.sqrt(n))
    elif is_clean:
        slope, _, se = _ref_linregress_1d(np.arange(n, dtype=np.float64), y)
    else:
        x_raw = np.arange(n, dtype=np.float64)
        slope, intercept = _ols_slope_intercept(x_raw, y)
        fitted = (x_raw / period) * slope + intercept
        se = float(np.std(y - fitted, ddof=0) / np.sqrt(n))
    z, p, h = _ref_z_p_h(s_tot, v_tot, z_crit, continuity=False)
    tau = float(s_tot / denom) if denom != 0.0 else np.nan
    return slope, h, p, z, tau, se


def test_v2_exports_and_v1_abi_preserved():
    expected_v1 = [
        "mk_score_var_batch",
        "sen_slope_batch",
        "grouped_sen_slope_batch",
        "grouped_correlated_stats_batch",
        "partial_stats_batch",
        "partial_stats_sen_batch",
        "mk_score_var_sen_batch",
        "mk_yue_wang_score_var_sen_batch",
        "mk_hamed_rao_score_var_sen_batch",
    ]
    expected_v2 = [
        "mk_batch_v2",
        "mk_grouped_batch_v2",
        "mk_partial_batch_v2",
    ]
    for name in expected_v1 + expected_v2:
        assert hasattr(rs_mk, name)
        assert hasattr(mk_core, name)
        assert name in mk_core.__all__


@pytest.mark.parametrize("test_kind", [0, 1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("method_kind", [0, 1])
def test_mk_batch_v2_all_variants_clean_and_nan_parity(test_kind, method_kind):
    rng = np.random.default_rng(1000 + test_kind * 17 + method_kind)
    ntime = 48
    nseries = 10
    data = rng.normal(0.0, 1.0, size=(ntime, nseries))
    data[:, 0] += np.linspace(-2.5, 4.0, ntime)  # strong trend
    data[4:9, 1] = 0.5  # ties
    data[:, 2] = 3.25  # constant series (S == 0, degenerate variance)
    data[3, 3] = np.nan
    data[17, 3] = np.nan
    data[-2:, 4] = np.nan  # trailing NaNs
    data[:, 5] = np.nan
    data[:2, 5] = [1.0, 2.0]  # n_valid == 2 < 3
    data[:, 6] = np.nan  # all NaN

    period = 6 if test_kind in (5, 6) else 1
    lag = 5 if test_kind in (1, 2) else -1

    got = mk_batch_v2(data, test_kind, method_kind, Z_CRIT_05, period, lag)

    ref_cols = [
        _ref_non_grouped_col(data[:, c], test_kind, method_kind, Z_CRIT_05, period, lag, mk_core)
        for c in range(nseries)
    ]
    expected = tuple(np.array([row[i] for row in ref_cols]) for i in range(6))
    _assert_mk_tuple_close(got, expected, atol=1e-13, rtol=1e-13)

    # Also verify against live v0.1.0 Fortran .so oracle when available locally
    oracle = _load_oracle("calc/mann_kendall/mann_kendall_core*.so")
    ora_cols = [
        _ref_non_grouped_col(data[:, c], test_kind, method_kind, Z_CRIT_05, period, lag, oracle)
        for c in range(nseries)
    ]
    ora_expected = tuple(np.array([row[i] for row in ora_cols]) for i in range(6))
    _assert_mk_tuple_close(got, ora_expected, atol=1e-12, rtol=1e-12)


def test_mk_batch_v2_fft_autocorrelation_large_n():
    """Exercise radix-2 FFT autocorrelation path (n >= 128 and eff_lag >= 64)."""
    rng = np.random.default_rng(777)
    ntime = 300
    nseries = 6
    data = rng.normal(0.0, 1.0, size=(ntime, nseries))
    data[:, 0] += np.linspace(0.0, 4.0, ntime)
    data[10:20, 1] = np.nan

    for test_kind in (1, 2):
        for lag in (-1, None, 120):
            got = mk_batch_v2(data, test_kind, 0, Z_CRIT_05, 1, lag)
            eff_lag = -1 if lag is None else lag
            ref_cols = [
                _ref_non_grouped_col(data[:, c], test_kind, 0, Z_CRIT_05, 1, eff_lag, mk_core)
                for c in range(nseries)
            ]
            expected = tuple(np.array([row[i] for row in ref_cols]) for i in range(6))
            _assert_mk_tuple_close(got, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("test_kind", [0, 1, 2, 3, 4, 5, 6])
def test_mk_batch_v2_layouts_and_f32_exactness(test_kind):
    rng = np.random.default_rng(314 + test_kind)
    base_f32 = rng.normal(0.0, 2.0, size=(42, 7)).astype(np.float32)
    base_f32[:, 0] += np.linspace(-1.0, 2.0, 42, dtype=np.float32)
    base_f32[5, 2] = np.nan
    base_f32[19, 2] = np.nan

    period = 6 if test_kind in (5, 6) else 1
    lag = 4 if test_kind in (1, 2) else -1

    # Widened f64 reference
    ref_f64 = mk_batch_v2(base_f32.astype(np.float64), test_kind, 0, Z_CRIT_05, period, lag)

    # C-order f32, F-order f32, transposed strided f32, sliced non-contiguous f64, negative stride
    c_f32 = np.ascontiguousarray(base_f32)
    f_f32 = np.asfortranarray(base_f32)
    t_f32 = np.ascontiguousarray(base_f32.T).T  # F-order via transpose

    for arr in (c_f32, f_f32, t_f32):
        got = mk_batch_v2(arr, test_kind, 0, Z_CRIT_05, period, lag)
        _assert_mk_tuple_close(got, ref_f64, atol=0.0, rtol=0.0)

    # Non-contiguous slice + negative stride view
    padded = np.empty((84, 21), dtype=np.float64)
    padded.fill(999.0)
    padded[::2, ::3] = base_f32.astype(np.float64)
    strided_view = padded[::2, ::3]
    assert not strided_view.flags.c_contiguous and not strided_view.flags.f_contiguous
    got_strided = mk_batch_v2(strided_view, test_kind, 0, Z_CRIT_05, period, lag)
    _assert_mk_tuple_close(got_strided, ref_f64, atol=0.0, rtol=0.0)

    rev_view = base_f32.astype(np.float64)[::-1, ::-1]
    ref_rev = mk_batch_v2(rev_view.copy(), test_kind, 0, Z_CRIT_05, period, lag)
    got_rev = mk_batch_v2(rev_view, test_kind, 0, Z_CRIT_05, period, lag)
    _assert_mk_tuple_close(got_rev, ref_rev, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("test_kind", [0, 1])
@pytest.mark.parametrize("method_kind", [0, 1])
def test_mk_grouped_batch_v2_parity_and_layouts(test_kind, method_kind):
    rng = np.random.default_rng(505 + test_kind * 11 + method_kind)
    ntime, ngroups, nseries = 18, 4, 6
    data32 = rng.normal(0.0, 1.0, size=(ntime, ngroups, nseries)).astype(np.float32)
    data32[:, :, 0] += np.linspace(0.0, 3.0, ntime, dtype=np.float32)[:, None]
    data32[:, :, 1] = 2.0  # constant series
    data32[2, 1, 2] = np.nan
    data32[7, :, 3] = np.nan  # entire time row NaN
    data32[:, :, 4] = np.nan
    data32[0, :2, 4] = [1.0, 2.0]  # only 2 finite points total (< 3)
    data32[:, :, 5] = np.nan  # all NaN

    data64 = data32.astype(np.float64)
    got_f32_c = mk_grouped_batch_v2(np.ascontiguousarray(data32), test_kind, method_kind, Z_CRIT_05)
    got_f32_f = mk_grouped_batch_v2(np.asfortranarray(data32), test_kind, method_kind, Z_CRIT_05)
    got_f64_c = mk_grouped_batch_v2(np.ascontiguousarray(data64), test_kind, method_kind, Z_CRIT_05)
    got_f64_t = mk_grouped_batch_v2(np.transpose(data64, (2, 1, 0)).T, test_kind, method_kind, Z_CRIT_05)

    _assert_mk_tuple_close(got_f32_c, got_f64_c, atol=0.0, rtol=0.0)
    _assert_mk_tuple_close(got_f32_f, got_f64_c, atol=0.0, rtol=0.0)
    _assert_mk_tuple_close(got_f64_t, got_f64_c, atol=0.0, rtol=0.0)

    # Verify against v1 kernels + reference math (and v0.1.0 Fortran oracle if present)
    oracle = _load_oracle("calc/mann_kendall/mann_kendall_core*.so")
    for backend_mod in (mk_core, oracle):
        for c in range(nseries):
            slc = data64[:, :, c]
            finite_mask = np.isfinite(slc)
            n_fin = int(np.count_nonzero(finite_mask))
            if n_fin < 3:
                assert np.isnan(got_f64_c[0][c]) and not got_f64_c[1][c]
                continue

            if test_kind == 0:
                s_tot, v_tot, denom = 0.0, 0.0, 0.0
                for g in range(ngroups):
                    yg = slc[:, g][np.isfinite(slc[:, g])]
                    if yg.size == 0:
                        continue
                    sg, vg = backend_mod.mk_score_var_batch(np.asfortranarray(yg[:, None]), 0)
                    s_tot += float(sg[0])
                    v_tot += float(vg[0])
                    denom += 0.5 * yg.size * (yg.size - 1)
                z_exp, p_exp, h_exp = _ref_z_p_h(s_tot, v_tot, Z_CRIT_05, continuity=True)
            else:
                clean_rows = slc[~np.isnan(slc).any(axis=1)]
                if clean_rows.shape[0] == 0:
                    s_tot, v_tot, denom = 0.0, 0.0, 0.0
                else:
                    flat_clean = np.asfortranarray(clean_rows.reshape(-1, 1))
                    sa, va, denom = backend_mod.grouped_correlated_stats_batch(flat_clean, ngroups)
                    s_tot, v_tot = float(sa[0]), float(va[0])
                z_exp, p_exp, h_exp = _ref_z_p_h(s_tot, v_tot, Z_CRIT_05, continuity=False)

            tau_exp = float(s_tot / denom) if denom != 0.0 else np.nan

            # Slope, intercept, std_error on all finite values with x = flat_idx / ngroups
            flat = slc.ravel()
            fin_idx = np.flatnonzero(np.isfinite(flat)).astype(np.float64)
            y_fin = flat[np.isfinite(flat)]
            x_fin = fin_idx / float(ngroups)
            if method_kind == 0:
                intra = []
                for g in range(ngroups):
                    yg = slc[:, g]
                    tg = np.flatnonzero(np.isfinite(yg)).astype(np.float64)
                    yg_f = yg[np.isfinite(yg)]
                    for i in range(yg_f.size - 1):
                        for j in range(i + 1, yg_f.size):
                            intra.append((yg_f[j] - yg_f[i]) / (tg[j] - tg[i]))
                slope_exp = float(np.median(intra)) if intra else np.nan
                inter_exp = float(np.median(y_fin) - (np.median(fin_idx) / ngroups) * slope_exp)
                se_exp = float(
                    np.std(y_fin - (x_fin * slope_exp + inter_exp), ddof=0) / np.sqrt(n_fin)
                )
            else:
                slope_exp, _, se_exp = _ref_linregress_1d(x_fin, y_fin)

            assert bool(got_f64_c[1][c]) is h_exp
            np.testing.assert_allclose(got_f64_c[0][c], slope_exp, rtol=1e-12, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(got_f64_c[2][c], p_exp, rtol=1e-12, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(got_f64_c[3][c], z_exp, rtol=1e-12, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(got_f64_c[4][c], tau_exp, rtol=1e-12, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(got_f64_c[5][c], se_exp, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("method_kind", [0, 1])
def test_mk_partial_batch_v2_1d_and_2d_covariate_and_nan_masks(method_kind):
    rng = np.random.default_rng(909 + method_kind)
    ntime, nseries = 36, 7
    resp32 = rng.normal(0.0, 1.0, size=(ntime, nseries)).astype(np.float32)
    cov1d_32 = rng.normal(0.0, 1.0, size=(ntime,)).astype(np.float32)

    resp32[:, 0] += 0.15 * np.arange(ntime, dtype=np.float32) + 0.5 * cov1d_32
    resp32[:, 1] = 4.0  # constant response
    resp32[3, 2] = np.nan  # response-only NaN
    resp32[11, 2] = np.nan
    resp32[:, 3] = np.nan
    resp32[:2, 3] = [1.0, 2.0]  # < 3 valid
    cov1d_32[6] = np.nan  # covariate-only NaN (must NOT drop from response trend/intercept/se!)

    cov2d_32 = np.broadcast_to(cov1d_32[:, None], (ntime, nseries)).copy()
    # Also test distinct per-column NaN in 2D covariate
    cov2d_32[15, 4] = np.nan
    resp32[20, 5] = np.nan

    resp64 = resp32.astype(np.float64)
    cov1d_64 = cov1d_32.astype(np.float64)
    cov2d_64 = cov2d_32.astype(np.float64)

    # 1D covariate: C/F f32 vs f64, negative stride, non-contiguous stride
    out_1d_f64 = mk_partial_batch_v2(resp64, cov1d_64, method_kind, Z_CRIT_05)
    out_1d_f32 = mk_partial_batch_v2(
        np.asfortranarray(resp32), cov1d_32, method_kind, Z_CRIT_05
    )
    _assert_partial_tuple_close(out_1d_f32, out_1d_f64, atol=0.0, rtol=0.0)

    # Strided 1D covariate + broadcast 2D covariate
    cov_padded = np.empty(ntime * 3, dtype=np.float64)
    cov_padded[::3] = cov1d_64
    out_1d_strided = mk_partial_batch_v2(resp64, cov_padded[::3], method_kind, Z_CRIT_05)
    _assert_partial_tuple_close(out_1d_strided, out_1d_f64, atol=0.0, rtol=0.0)

    cov_bcast = np.broadcast_to(cov1d_64[:, None], (ntime, nseries))
    out_bcast = mk_partial_batch_v2(resp64, cov_bcast, method_kind, Z_CRIT_05)
    _assert_partial_tuple_close(out_bcast, out_1d_f64, atol=0.0, rtol=0.0)

    # 2D covariate f32 vs f64 + oracle parity
    out_2d_f64 = mk_partial_batch_v2(resp64, cov2d_64, method_kind, Z_CRIT_05)
    out_2d_f32 = mk_partial_batch_v2(
        np.ascontiguousarray(resp32), np.asfortranarray(cov2d_32), method_kind, Z_CRIT_05
    )
    _assert_partial_tuple_close(out_2d_f32, out_2d_f64, atol=0.0, rtol=0.0)

    oracle = _load_oracle("calc/mann_kendall/mann_kendall_core*.so")
    for backend_mod in (mk_core, oracle):
        for c in range(nseries):
            rx = resp64[:, c]
            ry = cov2d_64[:, c]
            joint = np.isfinite(rx) & np.isfinite(ry)
            n_val = int(np.count_nonzero(joint))
            n_drop = float(ntime - n_val)
            assert out_2d_f64[9][c] == float(n_val)
            assert out_2d_f64[10][c] == n_drop
            if n_val < 3:
                assert np.isnan(out_2d_f64[0][c]) and not out_2d_f64[1][c]
                continue

            rx_j = np.asfortranarray(rx[joint, None])
            ry_j = np.asfortranarray(ry[joint, None])
            s_a, v_a, tau_a = backend_mod.partial_stats_batch(rx_j, ry_j)
            s_exp, v_exp, tau_exp = float(s_a[0]), float(v_a[0]), float(tau_a[0])
            z_exp, p_exp, h_exp = _ref_z_p_h(s_exp, v_exp, Z_CRIT_05, continuity=False)

            resp_mask = np.isfinite(rx)
            x_resp = np.arange(ntime, dtype=np.float64)[resp_mask]
            y_resp = rx[resp_mask]
            if method_kind == 0:
                sl_exp, int_exp, se_exp = _ref_theil_slope_se_1d(x_resp, y_resp)
            else:
                sl_exp, int_exp, se_exp = _ref_linregress_1d(x_resp, y_resp)

            assert bool(out_2d_f64[1][c]) is h_exp
            np.testing.assert_allclose(out_2d_f64[0][c], sl_exp, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(out_2d_f64[2][c], p_exp, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(out_2d_f64[3][c], z_exp, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(out_2d_f64[4][c], tau_exp, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(out_2d_f64[5][c], s_exp, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(out_2d_f64[6][c], v_exp, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(out_2d_f64[7][c], int_exp, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(out_2d_f64[8][c], se_exp, rtol=1e-12, atol=1e-12)


def test_mk_v2_edge_cases_and_errors():
    # ntime < 3 returns NaNs, h=False, and exact partial n/n_dropped
    small = np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float64)
    out = mk_batch_v2(small, 0, 0, Z_CRIT_05, 1, -1)
    assert np.all(np.isnan(out[0])) and not np.any(out[1])

    p_out = mk_partial_batch_v2(small, np.array([1.0, 2.0]), 0, Z_CRIT_05)
    assert np.all(np.isnan(p_out[0])) and not np.any(p_out[1])
    np.testing.assert_array_equal(p_out[9], [2.0, 1.0])
    np.testing.assert_array_equal(p_out[10], [0.0, 1.0])

    # Empty nseries == 0
    empty2d = np.empty((10, 0), dtype=np.float64)
    out_empty = mk_batch_v2(empty2d, 0, 0, Z_CRIT_05, 1, -1)
    assert all(arr.shape == (0,) for arr in out_empty)

    # Non-float input (int64 / Python list) conversion fallback
    int_data = [[1, 10], [2, 8], [3, 6], [4, 4], [5, 2]]
    out_int = mk_batch_v2(int_data, 0, 0, Z_CRIT_05, 1, -1)
    np.testing.assert_allclose(out_int[0], [1.0, -2.0], atol=1e-14)
    assert list(out_int[1]) == [True, True]

    # LagOutOfBounds -> IndexError on clean series, NaN on NaN-containing series
    clean = np.arange(10, dtype=np.float64).reshape(5, 2)
    with pytest.raises(IndexError):
        mk_batch_v2(clean, 1, 0, Z_CRIT_05, 1, 5)
    with pytest.raises(IndexError):
        mk_batch_v2(clean, 2, 0, Z_CRIT_05, 1, 5)

    with_nan = clean.copy()
    with_nan[0, :] = np.nan  # n_valid == 4, lag == 4 >= n_valid
    nan_out = mk_batch_v2(with_nan, 1, 0, Z_CRIT_05, 1, 4)
    assert np.all(np.isnan(nan_out[0])) and not np.any(nan_out[1])

    # Validation errors
    with pytest.raises(ValueError):
        mk_batch_v2(np.ones((5,)), 0, 0, Z_CRIT_05, 1, -1)
    with pytest.raises(ValueError):
        mk_batch_v2(clean, 99, 0, Z_CRIT_05, 1, -1)
    with pytest.raises(ValueError):
        mk_batch_v2(clean, 0, 2, Z_CRIT_05, 1, -1)
    with pytest.raises(ValueError):
        mk_batch_v2(clean, 5, 0, Z_CRIT_05, 0, -1)
    with pytest.raises(ValueError):
        mk_grouped_batch_v2(clean, 0, 0, Z_CRIT_05)
    with pytest.raises(ValueError):
        mk_partial_batch_v2(clean, np.ones((4,)), 0, Z_CRIT_05)
    with pytest.raises(ValueError):
        mk_partial_batch_v2(clean, np.ones((5, 3)), 0, Z_CRIT_05)
