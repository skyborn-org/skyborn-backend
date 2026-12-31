"""Pure-Rust thermo (cape, dcape, srh, gpi) tests and differential parity checks."""

from __future__ import annotations

import warnings

import numpy as np
from _oracle_helpers import (
    load_oracle,
    sample_gpi_inputs,
    sample_sounding_1d,
    sample_sounding_3d,
)
from skybornbackend.calc.GPI.tropical_cyclone_potential_intensity import (
    calculate_pi_4d_data,
    calculate_pi_4d_diagnostics,
    calculate_pi_4d_diagnostics_with_missing,
    calculate_pi_4d_with_missing,
    calculate_pi_gridded_data,
    calculate_pi_gridded_diagnostics,
    calculate_pi_gridded_diagnostics_with_missing,
    calculate_pi_gridded_with_missing,
    calculate_pi_profile_diagnostics,
    calculate_pi_single_profile,
    cape as gpi_cape,
)
from skybornbackend.calc.cape.cape_core import (
    cape_grid,
    cape_profile,
    most_unstable_parcel,
    most_unstable_parcel_grid,
    mucape_grid,
    mucape_profile,
    parcel_profile,
    parcel_profile_grid,
)
from skybornbackend.calc.dcape.dcape_core import dcape_grid, dcape_profile
from skybornbackend.calc.GPI.tropical_cyclone_potential_intensity import (
    calculate_pi_4d_diagnostics_with_missing,
    calculate_pi_gridded_data,
    calculate_pi_profile_diagnostics,
    calculate_pi_single_profile,
)
from skybornbackend.calc.GPI.tropical_cyclone_potential_intensity import (
    cape as gpi_cape,
)
from skybornbackend.calc.srh.srh_core import srh_grid, srh_profile


def test_thermo_ci_and_layouts():
    p1, t1, td1 = sample_sounding_1d()
    cape, cin, lfc_p, el_p = cape_profile(p1, t1, td1)
    assert cape > 1000.0 and cin <= 0.0 and lfc_p > el_p > 0.0
    t_par = parcel_profile(p1, t1, td1)
    assert t_par.shape == p1.shape

    mup_p, mup_t, mup_td, mup_idx = most_unstable_parcel(p1, t1, td1, depth=300.0)
    assert 700.0 <= mup_p <= 1010.0 and 0 <= mup_idx < len(p1)
    muc, mucin, mulfc, muel = mucape_profile(p1, t1, td1, depth=300.0)
    assert muc >= cape - 1e-9

    dc = dcape_profile(p1, t1, td1)
    assert dc > 0.0

    p3_f, t3_f, td3_f = sample_sounding_3d(order="F")
    p3_c, t3_c, td3_c = np.ascontiguousarray(p3_f), np.ascontiguousarray(t3_f), np.ascontiguousarray(td3_f)
    res_f = cape_grid(p3_f, t3_f, td3_f)
    res_c = cape_grid(p3_c, t3_c, td3_c)
    for a, b in zip(res_f, res_c):
        assert np.allclose(a, b, rtol=1e-13, atol=1e-13)

    dc_f = dcape_grid(p3_f, t3_f, td3_f)
    dc_c = dcape_grid(p3_c, t3_c, td3_c)
    assert np.allclose(dc_f, dc_c, rtol=1e-13, atol=1e-13)

    h = np.array([250.0, 700.0, 1500.0, 3100.0, 5720.0, 7120.0])
    u = np.array([-1.0, 0.0, 2.0, 8.0, 16.0, 22.0])
    v = np.array([2.0, 7.0, 10.0, 13.0, 19.0, 10.0])
    sp, sn, st = srh_profile(h, u, v, 1000.0, bottom=0.0, storm_u=7.0, storm_v=7.0)
    assert sp > 0.0 and np.isclose(st, sp + sn)

    plevs, sst3, psl3, t3, r3, sst4, psl4, t4, r4 = sample_gpi_inputs()
    mp, mw, err = calculate_pi_gridded_data(sst3, psl3, plevs, t3, r3)
    assert err in (0, 1) and mp.shape == sst3.shape and mw.shape == sst3.shape

    # Zero-copy C-order vs F-order parity across 3D and 4D (clean + with missing + diagnostics)
    mp_c, mw_c, err_c = calculate_pi_gridded_data(
        np.ascontiguousarray(sst3),
        np.ascontiguousarray(psl3),
        plevs,
        np.ascontiguousarray(t3),
        np.ascontiguousarray(r3),
    )
    assert err_c == err and mp_c.flags.c_contiguous
    assert np.allclose(mp, mp_c, rtol=1e-6, atol=1e-5, equal_nan=True)
    assert np.allclose(mw, mw_c, rtol=1e-6, atol=1e-5, equal_nan=True)

    d4_f = calculate_pi_4d_diagnostics_with_missing(sst4, psl4, plevs, t4, r4)
    d4_c = calculate_pi_4d_diagnostics_with_missing(
        np.ascontiguousarray(sst4),
        np.ascontiguousarray(psl4),
        plevs,
        np.ascontiguousarray(t4),
        np.ascontiguousarray(r4),
    )
    assert d4_f[2] == d4_c[2] and d4_c[0].flags.c_contiguous
    for a, b in zip((d4_f[0], d4_f[1], d4_f[3], d4_f[4]), (d4_c[0], d4_c[1], d4_c[3], d4_c[4])):
        assert np.allclose(a, b, rtol=1e-6, atol=1e-5, equal_nan=True)

    # Emanuel (2017) / tcpyPI 1.5 JMIN invariance: levels below PP must not enter CAPE
    p_jmin = np.array([1000.0, 950.0, 925.0, 850.0, 700.0, 500.0, 300.0, 150.0], dtype=np.float32)
    t_jmin = np.array([298.0, 294.0, 291.5, 286.0, 275.0, 256.0, 230.0, 204.0], dtype=np.float32)
    q_jmin = np.array([0.016, 0.014, 0.013, 0.010, 0.006, 0.002, 0.0003, 0.00002], dtype=np.float32)
    t_jmin_pert = t_jmin.copy()
    q_jmin_pert = q_jmin.copy()
    t_jmin_pert[:2] += np.array([8.0, -6.0], dtype=np.float32)
    q_jmin_pert[:2] = np.array([0.025, 0.002], dtype=np.float32)
    c1 = gpi_cape(301.0, 0.020, 940.0, t_jmin, q_jmin, p_jmin, len(p_jmin), 0.0)
    c2 = gpi_cape(301.0, 0.020, 940.0, t_jmin_pert, q_jmin_pert, p_jmin, len(p_jmin), 0.0)
    assert c1[3] == 1 and c1[0] > 0.0
    assert c1[:3] == c2[:3]


def test_differential_oracle_gpi_all_11():
    oracle = load_oracle("calc/GPI/tropical_cyclone_potential_intensity*.so")
    plevs, sst3, psl3, t3, r3, sst4, psl4, t4, r4 = sample_gpi_inputs()

    # 1. single profile
    r1 = calculate_pi_single_profile(
        float(sst3[0, 0]), float(psl3[0, 0]), plevs, t3[:, 0, 0], r3[:, 0, 0], len(plevs)
    )
    o1 = oracle.calculate_pi_single_profile(
        float(sst3[0, 0]), float(psl3[0, 0]), plevs, t3[:, 0, 0], r3[:, 0, 0], len(plevs)
    )
    assert r1[2] == o1[2]
    assert np.allclose(r1[:2], o1[:2], rtol=1e-5, atol=1e-4)

    # 2. profile diagnostics
    for src_flag in (0, 1):
        rd = calculate_pi_profile_diagnostics(
            float(sst3[0, 0]),
            float(psl3[0, 0]),
            plevs,
            t3[:, 0, 0],
            r3[:, 0, 0],
            len(plevs),
            outflow_source_flag=src_flag,
            ckcd_in=0.9,
        )
        od = oracle.calculate_pi_profile_diagnostics(
            float(sst3[0, 0]),
            float(psl3[0, 0]),
            plevs,
            t3[:, 0, 0],
            r3[:, 0, 0],
            len(plevs),
            outflow_source_flag=src_flag,
            ckcd_in=0.9,
        )
        assert rd[2] == od[2]
        assert np.allclose(rd[:2] + rd[3:], od[:2] + od[3:], rtol=1e-5, atol=1e-4, equal_nan=True)

    # 3-6. 3D gridded (clean + with missing + diagnostics)
    undef = np.float32(-9.99e33)
    sst3_m = sst3.copy(order="F")
    sst3_m[0, 1] = undef
    r3_m = r3.copy(order="F")
    r3_m[2, 1, 2] = undef

    for fn_name, args in [
        ("calculate_pi_gridded_data", (sst3, psl3, plevs, t3, r3)),
        ("calculate_pi_gridded_with_missing", (sst3_m, psl3, plevs, t3, r3_m)),
    ]:
        r_res = globals()[fn_name](*args)
        o_res = getattr(oracle, fn_name)(*args)
        assert r_res[2] == o_res[2]
        assert np.allclose(r_res[0], o_res[0], rtol=1e-5, atol=1e-4, equal_nan=True)
        assert np.allclose(r_res[1], o_res[1], rtol=1e-5, atol=1e-4, equal_nan=True)

    for fn_name, args in [
        ("calculate_pi_gridded_diagnostics", (sst3, psl3, plevs, t3, r3)),
        ("calculate_pi_gridded_diagnostics_with_missing", (sst3_m, psl3, plevs, t3, r3_m)),
    ]:
        r_res = globals()[fn_name](*args, outflow_source_flag=0, ckcd_in=0.9)
        o_res = getattr(oracle, fn_name)(*args, outflow_source_flag=0, ckcd_in=0.9)
        assert r_res[2] == o_res[2]
        for idx in (0, 1, 3, 4, 5, 6, 7):
            assert np.allclose(r_res[idx], o_res[idx], rtol=1e-5, atol=1e-4, equal_nan=True)
        assert np.isclose(r_res[8], o_res[8], rtol=1e-6, atol=1e-6)

    # 7-10. 4D gridded (clean + with missing + diagnostics)
    sst4_m = sst4.copy(order="F")
    sst4_m[1, 0, 2] = undef
    for fn_name, args in [
        ("calculate_pi_4d_data", (sst4, psl4, plevs, t4, r4)),
        ("calculate_pi_4d_with_missing", (sst4_m, psl4, plevs, t4, r4)),
    ]:
        r_res = globals()[fn_name](*args)
        o_res = getattr(oracle, fn_name)(*args)
        assert r_res[2] == o_res[2]
        assert np.allclose(r_res[0], o_res[0], rtol=1e-5, atol=1e-4, equal_nan=True)
        assert np.allclose(r_res[1], o_res[1], rtol=1e-5, atol=1e-4, equal_nan=True)

    for fn_name, args in [
        ("calculate_pi_4d_diagnostics", (sst4, psl4, plevs, t4, r4)),
        ("calculate_pi_4d_diagnostics_with_missing", (sst4_m, psl4, plevs, t4, r4)),
    ]:
        r_res = globals()[fn_name](*args, outflow_source_flag=1, ckcd_in=0.85)
        o_res = getattr(oracle, fn_name)(*args, outflow_source_flag=1, ckcd_in=0.85)
        assert r_res[2] == o_res[2]
        for idx in (0, 1, 3, 4, 5, 6, 7):
            assert np.allclose(r_res[idx], o_res[idx], rtol=1e-5, atol=1e-4, equal_nan=True)
        assert np.isclose(r_res[8], o_res[8], rtol=1e-6, atol=1e-6)

    # 11. cape helper
    rc = gpi_cape(
        float(sst3[0, 0]),
        float(r3[0, 0, 0]),
        float(plevs[0]),
        t3[:, 0, 0],
        r3[:, 0, 0],
        plevs,
        len(plevs),
        0.0,
    )
    oc = oracle.cape(
        float(sst3[0, 0]),
        float(r3[0, 0, 0]),
        float(plevs[0]),
        t3[:, 0, 0],
        r3[:, 0, 0],
        plevs,
        len(plevs),
        0.0,
    )
    assert rc[3] == oc[3]
    assert np.allclose(rc[:3], oc[:3], rtol=1e-5, atol=1e-4)


def test_differential_oracle_cape_all_8():
    oracle = load_oracle("calc/cape/cape_core*.so")
    p1, t1, td1 = sample_sounding_1d()
    p3, t3, td3 = sample_sounding_3d(nlat=3, nlon=4, order="F")

    assert np.allclose(cape_profile(p1, t1, td1), oracle.cape_profile(p1, t1, td1), rtol=1e-12, atol=1e-12)
    assert np.allclose(
        parcel_profile(p1, t1, td1), oracle.parcel_profile(p1, t1, td1), rtol=1e-12, atol=1e-12
    )

    mup_r = most_unstable_parcel(p1, t1, td1, depth=300.0)
    mup_o = oracle.most_unstable_parcel(p1, t1, td1, depth=300.0)
    assert mup_r[3] == mup_o[3]
    assert np.allclose(mup_r[:3], mup_o[:3], rtol=1e-12, atol=1e-12)
    assert np.allclose(
        mucape_profile(p1, t1, td1, depth=300.0),
        oracle.mucape_profile(p1, t1, td1, depth=300.0),
        rtol=1e-12,
        atol=1e-12,
    )

    for a, b in zip(cape_grid(p3, t3, td3), oracle.cape_grid(p3, t3, td3)):
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12)
    assert np.allclose(
        parcel_profile_grid(p3, t3, td3), oracle.parcel_profile_grid(p3, t3, td3), rtol=1e-12, atol=1e-12
    )

    mupg_r = most_unstable_parcel_grid(p3, t3, td3, depth=300.0)
    mupg_o = oracle.most_unstable_parcel_grid(p3, t3, td3, depth=300.0)
    for idx in range(3):
        assert np.allclose(mupg_r[idx], mupg_o[idx], rtol=1e-12, atol=1e-12, equal_nan=True)
    assert np.array_equal(mupg_r[3], mupg_o[3])

    for a, b in zip(mucape_grid(p3, t3, td3, depth=300.0), oracle.mucape_grid(p3, t3, td3, depth=300.0)):
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12)


def test_differential_oracle_dcape_and_srh():
    dc_oracle = load_oracle("calc/dcape/dcape_core*.so")
    srh_oracle = load_oracle("calc/srh/srh_core*.so")

    p1, t1, td1 = sample_sounding_1d()
    p3, t3, td3 = sample_sounding_3d(nlat=3, nlon=4, order="F")
    assert np.isclose(
        dcape_profile(p1, t1, td1), dc_oracle.dcape_profile(p1, t1, td1), rtol=1e-12, atol=1e-12
    )
    assert np.allclose(dcape_grid(p3, t3, td3), dc_oracle.dcape_grid(p3, t3, td3), rtol=1e-12, atol=1e-12)

    h1 = np.array([250.0, 700.0, 1500.0, 3100.0, 5720.0, 7120.0], dtype=np.float64)
    u1 = np.array([-1.0, 0.0, 2.0, 8.0, 16.0, 22.0], dtype=np.float64)
    v1 = np.array([2.0, 7.0, 10.0, 13.0, 19.0, 10.0], dtype=np.float64)
    assert np.allclose(
        srh_profile(h1, u1, v1, 2000.0, bottom=250.0, storm_u=6.0, storm_v=8.0),
        srh_oracle.srh_profile(h1, u1, v1, 2000.0, bottom=250.0, storm_u=6.0, storm_v=8.0),
        rtol=1e-12,
        atol=1e-12,
    )

    h3 = np.broadcast_to(h1[:, None, None], (6, 3, 4)).copy(order="F")
    u3 = np.broadcast_to(u1[:, None, None], (6, 3, 4)).copy(order="F")
    v3 = np.broadcast_to(v1[:, None, None], (6, 3, 4)).copy(order="F")
    for a, b in zip(
        srh_grid(h3, u3, v3, 2000.0, bottom=250.0, storm_u=6.0, storm_v=8.0),
        srh_oracle.srh_grid(h3, u3, v3, 2000.0, bottom=250.0, storm_u=6.0, storm_v=8.0),
    ):
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12)


def test_gpi_downcast_warnings_and_float32_silence():
    plevs, sst3, psl3, t3, r3, sst4, psl4, t4, r4 = sample_gpi_inputs()
    plevs64 = plevs.astype(np.float64)
    sst3_64, psl3_64 = sst3.astype(np.float64), psl3.astype(np.float64)
    t3_64, r3_64 = t3.astype(np.float64), r3.astype(np.float64)
    sst4_64, psl4_64 = sst4.astype(np.float64), psl4.astype(np.float64)
    t4_64, r4_64 = t4.astype(np.float64), r4.astype(np.float64)

    bindings = [
        (
            calculate_pi_single_profile,
            (float(sst3[0, 0]), float(psl3[0, 0]), plevs, t3[:, 0, 0], r3[:, 0, 0], len(plevs)),
            (float(sst3[0, 0]), float(psl3[0, 0]), plevs64, t3_64[:, 0, 0], r3_64[:, 0, 0], len(plevs)),
        ),
        (
            calculate_pi_profile_diagnostics,
            (float(sst3[0, 0]), float(psl3[0, 0]), plevs, t3[:, 0, 0], r3[:, 0, 0], len(plevs)),
            (float(sst3[0, 0]), float(psl3[0, 0]), plevs64, t3_64[:, 0, 0], r3_64[:, 0, 0], len(plevs)),
        ),
        (
            calculate_pi_gridded_data,
            (sst3, psl3, plevs, t3, r3),
            (sst3_64, psl3_64, plevs64, t3_64, r3_64),
        ),
        (
            calculate_pi_gridded_with_missing,
            (sst3, psl3, plevs, t3, r3),
            (sst3_64, psl3_64, plevs64, t3_64, r3_64),
        ),
        (
            calculate_pi_gridded_diagnostics,
            (sst3, psl3, plevs, t3, r3),
            (sst3_64, psl3_64, plevs64, t3_64, r3_64),
        ),
        (
            calculate_pi_gridded_diagnostics_with_missing,
            (sst3, psl3, plevs, t3, r3),
            (sst3_64, psl3_64, plevs64, t3_64, r3_64),
        ),
        (
            calculate_pi_4d_data,
            (sst4, psl4, plevs, t4, r4),
            (sst4_64, psl4_64, plevs64, t4_64, r4_64),
        ),
        (
            calculate_pi_4d_with_missing,
            (sst4, psl4, plevs, t4, r4),
            (sst4_64, psl4_64, plevs64, t4_64, r4_64),
        ),
        (
            calculate_pi_4d_diagnostics,
            (sst4, psl4, plevs, t4, r4),
            (sst4_64, psl4_64, plevs64, t4_64, r4_64),
        ),
        (
            calculate_pi_4d_diagnostics_with_missing,
            (sst4, psl4, plevs, t4, r4),
            (sst4_64, psl4_64, plevs64, t4_64, r4_64),
        ),
        (
            gpi_cape,
            (
                float(sst3[0, 0]),
                float(r3[0, 0, 0]),
                float(plevs[0]),
                t3[:, 0, 0],
                r3[:, 0, 0],
                plevs,
                len(plevs),
                0.0,
            ),
            (
                float(sst3[0, 0]),
                float(r3[0, 0, 0]),
                float(plevs[0]),
                t3_64[:, 0, 0],
                r3_64[:, 0, 0],
                plevs64,
                len(plevs),
                0.0,
            ),
        ),
    ]

    for fn, args_f32, args_f64 in bindings:
        with warnings.catch_warnings(record=True) as w32:
            warnings.simplefilter("always")
            res32 = fn(*args_f32)
        assert len(w32) == 0, f"{fn.__name__} emitted unexpected warning for float32 inputs: {w32}"

        with warnings.catch_warnings(record=True) as w64:
            warnings.simplefilter("always")
            res64 = fn(*args_f64)
        assert len(w64) == 1, f"{fn.__name__} expected 1 consolidated warning for float64 inputs, got {len(w64)}"
        assert issubclass(w64[0].category, UserWarning)
        msg = str(w64[0].message)
        assert "float64" in msg and "float32" in msg and "np.float32" in msg

        for a, b in zip(res32, res64):
            if isinstance(a, np.ndarray):
                assert np.array_equal(a, b, equal_nan=True)
            elif isinstance(a, float) and np.isnan(a):
                assert np.isnan(b)
            else:
                assert a == b

    # Wider integer inputs (int64) also trigger the downcast warning.
    with warnings.catch_warnings(record=True) as w_i64:
        warnings.simplefilter("always")
        calculate_pi_single_profile(
            float(sst3[0, 0]),
            float(psl3[0, 0]),
            plevs.astype(np.int64),
            t3[:, 0, 0],
            r3[:, 0, 0],
            len(plevs),
        )
    assert len(w_i64) == 1
    assert "pressure_levels (int64)" in str(w_i64[0].message)

