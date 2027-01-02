//! Pure-Rust Downdraft CAPE (DCAPE) kernels.
//!
//! Preserves 1:1 numerical parity with `src/skybornbackend/calc/dcape/fortran/dcape.f90`
//! (minimum Bolton theta-e within 700–500 hPa, RK4 moist pseudo-adiabatic descent,
//! log-pressure trapezoidal integration of negative buoyancy).

use std::mem::MaybeUninit;

use rayon::prelude::*;
use skyborn_core::fast_math::{fast_exp_f64_hp_x8, fast_ln_f64_hp, fast_ln_f64_hp_x4};
use skyborn_core::PAR_WORK_THRESHOLD;

use crate::common::{
    adaptive_chunk_cols, c_to_f_col, clean_and_sort_grid_col, clean_and_sort_slices,
    detect_shared_pressure, grid_col_indices, lcl_bolton, mixing_ratio_from_e_pa,
    rk4_integrate_moist_t, rk4_integrate_moist_t_steps, rk4_integrate_moist_t_x8_steps,
    rk4_integrate_moist_t_x8_var, sat_vapor_pressure_hpa, sat_vapor_pressure_pa_from_tk,
    thetae_bolton_like_metpy, validate_3d_shapes, virtual_temp_k, LevelBuf64, OutputOrder,
    PressureGrid, SharedPressurePlan, SyncPtr, INLINE_LEVELS, RD, TK_OFFSET,
};
pub use crate::GridInput3D;

const STACK_LEVELS: usize = INLINE_LEVELS;

#[inline]
fn compute_ln_p(p: &[f64], ln_p: &mut [f64]) {
    let m = p.len();
    let mut k = 0usize;
    while k + 4 <= m {
        let l4 = fast_ln_f64_hp_x4([p[k], p[k + 1], p[k + 2], p[k + 3]]);
        ln_p[k..k + 4].copy_from_slice(&l4);
        k += 4;
    }
    while k < m {
        ln_p[k] = fast_ln_f64_hp(p[k]);
        k += 1;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn interp_linear_p_ln(
    p0: f64,
    lnp0: f64,
    v0: f64,
    p1: f64,
    lnp1: f64,
    v1: f64,
    p_target: f64,
    lnp_target: f64,
) -> f64 {
    if (p1 - p0).abs() < 1.0e-12 {
        return v0;
    }
    let w = if p0 > 0.0 && p1 > 0.0 && p_target > 0.0 {
        let dlnp = lnp1 - lnp0;
        if dlnp.abs() < 1.0e-12 {
            return v0;
        }
        (lnp_target - lnp0) / dlnp
    } else {
        (p_target - p0) / (p1 - p0)
    };
    v0 + w * (v1 - v0)
}

fn thetae_min_in_700_500(
    p: &[f64],
    ln_p: &[f64],
    t: &[f64],
    td: &[f64],
) -> Option<(f64, f64, f64)> {
    let m = p.len();
    let mut min_te = 1.0e99_f64;
    let mut start_p = f64::NAN;
    let mut start_t = f64::NAN;
    let mut start_td = f64::NAN;
    let mut found = false;

    for k in 0..m {
        if p[k] >= 500.0 && p[k] <= 700.0 {
            let te = thetae_bolton_like_metpy(p[k], t[k], td[k]);
            if te < min_te {
                min_te = te;
                start_p = p[k];
                start_t = t[k];
                start_td = td[k];
                found = true;
            }
        }
    }

    let ln_bounds = [700.0_f64.ln(), 500.0_f64.ln()];
    for (&bound, &ln_bound) in [700.0_f64, 500.0_f64].iter().zip(ln_bounds.iter()) {
        for k in 0..m.saturating_sub(1) {
            if (p[k] >= bound && p[k + 1] <= bound) || (p[k] <= bound && p[k + 1] >= bound) {
                let tb = interp_linear_p_ln(
                    p[k],
                    ln_p[k],
                    t[k],
                    p[k + 1],
                    ln_p[k + 1],
                    t[k + 1],
                    bound,
                    ln_bound,
                );
                let tdb = interp_linear_p_ln(
                    p[k],
                    ln_p[k],
                    td[k],
                    p[k + 1],
                    ln_p[k + 1],
                    td[k + 1],
                    bound,
                    ln_bound,
                );
                let te = thetae_bolton_like_metpy(bound, tb, tdb);
                if te < min_te {
                    min_te = te;
                    start_p = bound;
                    start_t = tb;
                    start_td = tdb;
                    found = true;
                }
                break;
            }
        }
    }

    if found {
        Some((start_p, start_t, start_td))
    } else {
        None
    }
}

#[inline]
fn dcape_integral_known_parcel(
    p: &[f64],
    ln_p: &[f64],
    t: &[f64],
    td: &[f64],
    parcel_tk: &[f64],
    start_idx: usize,
) -> f64 {
    let mut integral = 0.0_f64;
    let mut prev_diff = 0.0_f64;
    let mut prev_lnp = 0.0_f64;
    for k in 0..=start_idx {
        let p_pa = p[k] * 100.0;
        let e_env = sat_vapor_pressure_hpa(td[k]) * 100.0;
        let r_env = mixing_ratio_from_e_pa(p_pa, e_env);
        let tv_env = virtual_temp_k(t[k] + TK_OFFSET, r_env);

        let e_par = sat_vapor_pressure_pa_from_tk(parcel_tk[k]);
        let r_par = mixing_ratio_from_e_pa(p_pa, e_par);
        let tv_par = virtual_temp_k(parcel_tk[k], r_par);

        let diff = tv_env - tv_par;
        let lnp = ln_p[k];
        if k > 0 {
            integral += 0.5 * (prev_diff + diff) * (lnp - prev_lnp);
        }
        prev_diff = diff;
        prev_lnp = lnp;
    }

    let mut dcape = -RD * integral;
    if !dcape.is_finite() {
        dcape = f64::NAN;
    } else if dcape < 0.0 {
        dcape = 0.0;
    }
    dcape
}

fn dcape_from_clean_sorted(
    p: &[f64],
    ln_p: &mut [f64],
    t: &[f64],
    td: &[f64],
    parcel_tk: &mut [f64],
) -> f64 {
    let m = p.len();
    if m < 4 {
        return f64::NAN;
    }
    compute_ln_p(p, &mut ln_p[..m]);
    let Some((start_p_hpa, start_t_c, start_td_c)) = thetae_min_in_700_500(p, &ln_p[..m], t, td)
    else {
        return f64::NAN;
    };

    let mut start_idx: Option<usize> = None;
    for (k, &pk) in p.iter().enumerate() {
        if pk >= start_p_hpa {
            start_idx = Some(k);
        } else {
            break;
        }
    }
    let start_idx = match start_idx {
        Some(idx) if idx >= 1 => idx,
        _ => return f64::NAN,
    };

    let (plcl_hpa, tlcl_k) = lcl_bolton(start_p_hpa, start_t_c, start_td_c);
    let tw_start_k = rk4_integrate_moist_t(plcl_hpa * 100.0, tlcl_k, start_p_hpa * 100.0);

    parcel_tk[start_idx] =
        rk4_integrate_moist_t(start_p_hpa * 100.0, tw_start_k, p[start_idx] * 100.0);
    for k in (1..=start_idx).rev() {
        parcel_tk[k - 1] = rk4_integrate_moist_t(p[k] * 100.0, parcel_tk[k], p[k - 1] * 100.0);
    }

    dcape_integral_known_parcel(p, &ln_p[..m], t, td, parcel_tk, start_idx)
}

/// Precomputed 700–500 hPa search bounds and interpolation weights for a shared-pressure grid.
struct DcapePressureMeta {
    in_range_k: Vec<usize>,
    bracket_700: Option<(usize, f64)>,
    bracket_500: Option<(usize, f64)>,
    start_idx_700: Option<usize>,
    start_idx_500: Option<usize>,
}

impl DcapePressureMeta {
    fn from_plan(plan: &SharedPressurePlan) -> Self {
        let p = plan.p_hpa.as_slice();
        let ln_p = plan.ln_p.as_slice();
        let nlev = plan.nlev;
        let mut in_range_k = Vec::new();
        for (k, &pk) in p.iter().enumerate() {
            if (500.0..=700.0).contains(&pk) {
                in_range_k.push(k);
            }
        }

        let find_bracket = |bound: f64| -> Option<(usize, f64)> {
            let ln_bound = bound.ln();
            for k in 0..nlev.saturating_sub(1) {
                if (p[k] >= bound && p[k + 1] <= bound) || (p[k] <= bound && p[k + 1] >= bound) {
                    let w = if (p[k + 1] - p[k]).abs() < 1.0e-12
                        || (ln_p[k + 1] - ln_p[k]).abs() < 1.0e-12
                    {
                        0.0
                    } else {
                        (ln_bound - ln_p[k]) / (ln_p[k + 1] - ln_p[k])
                    };
                    return Some((k, w));
                }
            }
            None
        };

        let find_start_idx = |start_p: f64| -> Option<usize> {
            let mut idx = None;
            for (k, &pk) in p.iter().enumerate() {
                if pk >= start_p {
                    idx = Some(k);
                } else {
                    break;
                }
            }
            idx.filter(|&i| i >= 1)
        };

        Self {
            in_range_k,
            bracket_700: find_bracket(700.0),
            bracket_500: find_bracket(500.0),
            start_idx_700: find_start_idx(700.0),
            start_idx_500: find_start_idx(500.0),
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn load_col_shared(
    nlev: usize,
    ncols: usize,
    is_reversed: bool,
    is_c_input: bool,
    col: usize,
    t_slice: &[f64],
    td_slice: &[f64],
    t_out: &mut [f64],
    td_out: &mut [f64],
) -> bool {
    let mut ok = true;
    if is_c_input {
        for k in 0..nlev {
            let k_src = if is_reversed { nlev - 1 - k } else { k };
            let off = k_src * ncols + col;
            let tv = t_slice[off];
            let tdv = td_slice[off];
            t_out[k] = tv;
            td_out[k] = tdv;
            ok &= tv.is_finite() & tdv.is_finite();
        }
    } else {
        let off = col * nlev;
        let ts = &t_slice[off..off + nlev];
        let tds = &td_slice[off..off + nlev];
        if is_reversed {
            for k in 0..nlev {
                let tv = ts[nlev - 1 - k];
                let tdv = tds[nlev - 1 - k];
                t_out[k] = tv;
                td_out[k] = tdv;
                ok &= tv.is_finite() & tdv.is_finite();
            }
        } else {
            for k in 0..nlev {
                let tv = ts[k];
                let tdv = tds[k];
                t_out[k] = tv;
                td_out[k] = tdv;
                ok &= tv.is_finite() & tdv.is_finite();
            }
        }
    }
    ok
}

#[inline(always)]
fn sat_vapor_pressure_pa_from_tc_x8(tc: [f64; 8]) -> [f64; 8] {
    let mut arg = [0.0; 8];
    for l in 0..8 {
        arg[l] = 17.67 * tc[l] / (tc[l] + 243.5);
    }
    let e = fast_exp_f64_hp_x8(arg);
    let mut out = [0.0; 8];
    for l in 0..8 {
        out[l] = 611.2 * e[l];
    }
    out
}

#[inline(always)]
fn sat_vapor_pressure_pa_from_tk_x8(tk: [f64; 8]) -> [f64; 8] {
    let mut arg = [0.0; 8];
    for l in 0..8 {
        let tc = tk[l] - TK_OFFSET;
        arg[l] = 17.67 * tc / (tc + 243.5);
    }
    let e = fast_exp_f64_hp_x8(arg);
    let mut out = [0.0; 8];
    for l in 0..8 {
        out[l] = 611.2 * e[l];
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_dcape_batch8_same_start(
    plan: &SharedPressurePlan,
    start_idx: usize,
    t_lanes: &[[f64; 8]],
    td_lanes: &[[f64; 8]],
    t_par_start: [f64; 8],
    parcel_lanes: &mut [[f64; 8]],
) -> [f64; 8] {
    let p_pa = plan.p_pa.as_slice();
    let ln_p = plan.ln_p.as_slice();
    let nsteps = plan.nsteps.as_slice();
    let rk4_h = plan.rk4_h.as_slice();

    let mut t_cur = t_par_start;
    parcel_lanes[start_idx] = t_cur;
    for k in (1..=start_idx).rev() {
        t_cur = rk4_integrate_moist_t_x8_steps(p_pa[k], t_cur, nsteps[k], -rk4_h[k]);
        parcel_lanes[k - 1] = t_cur;
    }

    let mut integral = [0.0_f64; 8];
    let mut prev_diff = [0.0_f64; 8];
    let mut prev_lnp = 0.0_f64;
    for k in 0..=start_idx {
        let ppa = p_pa[k];
        let tk_env = t_lanes[k];
        let td_env = td_lanes[k];
        let tk_par = parcel_lanes[k];
        let e_env = sat_vapor_pressure_pa_from_tc_x8(td_env);
        let e_par = sat_vapor_pressure_pa_from_tk_x8(tk_par);
        let lnp = ln_p[k];
        let dlnp = 0.5 * (lnp - prev_lnp);
        for l in 0..8 {
            let r_env = mixing_ratio_from_e_pa(ppa, e_env[l]);
            let tv_env = virtual_temp_k(tk_env[l] + TK_OFFSET, r_env);
            let r_par = mixing_ratio_from_e_pa(ppa, e_par[l]);
            let tv_par = virtual_temp_k(tk_par[l], r_par);
            let diff = tv_env - tv_par;
            if k > 0 {
                integral[l] += (prev_diff[l] + diff) * dlnp;
            }
            prev_diff[l] = diff;
        }
        prev_lnp = lnp;
    }

    let mut out = [0.0_f64; 8];
    for l in 0..8 {
        let mut dcape = -RD * integral[l];
        if !dcape.is_finite() {
            dcape = f64::NAN;
        } else if dcape < 0.0 {
            dcape = 0.0;
        }
        out[l] = dcape;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_dcape_shared_range(
    plan: &SharedPressurePlan,
    meta: &DcapePressureMeta,
    nlat: usize,
    nlon: usize,
    is_c_input: bool,
    out_order: OutputOrder,
    p_grid: PressureGrid<'_>,
    t_g: GridInput3D<'_>,
    td_g: GridInput3D<'_>,
    t_slice: &[f64],
    td_slice: &[f64],
    start_col: usize,
    end_col: usize,
    out_ptr: SyncPtr,
) {
    let nlev = plan.nlev;
    let ncols = nlat * nlon;
    let p_hpa = plan.p_hpa.as_slice();
    let p_pa = plan.p_pa.as_slice();
    let ln_p = plan.ln_p.as_slice();
    let nsteps = plan.nsteps.as_slice();
    let rk4_h = plan.rk4_h.as_slice();
    let same_order = is_c_input == (out_order == OutputOrder::COrder);

    let mut p_buf = LevelBuf64::zeroed(nlev);
    let mut ln_buf = LevelBuf64::zeroed(nlev);
    let mut t_buf = LevelBuf64::zeroed(nlev);
    let mut td_buf = LevelBuf64::zeroed(nlev);
    let mut parcel_buf = LevelBuf64::zeroed(nlev);

    let count = end_col - start_col;
    debug_assert!(count <= 512);
    let mut col_sidx = [-1_i16; 512];
    let mut col_plcl_pa = [0.0_f64; 512];
    let mut col_tlcl_k = [0.0_f64; 512];
    let mut col_start_pa = [0.0_f64; 512];

    let mut t_lanes_stack = [[0.0_f64; 8]; STACK_LEVELS];
    let mut td_lanes_stack = [[0.0_f64; 8]; STACK_LEVELS];
    let mut parcel_lanes_stack = [[0.0_f64; 8]; STACK_LEVELS];
    let mut lanes_heap = if nlev <= STACK_LEVELS {
        None
    } else {
        Some((
            vec![[0.0_f64; 8]; nlev],
            vec![[0.0_f64; 8]; nlev],
            vec![[0.0_f64; 8]; nlev],
        ))
    };
    let (t_lanes, td_lanes, parcel_lanes) = if let Some(ref mut lh) = lanes_heap {
        (
            lh.0.as_mut_slice(),
            lh.1.as_mut_slice(),
            lh.2.as_mut_slice(),
        )
    } else {
        (
            &mut t_lanes_stack[..nlev],
            &mut td_lanes_stack[..nlev],
            &mut parcel_lanes_stack[..nlev],
        )
    };

    for offset in 0..count {
        let col = start_col + offset;
        let out_idx = if same_order {
            col
        } else if is_c_input {
            c_to_f_col(col, nlat, nlon)
        } else {
            grid_col_indices(col, nlat, nlon)
        };

        if !load_col_shared(
            nlev,
            ncols,
            plan.is_reversed,
            is_c_input,
            col,
            t_slice,
            td_slice,
            t_buf.as_mut_slice(),
            td_buf.as_mut_slice(),
        ) {
            let col_f = if is_c_input {
                c_to_f_col(col, nlat, nlon)
            } else {
                col
            };
            let m = clean_and_sort_grid_col(
                nlev,
                grid_col_indices(col_f, nlat, nlon),
                col_f,
                ncols,
                p_grid,
                t_g,
                td_g,
                p_buf.as_mut_slice(),
                t_buf.as_mut_slice(),
                td_buf.as_mut_slice(),
            );
            let val = dcape_from_clean_sorted(
                &p_buf.as_slice()[..m],
                ln_buf.as_mut_slice(),
                &t_buf.as_slice()[..m],
                &td_buf.as_slice()[..m],
                parcel_buf.as_mut_slice(),
            );
            // SAFETY: `out_idx` is unique to `col` and `< ncols`.
            unsafe {
                out_ptr.write_at(out_idx, val);
            }
            continue;
        }

        let ts = t_buf.as_slice();
        let tds = td_buf.as_slice();
        let mut min_te = 1.0e99_f64;
        let mut start_p = f64::NAN;
        let mut start_t = f64::NAN;
        let mut start_td = f64::NAN;
        let mut best_idx: Option<usize> = None;

        for &k in &meta.in_range_k {
            let te = thetae_bolton_like_metpy(p_hpa[k], ts[k], tds[k]);
            if te < min_te {
                min_te = te;
                start_p = p_hpa[k];
                start_t = ts[k];
                start_td = tds[k];
                best_idx = if k >= 1 { Some(k) } else { None };
            }
        }
        if let Some((k, w)) = meta.bracket_700 {
            let tb = ts[k] + w * (ts[k + 1] - ts[k]);
            let tdb = tds[k] + w * (tds[k + 1] - tds[k]);
            let te = thetae_bolton_like_metpy(700.0, tb, tdb);
            if te < min_te {
                min_te = te;
                start_p = 700.0;
                start_t = tb;
                start_td = tdb;
                best_idx = meta.start_idx_700;
            }
        }
        if let Some((k, w)) = meta.bracket_500 {
            let tb = ts[k] + w * (ts[k + 1] - ts[k]);
            let tdb = tds[k] + w * (tds[k + 1] - tds[k]);
            let te = thetae_bolton_like_metpy(500.0, tb, tdb);
            if te < min_te {
                start_p = 500.0;
                start_t = tb;
                start_td = tdb;
                best_idx = meta.start_idx_500;
            }
        }

        let Some(sidx) = best_idx else {
            // SAFETY: `out_idx` is unique to `col` and `< ncols`.
            unsafe {
                out_ptr.write_at(out_idx, f64::NAN);
            }
            continue;
        };

        let (plcl_hpa, tlcl_k) = lcl_bolton(start_p, start_t, start_td);
        col_sidx[offset] = sidx as i16;
        col_plcl_pa[offset] = plcl_hpa * 100.0;
        col_tlcl_k[offset] = tlcl_k;
        col_start_pa[offset] = start_p * 100.0;
    }

    // Group columns sharing the same start_idx into 8-wide lockstep RK4 descent batches.
    let mut batch_cols = [0usize; 8];
    let mut batch_plcl = [0.0_f64; 8];
    let mut batch_tlcl = [0.0_f64; 8];
    let mut batch_start_p = [0.0_f64; 8];
    for sidx in 1..nlev {
        let target = sidx as i16;
        let p_sidx_pa = p_pa[sidx];
        let mut n_batch = 0usize;
        for (offset, &si) in col_sidx[..count].iter().enumerate() {
            if si != target {
                continue;
            }
            batch_cols[n_batch] = start_col + offset;
            batch_plcl[n_batch] = col_plcl_pa[offset];
            batch_tlcl[n_batch] = col_tlcl_k[offset];
            batch_start_p[n_batch] = col_start_pa[offset];
            n_batch += 1;
            if n_batch == 8 {
                let tw8 = rk4_integrate_moist_t_x8_var(batch_plcl, batch_tlcl, batch_start_p);
                let t0_8 = rk4_integrate_moist_t_x8_var(batch_start_p, tw8, [p_sidx_pa; 8]);
                for (l, &c) in batch_cols.iter().enumerate() {
                    if is_c_input {
                        for k in 0..=sidx {
                            let k_src = if plan.is_reversed { nlev - 1 - k } else { k };
                            let off = k_src * ncols + c;
                            t_lanes[k][l] = t_slice[off];
                            td_lanes[k][l] = td_slice[off];
                        }
                    } else {
                        let off = c * nlev;
                        for k in 0..=sidx {
                            let k_src = if plan.is_reversed { nlev - 1 - k } else { k };
                            t_lanes[k][l] = t_slice[off + k_src];
                            td_lanes[k][l] = td_slice[off + k_src];
                        }
                    }
                }
                let res8 = run_dcape_batch8_same_start(
                    plan,
                    sidx,
                    &t_lanes[..=sidx],
                    &td_lanes[..=sidx],
                    t0_8,
                    &mut parcel_lanes[..=sidx],
                );
                for (l, &c) in batch_cols.iter().enumerate() {
                    let out_idx = if same_order {
                        c
                    } else if is_c_input {
                        c_to_f_col(c, nlat, nlon)
                    } else {
                        grid_col_indices(c, nlat, nlon)
                    };
                    // SAFETY: `out_idx` is unique to `c` and `< ncols`.
                    unsafe {
                        out_ptr.write_at(out_idx, res8[l]);
                    }
                }
                n_batch = 0;
            }
        }
        for l in 0..n_batch {
            let c = batch_cols[l];
            load_col_shared(
                nlev,
                ncols,
                plan.is_reversed,
                is_c_input,
                c,
                t_slice,
                td_slice,
                t_buf.as_mut_slice(),
                td_buf.as_mut_slice(),
            );
            let tw_start_k = rk4_integrate_moist_t(batch_plcl[l], batch_tlcl[l], batch_start_p[l]);
            let ptk = parcel_buf.as_mut_slice();
            ptk[sidx] = rk4_integrate_moist_t(batch_start_p[l], tw_start_k, p_sidx_pa);
            for k in (1..=sidx).rev() {
                ptk[k - 1] = rk4_integrate_moist_t_steps(p_pa[k], ptk[k], nsteps[k], -rk4_h[k]);
            }
            let val = dcape_integral_known_parcel(
                p_hpa,
                ln_p,
                t_buf.as_slice(),
                td_buf.as_slice(),
                ptk,
                sidx,
            );
            let out_idx = if same_order {
                c
            } else if is_c_input {
                c_to_f_col(c, nlat, nlon)
            } else {
                grid_col_indices(c, nlat, nlon)
            };
            // SAFETY: `out_idx` is unique to `c` and `< ncols`.
            unsafe {
                out_ptr.write_at(out_idx, val);
            }
        }
    }
}

/// Compute Downdraft Convective Available Potential Energy (DCAPE, `J kg^-1`) for a single vertical profile.
pub fn dcape_profile(
    pressure_hpa: &[f64],
    temperature_c: &[f64],
    dewpoint_c: &[f64],
) -> Result<f64, String> {
    let nlev = pressure_hpa.len();
    if temperature_c.len() != nlev || dewpoint_c.len() != nlev {
        return Err("pressure, temperature, and dewpoint must share a length".to_string());
    }
    if nlev < 4 {
        return Ok(f64::NAN);
    }
    if nlev <= STACK_LEVELS {
        let mut p_buf = [0.0; STACK_LEVELS];
        let mut ln_buf = [0.0; STACK_LEVELS];
        let mut t_buf = [0.0; STACK_LEVELS];
        let mut td_buf = [0.0; STACK_LEVELS];
        let mut parcel_tk = [0.0; STACK_LEVELS];
        let m = clean_and_sort_slices(
            pressure_hpa,
            temperature_c,
            dewpoint_c,
            &mut p_buf[..nlev],
            &mut t_buf[..nlev],
            &mut td_buf[..nlev],
        );
        Ok(dcape_from_clean_sorted(
            &p_buf[..m],
            &mut ln_buf[..nlev],
            &t_buf[..m],
            &td_buf[..m],
            &mut parcel_tk[..nlev],
        ))
    } else {
        let mut p_buf = vec![0.0; nlev];
        let mut ln_buf = vec![0.0; nlev];
        let mut t_buf = vec![0.0; nlev];
        let mut td_buf = vec![0.0; nlev];
        let mut parcel_tk = vec![0.0; nlev];
        let m = clean_and_sort_slices(
            pressure_hpa,
            temperature_c,
            dewpoint_c,
            &mut p_buf,
            &mut t_buf,
            &mut td_buf,
        );
        Ok(dcape_from_clean_sorted(
            &p_buf[..m],
            &mut ln_buf,
            &t_buf[..m],
            &td_buf[..m],
            &mut parcel_tk,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn dcape_grid_impl(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    p: PressureGrid<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    out_order: OutputOrder,
    out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let ncols = validate_3d_shapes(nlev, nlat, nlon, p, temperature, dewpoint)?;
    if out.len() != ncols {
        return Err("output buffer must have length nlat * nlon".to_string());
    }
    if ncols == 0 {
        return Ok(());
    }
    if nlev < 4 {
        for slot in out.iter_mut() {
            slot.write(f64::NAN);
        }
        return Ok(());
    }

    let work_elems = nlev.saturating_mul(ncols);
    let out_ptr = SyncPtr(out.as_mut_ptr() as *mut f64);

    if let Some(plan) = detect_shared_pressure(nlev, ncols, p) {
        let matching_slices = match (temperature, dewpoint) {
            (GridInput3D::Fortran(ts), GridInput3D::Fortran(tds)) => Some((false, ts, tds)),
            (GridInput3D::COrder(ts), GridInput3D::COrder(tds)) => Some((true, ts, tds)),
            _ => None,
        };
        if let Some((is_c_input, ts, tds)) = matching_slices {
            let meta = DcapePressureMeta::from_plan(&plan);
            if meta.in_range_k.is_empty()
                && meta.bracket_700.is_none()
                && meta.bracket_500.is_none()
            {
                for slot in out.iter_mut() {
                    slot.write(f64::NAN);
                }
                return Ok(());
            }
            if work_elems >= PAR_WORK_THRESHOLD {
                let chunk_cols = adaptive_chunk_cols(ncols);
                let nchunks = ncols.div_ceil(chunk_cols);
                (0..nchunks).into_par_iter().for_each(|chunk_idx| {
                    let start = chunk_idx * chunk_cols;
                    let end = (start + chunk_cols).min(ncols);
                    run_dcape_shared_range(
                        &plan,
                        &meta,
                        nlat,
                        nlon,
                        is_c_input,
                        out_order,
                        p,
                        temperature,
                        dewpoint,
                        ts,
                        tds,
                        start,
                        end,
                        out_ptr,
                    );
                });
            } else {
                for chunk_start in (0..ncols).step_by(512) {
                    let chunk_end = (chunk_start + 512).min(ncols);
                    run_dcape_shared_range(
                        &plan,
                        &meta,
                        nlat,
                        nlon,
                        is_c_input,
                        out_order,
                        p,
                        temperature,
                        dewpoint,
                        ts,
                        tds,
                        chunk_start,
                        chunk_end,
                        out_ptr,
                    );
                }
            }
            return Ok(());
        }
    }

    let run_col = |col_f: usize,
                   p_buf: &mut [f64],
                   ln_buf: &mut [f64],
                   t_buf: &mut [f64],
                   td_buf: &mut [f64],
                   parcel_tk: &mut [f64]| {
        let col_c = grid_col_indices(col_f, nlat, nlon);
        let m = clean_and_sort_grid_col(
            nlev,
            col_c,
            col_f,
            ncols,
            p,
            temperature,
            dewpoint,
            p_buf,
            t_buf,
            td_buf,
        );
        let val =
            dcape_from_clean_sorted(&p_buf[..m], ln_buf, &t_buf[..m], &td_buf[..m], parcel_tk);
        let idx = if out_order == OutputOrder::Fortran {
            col_f
        } else {
            col_c
        };
        // SAFETY: `idx` is unique to `col_f` and `< ncols`.
        unsafe {
            out_ptr.write_at(idx, val);
        }
    };

    if work_elems >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        let nchunks = ncols.div_ceil(chunk_cols);
        if nlev <= STACK_LEVELS {
            (0..nchunks).into_par_iter().for_each(|chunk_idx| {
                let mut p_buf = [0.0; STACK_LEVELS];
                let mut ln_buf = [0.0; STACK_LEVELS];
                let mut t_buf = [0.0; STACK_LEVELS];
                let mut td_buf = [0.0; STACK_LEVELS];
                let mut parcel_tk = [0.0; STACK_LEVELS];
                let start = chunk_idx * chunk_cols;
                let end = (start + chunk_cols).min(ncols);
                for col_f in start..end {
                    run_col(
                        col_f,
                        &mut p_buf[..nlev],
                        &mut ln_buf[..nlev],
                        &mut t_buf[..nlev],
                        &mut td_buf[..nlev],
                        &mut parcel_tk[..nlev],
                    );
                }
            });
        } else {
            (0..nchunks).into_par_iter().for_each_init(
                || {
                    (
                        vec![0.0; nlev],
                        vec![0.0; nlev],
                        vec![0.0; nlev],
                        vec![0.0; nlev],
                        vec![0.0; nlev],
                    )
                },
                |(p_buf, ln_buf, t_buf, td_buf, parcel_tk), chunk_idx| {
                    let start = chunk_idx * chunk_cols;
                    let end = (start + chunk_cols).min(ncols);
                    for col_f in start..end {
                        run_col(col_f, p_buf, ln_buf, t_buf, td_buf, parcel_tk);
                    }
                },
            );
        }
    } else if nlev <= STACK_LEVELS {
        let mut p_buf = [0.0; STACK_LEVELS];
        let mut ln_buf = [0.0; STACK_LEVELS];
        let mut t_buf = [0.0; STACK_LEVELS];
        let mut td_buf = [0.0; STACK_LEVELS];
        let mut parcel_tk = [0.0; STACK_LEVELS];
        for col_f in 0..ncols {
            run_col(
                col_f,
                &mut p_buf[..nlev],
                &mut ln_buf[..nlev],
                &mut t_buf[..nlev],
                &mut td_buf[..nlev],
                &mut parcel_tk[..nlev],
            );
        }
    } else {
        let mut p_buf = vec![0.0; nlev];
        let mut ln_buf = vec![0.0; nlev];
        let mut t_buf = vec![0.0; nlev];
        let mut td_buf = vec![0.0; nlev];
        let mut parcel_tk = vec![0.0; nlev];
        for col_f in 0..ncols {
            run_col(
                col_f,
                &mut p_buf,
                &mut ln_buf,
                &mut t_buf,
                &mut td_buf,
                &mut parcel_tk,
            );
        }
    }

    Ok(())
}

/// Compute DCAPE for a 3D `(nlev, nlat, nlon)` grid directly into a pre-allocated Fortran-order
/// `(nlat, nlon)` uninitialized output buffer.
pub fn dcape_grid_into_uninit(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    dcape_grid_impl(
        nlev,
        nlat,
        nlon,
        pressure.into(),
        temperature,
        dewpoint,
        OutputOrder::Fortran,
        out,
    )
}

/// Compute DCAPE grid with optional 1D shared pressure and C/Fortran output order.
#[allow(clippy::too_many_arguments)]
pub fn dcape_grid_with_order(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    pressure_1d: Option<&[f64]>,
    pressure: GridInput3D<'_>,
    temperature: GridInput3D<'_>,
    dewpoint: GridInput3D<'_>,
    c_order_out: bool,
    out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let p = match pressure_1d {
        Some(s) => PressureGrid::Shared1D(s),
        None => pressure.into(),
    };
    let out_order = if c_order_out {
        OutputOrder::COrder
    } else {
        OutputOrder::Fortran
    };
    dcape_grid_impl(nlev, nlat, nlon, p, temperature, dewpoint, out_order, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_profile() -> ([f64; 5], [f64; 5], [f64; 5]) {
        (
            [1000.0, 850.0, 700.0, 600.0, 500.0],
            [30.0, 22.0, 12.0, 5.0, -3.0],
            [22.0, 14.0, 3.0, -4.0, -12.0],
        )
    }

    #[test]
    fn dcape_profile_and_edge_cases() {
        let (p, t, td) = sample_profile();
        let val = dcape_profile(&p, &t, &td).unwrap();
        assert!(val.is_finite() && val >= 0.0);

        // Ascending order reversal yields identical result
        let mut pr = p;
        let mut tr = t;
        let mut tdr = td;
        pr.reverse();
        tr.reverse();
        tdr.reverse();
        let val_rev = dcape_profile(&pr, &tr, &tdr).unwrap();
        assert!((val - val_rev).abs() < 1e-12);

        // Too few levels -> NaN
        assert!(dcape_profile(&p[..3], &t[..3], &td[..3]).unwrap().is_nan());

        // No 700-500 layer -> NaN
        let p_low = [1000.0, 950.0, 900.0, 850.0];
        let t_low = [30.0, 26.0, 22.0, 18.0];
        let td_low = [20.0, 16.0, 12.0, 8.0];
        assert!(dcape_profile(&p_low, &t_low, &td_low).unwrap().is_nan());
    }

    #[test]
    fn dcape_grid_fortran_corder_and_heap_scratch() {
        let (p, t, td) = sample_profile();
        let nlev = p.len();
        let nlat = 64usize;
        let nlon = 64usize; // 5 * 4096 = 20480 >= PAR_WORK_THRESHOLD
        let ncols = nlat * nlon;

        let mut p_f = Vec::with_capacity(nlev * ncols);
        let mut t_f = Vec::with_capacity(nlev * ncols);
        let mut td_f = Vec::with_capacity(nlev * ncols);
        for _ in 0..ncols {
            p_f.extend_from_slice(&p);
            t_f.extend_from_slice(&t);
            td_f.extend_from_slice(&td);
        }

        let mut p_c = vec![0.0; nlev * ncols];
        let mut t_c = vec![0.0; nlev * ncols];
        let mut td_c = vec![0.0; nlev * ncols];
        for k in 0..nlev {
            for col in 0..ncols {
                p_c[k * ncols + col] = p[k];
                t_c[k * ncols + col] = t[k];
                td_c[k * ncols + col] = td[k];
            }
        }

        let expected = dcape_profile(&p, &t, &td).unwrap();

        let mut out_f = vec![MaybeUninit::<f64>::uninit(); ncols];
        dcape_grid_into_uninit(
            nlev,
            nlat,
            nlon,
            GridInput3D::Fortran(&p_f),
            GridInput3D::Fortran(&t_f),
            GridInput3D::Fortran(&td_f),
            &mut out_f,
        )
        .unwrap();

        let mut out_c = vec![MaybeUninit::<f64>::uninit(); ncols];
        dcape_grid_into_uninit(
            nlev,
            nlat,
            nlon,
            GridInput3D::COrder(&p_c),
            GridInput3D::COrder(&t_c),
            GridInput3D::COrder(&td_c),
            &mut out_c,
        )
        .unwrap();

        for idx in 0..ncols {
            // SAFETY: `dcape_grid_into_uninit` initialized all `ncols` entries in both buffers.
            let (vf, vc) = unsafe { (out_f[idx].assume_init(), out_c[idx].assume_init()) };
            assert!((vf - expected).abs() < 1e-12);
            assert!((vc - expected).abs() < 1e-12);
        }

        // Exercise > 256 level heap scratch path
        let n_hi = 270usize;
        let p_hi: Vec<f64> = (0..n_hi)
            .map(|k| 1000.0 - 600.0 * (k as f64) / ((n_hi - 1) as f64))
            .collect();
        let t_hi: Vec<f64> = (0..n_hi)
            .map(|k| 30.0 - 40.0 * (k as f64) / ((n_hi - 1) as f64))
            .collect();
        let td_hi: Vec<f64> = t_hi.iter().map(|&v| v - 8.0).collect();
        let hi_val = dcape_profile(&p_hi, &t_hi, &td_hi).unwrap();
        assert!(hi_val.is_finite() && hi_val >= 0.0);
    }
}
