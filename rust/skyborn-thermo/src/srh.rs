//! Pure-Rust Storm-Relative Helicity (SRH) kernels.
//!
//! Preserves 1:1 numerical parity with `src/skybornbackend/calc/srh/fortran/srh.f90`
//! (AGL height conversion, ascending sort, boundary interpolation with `NaN` outside
//! `[h_min, h_max]`, and sign-split hodograph cross-product integration).

use std::mem::MaybeUninit;

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

use crate::common::{
    adaptive_chunk_cols, c_to_f_col, grid_col_indices, validate_3d_shapes, OutputOrder,
    PressureGrid, SyncPtr, INLINE_LEVELS,
};
pub use crate::GridInput3D;

const STACK_LEVELS: usize = INLINE_LEVELS;
const STACK_LAY_LEVELS: usize = 2 * STACK_LEVELS + 2;

/// Output tuple from a single-profile Storm-Relative Helicity computation (`m^2 s^-2`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SrhResult {
    /// Positive storm-relative helicity (`m^2 s^-2`).
    pub pos: f64,
    /// Negative storm-relative helicity (`m^2 s^-2`).
    pub neg: f64,
    /// Total storm-relative helicity (`m^2 s^-2`).
    pub total: f64,
}

struct SrhParams {
    depth_m: f64,
    bottom_m: f64,
    storm_u_ms: f64,
    storm_v_ms: f64,
}

#[inline]
fn interp_linear_from(z: f64, h: &[f64], val: &[f64], hint: &mut usize) -> f64 {
    let m = h.len();
    if m < 2 || z < h[0] || z > h[m - 1] {
        return f64::NAN;
    }
    if z == h[0] {
        return val[0];
    }
    let mut i = (*hint).min(m - 2);
    while i > 0 && h[i] > z {
        i -= 1;
    }
    while i < m - 1 {
        if h[i] <= z && z <= h[i + 1] {
            *hint = i;
            if (h[i + 1] - h[i]).abs() < 1.0e-12 {
                return val[i];
            } else {
                let w = (z - h[i]) / (h[i + 1] - h[i]);
                return val[i] + w * (val[i + 1] - val[i]);
            }
        }
        i += 1;
    }
    f64::NAN
}

#[inline]
fn insert_bound(n_lay: &mut usize, h_lay: &mut [f64], z_bound: f64) {
    let mut pos = *n_lay;
    for (i, &hz) in h_lay[..*n_lay].iter().enumerate() {
        if hz > z_bound {
            pos = i;
            break;
        }
    }
    for i in (pos..*n_lay).rev() {
        h_lay[i + 1] = h_lay[i];
    }
    h_lay[pos] = z_bound;
    *n_lay += 1;
}

#[inline]
fn sort3(h: &mut [f64], u: &mut [f64], v: &mut [f64]) {
    let m = h.len();
    for i in 1..m {
        let th = h[i];
        let tu = u[i];
        let tv = v[i];
        let mut j = i;
        while j > 0 && h[j - 1] > th {
            h[j] = h[j - 1];
            u[j] = u[j - 1];
            v[j] = v[j - 1];
            j -= 1;
        }
        h[j] = th;
        u[j] = tu;
        v[j] = tv;
    }
}

fn srh_from_clean(
    h: &mut [f64],
    u: &mut [f64],
    v: &mut [f64],
    h_lay: &mut [f64],
    u_lay: &mut [f64],
    v_lay: &mut [f64],
    params: &SrhParams,
) -> SrhResult {
    let m = h.len();
    if m < 2 {
        return SrhResult::default();
    }

    let mut hmin = h[0];
    for &hv in &h[1..] {
        if hv < hmin {
            hmin = hv;
        }
    }
    for hv in h.iter_mut() {
        *hv -= hmin;
    }

    sort3(h, u, v);

    let top_m = params.bottom_m + params.depth_m;
    let mut n_lay = 0usize;
    for &hv in h.iter() {
        if hv >= params.bottom_m && hv <= top_m {
            h_lay[n_lay] = hv;
            n_lay += 1;
        }
    }

    let mut has_bottom = false;
    let mut has_top = false;
    for &hz in &h_lay[..n_lay] {
        if hz == params.bottom_m {
            has_bottom = true;
        }
        if hz == top_m {
            has_top = true;
        }
    }
    if !has_bottom {
        insert_bound(&mut n_lay, h_lay, params.bottom_m);
    }
    if !has_top {
        insert_bound(&mut n_lay, h_lay, top_m);
    }

    let mut hint_u = 0usize;
    let mut hint_v = 0usize;
    for k in 0..n_lay {
        let zk = h_lay[k];
        u_lay[k] = interp_linear_from(zk, h, u, &mut hint_u) - params.storm_u_ms;
        v_lay[k] = interp_linear_from(zk, h, v, &mut hint_v) - params.storm_v_ms;
    }

    let mut srh_pos = 0.0_f64;
    let mut srh_neg = 0.0_f64;
    let mut srh_total = 0.0_f64;
    for k in 0..n_lay.saturating_sub(1) {
        let ur = u_lay[k + 1] * v_lay[k] - u_lay[k] * v_lay[k + 1];
        if ur.is_finite() {
            if ur > 0.0 {
                srh_pos += ur;
            } else if ur < 0.0 {
                srh_neg += ur;
            }
            srh_total += ur;
        }
    }

    SrhResult {
        pos: srh_pos,
        neg: srh_neg,
        total: srh_total,
    }
}

#[inline]
fn filter_finite_slices(
    h_in: &[f64],
    u_in: &[f64],
    v_in: &[f64],
    h_out: &mut [f64],
    u_out: &mut [f64],
    v_out: &mut [f64],
) -> usize {
    let mut m = 0usize;
    for ((&hv, &uv), &vv) in h_in.iter().zip(u_in.iter()).zip(v_in.iter()) {
        if hv.is_finite() && uv.is_finite() && vv.is_finite() {
            h_out[m] = hv;
            u_out[m] = uv;
            v_out[m] = vv;
            m += 1;
        }
    }
    m
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn filter_finite_grid_col(
    nlev: usize,
    col_c: usize,
    col_f: usize,
    ncols: usize,
    height: PressureGrid<'_>,
    u: GridInput3D<'_>,
    v: GridInput3D<'_>,
    h_out: &mut [f64],
    u_out: &mut [f64],
    v_out: &mut [f64],
) -> usize {
    if let (PressureGrid::Fortran(hs), GridInput3D::Fortran(us), GridInput3D::Fortran(vs)) =
        (height, u, v)
    {
        let start = col_f * nlev;
        let end = start + nlev;
        return filter_finite_slices(
            &hs[start..end],
            &us[start..end],
            &vs[start..end],
            h_out,
            u_out,
            v_out,
        );
    }

    let f_base = col_f * nlev;
    let mut m = 0usize;
    for k in 0..nlev {
        let hv = match height {
            PressureGrid::Shared1D(s) => s[k],
            PressureGrid::Fortran(s) => s[f_base + k],
            PressureGrid::COrder(s) => s[k * ncols + col_c],
        };
        let uv = match u {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
        let vv = match v {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
        };
        if hv.is_finite() && uv.is_finite() && vv.is_finite() {
            h_out[m] = hv;
            u_out[m] = uv;
            v_out[m] = vv;
            m += 1;
        }
    }
    m
}

/// Precomputed layer interpolation schedule when `height` is shared across all grid columns.
enum LaySample {
    Nan,
    Exact(usize),
    Interp(usize, usize, f64),
}

struct SharedHeightPlan {
    nlev: usize,
    samples: Vec<LaySample>,
    dense: Option<Vec<(usize, usize, f64)>>,
}

fn detect_shared_height_plan(
    nlev: usize,
    ncols: usize,
    height: PressureGrid<'_>,
    params: &SrhParams,
) -> Option<SharedHeightPlan> {
    if nlev < 2 || ncols == 0 {
        return None;
    }
    let mut h0 = vec![0.0; nlev];
    match height {
        PressureGrid::Shared1D(s) => h0.copy_from_slice(s),
        PressureGrid::Fortran(s) => h0.copy_from_slice(&s[..nlev]),
        PressureGrid::COrder(s) => {
            for k in 0..nlev {
                h0[k] = s[k * ncols];
            }
        }
    }
    if !h0.iter().all(|&v| v.is_finite()) {
        return None;
    }
    match height {
        PressureGrid::Shared1D(_) => {}
        PressureGrid::Fortran(s) => {
            if ncols > 1 && s[nlev..2 * nlev] != *h0 {
                return None;
            }
            let mid = (ncols / 2) * nlev;
            if ncols > 2 && s[mid..mid + nlev] != *h0 {
                return None;
            }
            if !s.chunks_exact(nlev).all(|col| col == h0.as_slice()) {
                return None;
            }
        }
        PressureGrid::COrder(s) => {
            if ncols > 1 {
                for (k, &v0) in h0.iter().enumerate() {
                    if s[k * ncols + 1] != v0 {
                        return None;
                    }
                }
            }
            for (k, &target) in h0.iter().enumerate() {
                if !s[k * ncols..(k + 1) * ncols].iter().all(|&v| v == target) {
                    return None;
                }
            }
        }
    }

    let hmin = h0.iter().copied().fold(f64::INFINITY, f64::min);
    let mut h_agl: Vec<(f64, usize)> = h0
        .iter()
        .enumerate()
        .map(|(idx, &hv)| (hv - hmin, idx))
        .collect();
    // Insertion sort preserves relative order of ties, matching `sort3`.
    for i in 1..nlev {
        let item = h_agl[i];
        let mut j = i;
        while j > 0 && h_agl[j - 1].0 > item.0 {
            h_agl[j] = h_agl[j - 1];
            j -= 1;
        }
        h_agl[j] = item;
    }

    let h_sorted: Vec<f64> = h_agl.iter().map(|x| x.0).collect();
    let perm: Vec<usize> = h_agl.iter().map(|x| x.1).collect();

    let top_m = params.bottom_m + params.depth_m;
    let mut h_lay = Vec::with_capacity(nlev + 2);
    for &hv in &h_sorted {
        if hv >= params.bottom_m && hv <= top_m {
            h_lay.push(hv);
        }
    }
    let has_bottom = h_lay.contains(&params.bottom_m);
    let has_top = h_lay.contains(&top_m);
    if !has_bottom {
        let pos = h_lay
            .iter()
            .position(|&hz| hz > params.bottom_m)
            .unwrap_or(h_lay.len());
        h_lay.insert(pos, params.bottom_m);
    }
    if !has_top {
        let pos = h_lay
            .iter()
            .position(|&hz| hz > top_m)
            .unwrap_or(h_lay.len());
        h_lay.insert(pos, top_m);
    }

    let mut samples = Vec::with_capacity(h_lay.len());
    for &z in &h_lay {
        if z < h_sorted[0] || z > h_sorted[nlev - 1] {
            samples.push(LaySample::Nan);
        } else if z == h_sorted[0] {
            samples.push(LaySample::Exact(perm[0]));
        } else {
            let mut chosen = LaySample::Nan;
            for i in 0..nlev - 1 {
                if h_sorted[i] <= z && z <= h_sorted[i + 1] {
                    if (h_sorted[i + 1] - h_sorted[i]).abs() < 1.0e-12 {
                        chosen = LaySample::Exact(perm[i]);
                    } else {
                        let w = (z - h_sorted[i]) / (h_sorted[i + 1] - h_sorted[i]);
                        chosen = LaySample::Interp(perm[i], perm[i + 1], w);
                    }
                    break;
                }
            }
            samples.push(chosen);
        }
    }

    let has_nan = samples.iter().any(|s| matches!(s, LaySample::Nan));
    let dense = if has_nan {
        None
    } else {
        Some(
            samples
                .iter()
                .map(|s| match *s {
                    LaySample::Exact(idx) => (idx, idx, 0.0),
                    LaySample::Interp(i0, i1, w) => (i0, i1, w),
                    LaySample::Nan => unreachable!(),
                })
                .collect(),
        )
    };

    Some(SharedHeightPlan {
        nlev,
        samples,
        dense,
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_shared_batch8_dense(
    nlev: usize,
    dense: &[(usize, usize, f64)],
    params: &SrhParams,
    is_c_input: bool,
    ncols: usize,
    base_col: usize,
    u_slice: &[f64],
    v_slice: &[f64],
    u_lanes: &mut [[f64; 8]],
    v_lanes: &mut [[f64; 8]],
) -> Option<[SrhResult; 8]> {
    if dense.len() < 2 {
        return Some([SrhResult::default(); 8]);
    }
    let mut all_finite = true;
    if is_c_input {
        for k in 0..nlev {
            let off = k * ncols + base_col;
            let us = &u_slice[off..off + 8];
            let vs = &v_slice[off..off + 8];
            for l in 0..8 {
                let uv = us[l];
                let vv = vs[l];
                u_lanes[k][l] = uv;
                v_lanes[k][l] = vv;
                all_finite &= uv.is_finite() & vv.is_finite();
            }
        }
    } else {
        for l in 0..8 {
            let off = (base_col + l) * nlev;
            let us = &u_slice[off..off + nlev];
            let vs = &v_slice[off..off + nlev];
            for k in 0..nlev {
                let uv = us[k];
                let vv = vs[k];
                u_lanes[k][l] = uv;
                v_lanes[k][l] = vv;
                all_finite &= uv.is_finite() & vv.is_finite();
            }
        }
    }
    if !all_finite {
        return None;
    }

    let su = params.storm_u_ms;
    let sv = params.storm_v_ms;
    let (i0, i1, w0) = dense[0];
    let mut prev_u = [0.0; 8];
    let mut prev_v = [0.0; 8];
    for l in 0..8 {
        let u0 = u_lanes[i0][l];
        let v0 = v_lanes[i0][l];
        prev_u[l] = (u0 + w0 * (u_lanes[i1][l] - u0)) - su;
        prev_v[l] = (v0 + w0 * (v_lanes[i1][l] - v0)) - sv;
    }

    let mut pos = [0.0_f64; 8];
    let mut neg = [0.0_f64; 8];
    let mut tot = [0.0_f64; 8];
    for &(ia, ib, w) in &dense[1..] {
        for l in 0..8 {
            let ua = u_lanes[ia][l];
            let va = v_lanes[ia][l];
            let cur_u = (ua + w * (u_lanes[ib][l] - ua)) - su;
            let cur_v = (va + w * (v_lanes[ib][l] - va)) - sv;
            let ur = cur_u * prev_v[l] - prev_u[l] * cur_v;
            if ur > 0.0 {
                pos[l] += ur;
            } else if ur < 0.0 {
                neg[l] += ur;
            }
            tot[l] += ur;
            prev_u[l] = cur_u;
            prev_v[l] = cur_v;
        }
    }

    let mut out = [SrhResult::default(); 8];
    for l in 0..8 {
        out[l] = SrhResult {
            pos: pos[l],
            neg: neg[l],
            total: tot[l],
        };
    }
    Some(out)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_shared_col(
    plan: &SharedHeightPlan,
    params: &SrhParams,
    is_c_input: bool,
    ncols: usize,
    col: usize,
    u_slice: &[f64],
    v_slice: &[f64],
) -> Option<SrhResult> {
    let nlev = plan.nlev;
    if is_c_input {
        for k in 0..nlev {
            let off = k * ncols + col;
            if !u_slice[off].is_finite() || !v_slice[off].is_finite() {
                return None;
            }
        }
    } else {
        let base = col * nlev;
        for k in 0..nlev {
            if !u_slice[base + k].is_finite() || !v_slice[base + k].is_finite() {
                return None;
            }
        }
    }

    let get_uv = |idx: usize| -> (f64, f64) {
        if is_c_input {
            let off = idx * ncols + col;
            (u_slice[off], v_slice[off])
        } else {
            let off = col * nlev + idx;
            (u_slice[off], v_slice[off])
        }
    };

    let sample_uv = |s: &LaySample| -> (f64, f64) {
        match *s {
            LaySample::Nan => (f64::NAN, f64::NAN),
            LaySample::Exact(idx) => {
                let (u, v) = get_uv(idx);
                (u - params.storm_u_ms, v - params.storm_v_ms)
            }
            LaySample::Interp(i0, i1, w) => {
                let (u0, v0) = get_uv(i0);
                let (u1, v1) = get_uv(i1);
                (
                    (u0 + w * (u1 - u0)) - params.storm_u_ms,
                    (v0 + w * (v1 - v0)) - params.storm_v_ms,
                )
            }
        }
    };

    if plan.samples.len() < 2 {
        return Some(SrhResult::default());
    }
    let (mut prev_u, mut prev_v) = sample_uv(&plan.samples[0]);
    let mut srh_pos = 0.0_f64;
    let mut srh_neg = 0.0_f64;
    let mut srh_total = 0.0_f64;
    for s in &plan.samples[1..] {
        let (cur_u, cur_v) = sample_uv(s);
        let ur = cur_u * prev_v - prev_u * cur_v;
        if ur.is_finite() {
            if ur > 0.0 {
                srh_pos += ur;
            } else if ur < 0.0 {
                srh_neg += ur;
            }
            srh_total += ur;
        }
        prev_u = cur_u;
        prev_v = cur_v;
    }

    Some(SrhResult {
        pos: srh_pos,
        neg: srh_neg,
        total: srh_total,
    })
}

/// Compute positive, negative, and total Storm-Relative Helicity (`m^2 s^-2`) for a single vertical profile.
pub fn srh_profile(
    height_m: &[f64],
    u_ms: &[f64],
    v_ms: &[f64],
    depth_m: f64,
    bottom_m: f64,
    storm_u_ms: f64,
    storm_v_ms: f64,
) -> Result<SrhResult, String> {
    let nlev = height_m.len();
    if u_ms.len() != nlev || v_ms.len() != nlev {
        return Err("height, u, and v must share a length".to_string());
    }
    if nlev < 2 {
        return Ok(SrhResult::default());
    }
    let params = SrhParams {
        depth_m,
        bottom_m,
        storm_u_ms,
        storm_v_ms,
    };

    if nlev <= STACK_LEVELS {
        let mut h = [0.0; STACK_LEVELS];
        let mut u = [0.0; STACK_LEVELS];
        let mut v = [0.0; STACK_LEVELS];
        let mut h_lay = [0.0; STACK_LAY_LEVELS];
        let mut u_lay = [0.0; STACK_LAY_LEVELS];
        let mut v_lay = [0.0; STACK_LAY_LEVELS];
        let m = filter_finite_slices(
            height_m,
            u_ms,
            v_ms,
            &mut h[..nlev],
            &mut u[..nlev],
            &mut v[..nlev],
        );
        Ok(srh_from_clean(
            &mut h[..m],
            &mut u[..m],
            &mut v[..m],
            &mut h_lay[..2 * m + 2],
            &mut u_lay[..2 * m + 2],
            &mut v_lay[..2 * m + 2],
            &params,
        ))
    } else {
        let mut h = vec![0.0; nlev];
        let mut u = vec![0.0; nlev];
        let mut v = vec![0.0; nlev];
        let lay_cap = 2 * nlev + 2;
        let mut h_lay = vec![0.0; lay_cap];
        let mut u_lay = vec![0.0; lay_cap];
        let mut v_lay = vec![0.0; lay_cap];
        let m = filter_finite_slices(height_m, u_ms, v_ms, &mut h, &mut u, &mut v);
        Ok(srh_from_clean(
            &mut h[..m],
            &mut u[..m],
            &mut v[..m],
            &mut h_lay[..2 * m + 2],
            &mut u_lay[..2 * m + 2],
            &mut v_lay[..2 * m + 2],
            &params,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn srh_grid_impl(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    h_grid: PressureGrid<'_>,
    u: GridInput3D<'_>,
    v: GridInput3D<'_>,
    params: &SrhParams,
    out_order: OutputOrder,
    pos_out: &mut [MaybeUninit<f64>],
    neg_out: &mut [MaybeUninit<f64>],
    tot_out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let ncols = validate_3d_shapes(nlev, nlat, nlon, h_grid, u, v)?;
    if pos_out.len() != ncols || neg_out.len() != ncols || tot_out.len() != ncols {
        return Err("output buffers must have length nlat * nlon".to_string());
    }
    if ncols == 0 {
        return Ok(());
    }
    if nlev < 2 {
        for slot in pos_out.iter_mut() {
            slot.write(0.0);
        }
        for slot in neg_out.iter_mut() {
            slot.write(0.0);
        }
        for slot in tot_out.iter_mut() {
            slot.write(0.0);
        }
        return Ok(());
    }

    let pos_ptr = SyncPtr(pos_out.as_mut_ptr() as *mut f64);
    let neg_ptr = SyncPtr(neg_out.as_mut_ptr() as *mut f64);
    let tot_ptr = SyncPtr(tot_out.as_mut_ptr() as *mut f64);

    if let Some(plan) = detect_shared_height_plan(nlev, ncols, h_grid, params) {
        let matching = match (u, v) {
            (GridInput3D::Fortran(us), GridInput3D::Fortran(vs)) => Some((false, us, vs)),
            (GridInput3D::COrder(us), GridInput3D::COrder(vs)) => Some((true, us, vs)),
            _ => None,
        };
        if let Some((is_c_input, us, vs)) = matching {
            let same_order = is_c_input == (out_order == OutputOrder::COrder);
            let run_range = |start: usize, end: usize| {
                let mut h_buf = [0.0; STACK_LEVELS];
                let mut u_buf = [0.0; STACK_LEVELS];
                let mut v_buf = [0.0; STACK_LEVELS];
                let mut h_lay = [0.0; STACK_LAY_LEVELS];
                let mut u_lay = [0.0; STACK_LAY_LEVELS];
                let mut v_lay = [0.0; STACK_LAY_LEVELS];
                let mut u_lanes_stack = [[0.0_f64; 8]; STACK_LEVELS];
                let mut v_lanes_stack = [[0.0_f64; 8]; STACK_LEVELS];
                let mut lanes_heap = if nlev > STACK_LEVELS {
                    Some((vec![[0.0_f64; 8]; nlev], vec![[0.0_f64; 8]; nlev]))
                } else {
                    None
                };
                let (u_lanes, v_lanes) = if let Some((ul, vl)) = lanes_heap.as_mut() {
                    (ul.as_mut_slice(), vl.as_mut_slice())
                } else {
                    (&mut u_lanes_stack[..nlev], &mut v_lanes_stack[..nlev])
                };
                let mut heap_bufs = if nlev > STACK_LEVELS {
                    let lay_cap = 2 * nlev + 2;
                    Some((
                        vec![0.0; nlev],
                        vec![0.0; nlev],
                        vec![0.0; nlev],
                        vec![0.0; lay_cap],
                        vec![0.0; lay_cap],
                        vec![0.0; lay_cap],
                    ))
                } else {
                    None
                };

                let mut col = start;
                if let Some(ref dense) = plan.dense {
                    while col + 8 <= end {
                        if let Some(res8) = eval_shared_batch8_dense(
                            nlev, dense, params, is_c_input, ncols, col, us, vs, u_lanes, v_lanes,
                        ) {
                            for (l, res) in res8.iter().enumerate() {
                                let c = col + l;
                                let out_idx = if same_order {
                                    c
                                } else if is_c_input {
                                    c_to_f_col(c, nlat, nlon)
                                } else {
                                    grid_col_indices(c, nlat, nlon)
                                };
                                // SAFETY: `out_idx` is unique to `c` and `< ncols`.
                                unsafe {
                                    pos_ptr.write_at(out_idx, res.pos);
                                    neg_ptr.write_at(out_idx, res.neg);
                                    tot_ptr.write_at(out_idx, res.total);
                                }
                            }
                            col += 8;
                            continue;
                        }
                        break;
                    }
                }

                while col < end {
                    let res = if let Some(r) =
                        eval_shared_col(&plan, params, is_c_input, ncols, col, us, vs)
                    {
                        r
                    } else {
                        let col_f = if is_c_input {
                            c_to_f_col(col, nlat, nlon)
                        } else {
                            col
                        };
                        let col_c = if is_c_input {
                            col
                        } else {
                            grid_col_indices(col, nlat, nlon)
                        };
                        if let Some((hb, ub, vb, hl, ul, vl)) = heap_bufs.as_mut() {
                            let m = filter_finite_grid_col(
                                nlev, col_c, col_f, ncols, h_grid, u, v, hb, ub, vb,
                            );
                            srh_from_clean(
                                &mut hb[..m],
                                &mut ub[..m],
                                &mut vb[..m],
                                &mut hl[..2 * m + 2],
                                &mut ul[..2 * m + 2],
                                &mut vl[..2 * m + 2],
                                params,
                            )
                        } else {
                            let m = filter_finite_grid_col(
                                nlev,
                                col_c,
                                col_f,
                                ncols,
                                h_grid,
                                u,
                                v,
                                &mut h_buf[..nlev],
                                &mut u_buf[..nlev],
                                &mut v_buf[..nlev],
                            );
                            srh_from_clean(
                                &mut h_buf[..m],
                                &mut u_buf[..m],
                                &mut v_buf[..m],
                                &mut h_lay[..2 * m + 2],
                                &mut u_lay[..2 * m + 2],
                                &mut v_lay[..2 * m + 2],
                                params,
                            )
                        }
                    };
                    let out_idx = if same_order {
                        col
                    } else if is_c_input {
                        c_to_f_col(col, nlat, nlon)
                    } else {
                        grid_col_indices(col, nlat, nlon)
                    };
                    // SAFETY: `out_idx` is unique to `col` and `< ncols`.
                    unsafe {
                        pos_ptr.write_at(out_idx, res.pos);
                        neg_ptr.write_at(out_idx, res.neg);
                        tot_ptr.write_at(out_idx, res.total);
                    }
                    col += 1;
                }
            };

            // Shared-height SRH is lightweight (~20 FLOPs/col); avoid Rayon spawn overhead below 32k cols.
            if ncols >= 32_768 {
                let chunk_cols = adaptive_chunk_cols(ncols);
                let nchunks = ncols.div_ceil(chunk_cols);
                (0..nchunks).into_par_iter().for_each(|chunk_idx| {
                    let start = chunk_idx * chunk_cols;
                    let end = (start + chunk_cols).min(ncols);
                    run_range(start, end);
                });
            } else {
                run_range(0, ncols);
            }
            return Ok(());
        }
    }

    let work_elems = nlev.saturating_mul(ncols);
    let write_col = |col_f: usize, res: SrhResult| {
        let idx = if out_order == OutputOrder::Fortran {
            col_f
        } else {
            grid_col_indices(col_f, nlat, nlon)
        };
        // SAFETY: `idx` is unique to `col_f` and `< ncols`.
        unsafe {
            pos_ptr.write_at(idx, res.pos);
            neg_ptr.write_at(idx, res.neg);
            tot_ptr.write_at(idx, res.total);
        }
    };

    if work_elems >= PAR_WORK_THRESHOLD {
        let chunk_cols = adaptive_chunk_cols(ncols);
        let nchunks = ncols.div_ceil(chunk_cols);
        if nlev <= STACK_LEVELS {
            (0..nchunks).into_par_iter().for_each(|chunk_idx| {
                let mut h_buf = [0.0; STACK_LEVELS];
                let mut u_buf = [0.0; STACK_LEVELS];
                let mut v_buf = [0.0; STACK_LEVELS];
                let mut h_lay = [0.0; STACK_LAY_LEVELS];
                let mut u_lay = [0.0; STACK_LAY_LEVELS];
                let mut v_lay = [0.0; STACK_LAY_LEVELS];
                let start = chunk_idx * chunk_cols;
                let end = (start + chunk_cols).min(ncols);
                for col_f in start..end {
                    let col_c = grid_col_indices(col_f, nlat, nlon);
                    let m = filter_finite_grid_col(
                        nlev,
                        col_c,
                        col_f,
                        ncols,
                        h_grid,
                        u,
                        v,
                        &mut h_buf[..nlev],
                        &mut u_buf[..nlev],
                        &mut v_buf[..nlev],
                    );
                    let res = srh_from_clean(
                        &mut h_buf[..m],
                        &mut u_buf[..m],
                        &mut v_buf[..m],
                        &mut h_lay[..2 * m + 2],
                        &mut u_lay[..2 * m + 2],
                        &mut v_lay[..2 * m + 2],
                        params,
                    );
                    write_col(col_f, res);
                }
            });
        } else {
            let lay_cap = 2 * nlev + 2;
            (0..nchunks).into_par_iter().for_each_init(
                || {
                    (
                        vec![0.0; nlev],
                        vec![0.0; nlev],
                        vec![0.0; nlev],
                        vec![0.0; lay_cap],
                        vec![0.0; lay_cap],
                        vec![0.0; lay_cap],
                    )
                },
                |(h_buf, u_buf, v_buf, h_lay, u_lay, v_lay), chunk_idx| {
                    let start = chunk_idx * chunk_cols;
                    let end = (start + chunk_cols).min(ncols);
                    for col_f in start..end {
                        let col_c = grid_col_indices(col_f, nlat, nlon);
                        let m = filter_finite_grid_col(
                            nlev, col_c, col_f, ncols, h_grid, u, v, h_buf, u_buf, v_buf,
                        );
                        let res = srh_from_clean(
                            &mut h_buf[..m],
                            &mut u_buf[..m],
                            &mut v_buf[..m],
                            &mut h_lay[..2 * m + 2],
                            &mut u_lay[..2 * m + 2],
                            &mut v_lay[..2 * m + 2],
                            params,
                        );
                        write_col(col_f, res);
                    }
                },
            );
        }
    } else if nlev <= STACK_LEVELS {
        let mut h_buf = [0.0; STACK_LEVELS];
        let mut u_buf = [0.0; STACK_LEVELS];
        let mut v_buf = [0.0; STACK_LEVELS];
        let mut h_lay = [0.0; STACK_LAY_LEVELS];
        let mut u_lay = [0.0; STACK_LAY_LEVELS];
        let mut v_lay = [0.0; STACK_LAY_LEVELS];
        for col_f in 0..ncols {
            let col_c = grid_col_indices(col_f, nlat, nlon);
            let m = filter_finite_grid_col(
                nlev,
                col_c,
                col_f,
                ncols,
                h_grid,
                u,
                v,
                &mut h_buf[..nlev],
                &mut u_buf[..nlev],
                &mut v_buf[..nlev],
            );
            let res = srh_from_clean(
                &mut h_buf[..m],
                &mut u_buf[..m],
                &mut v_buf[..m],
                &mut h_lay[..2 * m + 2],
                &mut u_lay[..2 * m + 2],
                &mut v_lay[..2 * m + 2],
                params,
            );
            write_col(col_f, res);
        }
    } else {
        let lay_cap = 2 * nlev + 2;
        let mut h_buf = vec![0.0; nlev];
        let mut u_buf = vec![0.0; nlev];
        let mut v_buf = vec![0.0; nlev];
        let mut h_lay = vec![0.0; lay_cap];
        let mut u_lay = vec![0.0; lay_cap];
        let mut v_lay = vec![0.0; lay_cap];
        for col_f in 0..ncols {
            let col_c = grid_col_indices(col_f, nlat, nlon);
            let m = filter_finite_grid_col(
                nlev, col_c, col_f, ncols, h_grid, u, v, &mut h_buf, &mut u_buf, &mut v_buf,
            );
            let res = srh_from_clean(
                &mut h_buf[..m],
                &mut u_buf[..m],
                &mut v_buf[..m],
                &mut h_lay[..2 * m + 2],
                &mut u_lay[..2 * m + 2],
                &mut v_lay[..2 * m + 2],
                params,
            );
            write_col(col_f, res);
        }
    }

    Ok(())
}

/// Compute positive, negative, and total Storm-Relative Helicity for a 3D `(nlev, nlat, nlon)` grid
/// directly into pre-allocated Fortran-order `(nlat, nlon)` uninitialized output buffers.
#[allow(clippy::too_many_arguments)]
pub fn srh_grid_into_uninit(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    height: GridInput3D<'_>,
    u: GridInput3D<'_>,
    v: GridInput3D<'_>,
    depth_m: f64,
    bottom_m: f64,
    storm_u_ms: f64,
    storm_v_ms: f64,
    pos_out: &mut [MaybeUninit<f64>],
    neg_out: &mut [MaybeUninit<f64>],
    tot_out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let params = SrhParams {
        depth_m,
        bottom_m,
        storm_u_ms,
        storm_v_ms,
    };
    srh_grid_impl(
        nlev,
        nlat,
        nlon,
        height.into(),
        u,
        v,
        &params,
        OutputOrder::Fortran,
        pos_out,
        neg_out,
        tot_out,
    )
}

/// Compute SRH grid with optional 1D shared height and C/Fortran output order.
#[allow(clippy::too_many_arguments)]
pub fn srh_grid_with_order(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    height_1d: Option<&[f64]>,
    height: GridInput3D<'_>,
    u: GridInput3D<'_>,
    v: GridInput3D<'_>,
    depth_m: f64,
    bottom_m: f64,
    storm_u_ms: f64,
    storm_v_ms: f64,
    c_order_out: bool,
    pos_out: &mut [MaybeUninit<f64>],
    neg_out: &mut [MaybeUninit<f64>],
    tot_out: &mut [MaybeUninit<f64>],
) -> Result<(), String> {
    let h = match height_1d {
        Some(s) => PressureGrid::Shared1D(s),
        None => height.into(),
    };
    let params = SrhParams {
        depth_m,
        bottom_m,
        storm_u_ms,
        storm_v_ms,
    };
    let out_order = if c_order_out {
        OutputOrder::COrder
    } else {
        OutputOrder::Fortran
    };
    srh_grid_impl(
        nlev, nlat, nlon, h, u, v, &params, out_order, pos_out, neg_out, tot_out,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_profile() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let height = vec![250.0, 700.0, 1500.0, 3100.0, 5720.0, 7120.0];
        let wdir_deg = [165.0_f64, 180.0, 190.0, 210.0, 220.0, 250.0];
        let speed_knots = [5.0_f64, 15.0, 20.0, 30.0, 50.0, 60.0];
        let mut u = Vec::with_capacity(height.len());
        let mut v = Vec::with_capacity(height.len());
        for (&wd, &spd) in wdir_deg.iter().zip(speed_knots.iter()) {
            let rad = wd.to_radians();
            let spd_ms = spd * 0.5144444444444445;
            u.push(-spd_ms * rad.sin());
            v.push(-spd_ms * rad.cos());
        }
        (height, u, v)
    }

    #[test]
    fn srh_metpy_reference_and_nan() {
        let (h, u, v) = sample_profile();
        let res = srh_profile(&h, &u, &v, 1000.0, 0.0, 7.0, 7.0).unwrap();
        assert!((res.pos - 49.6086162).abs() / 49.6086162 < 1e-9);
        assert!(res.neg.abs() < 1e-12);
        assert!((res.total - 49.6086162).abs() / 49.6086162 < 1e-9);

        let mut h2 = h;
        let mut u2 = u;
        let mut v2 = v;
        h2[2] = f64::NAN;
        u2[2] = f64::NAN;
        v2[2] = f64::NAN;
        let res_nan = srh_profile(&h2, &u2, &v2, 1000.0, 0.0, 7.0, 7.0).unwrap();
        assert!(res_nan.pos.is_finite() && res_nan.neg.is_finite() && res_nan.total.is_finite());
    }

    #[test]
    fn srh_grid_fortran_corder_and_heap_scratch() {
        let (h, u, v) = sample_profile();
        let nlev = h.len();
        let nlat = 64usize;
        let nlon = 64usize; // 6 * 4096 = 24576 >= PAR_WORK_THRESHOLD
        let ncols = nlat * nlon;

        let mut h_f = Vec::with_capacity(nlev * ncols);
        let mut u_f = Vec::with_capacity(nlev * ncols);
        let mut v_f = Vec::with_capacity(nlev * ncols);
        for _ in 0..ncols {
            h_f.extend_from_slice(&h);
            u_f.extend_from_slice(&u);
            v_f.extend_from_slice(&v);
        }

        let mut h_c = vec![0.0; nlev * ncols];
        let mut u_c = vec![0.0; nlev * ncols];
        let mut v_c = vec![0.0; nlev * ncols];
        for k in 0..nlev {
            for col in 0..ncols {
                h_c[k * ncols + col] = h[k];
                u_c[k * ncols + col] = u[k];
                v_c[k * ncols + col] = v[k];
            }
        }

        let expected = srh_profile(&h, &u, &v, 1000.0, 0.0, 7.0, 7.0).unwrap();

        let mut pos_f = vec![MaybeUninit::<f64>::uninit(); ncols];
        let mut neg_f = vec![MaybeUninit::<f64>::uninit(); ncols];
        let mut tot_f = vec![MaybeUninit::<f64>::uninit(); ncols];
        srh_grid_into_uninit(
            nlev,
            nlat,
            nlon,
            GridInput3D::Fortran(&h_f),
            GridInput3D::Fortran(&u_f),
            GridInput3D::Fortran(&v_f),
            1000.0,
            0.0,
            7.0,
            7.0,
            &mut pos_f,
            &mut neg_f,
            &mut tot_f,
        )
        .unwrap();

        let mut pos_c = vec![MaybeUninit::<f64>::uninit(); ncols];
        let mut neg_c = vec![MaybeUninit::<f64>::uninit(); ncols];
        let mut tot_c = vec![MaybeUninit::<f64>::uninit(); ncols];
        srh_grid_into_uninit(
            nlev,
            nlat,
            nlon,
            GridInput3D::COrder(&h_c),
            GridInput3D::COrder(&u_c),
            GridInput3D::COrder(&v_c),
            1000.0,
            0.0,
            7.0,
            7.0,
            &mut pos_c,
            &mut neg_c,
            &mut tot_c,
        )
        .unwrap();

        for idx in 0..ncols {
            // SAFETY: `srh_grid_into_uninit` initialized all `ncols` entries in both buffers.
            let (pf, pc) = unsafe { (pos_f[idx].assume_init(), pos_c[idx].assume_init()) };
            assert!((pf - expected.pos).abs() < 1e-12);
            assert!((pc - expected.pos).abs() < 1e-12);
        }

        // Exercise > 256 levels heap scratch path
        let n_hi = 270usize;
        let h_hi: Vec<f64> = (0..n_hi).map(|k| (k as f64) * 30.0).collect();
        let u_hi: Vec<f64> = (0..n_hi).map(|k| (k as f64) * 0.05).collect();
        let v_hi: Vec<f64> = (0..n_hi).map(|k| (k as f64) * 0.03 + 1.0).collect();
        let res_hi = srh_profile(&h_hi, &u_hi, &v_hi, 3000.0, 0.0, 2.0, 1.0).unwrap();
        assert!(res_hi.total.is_finite());
    }
}
