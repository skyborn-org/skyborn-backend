//! Exact Dawson `gridfill` 5-point SOR solver accelerated with span-compressed
//! branchless sweeps and optional `rayon` batch parallelism.

use rayon::prelude::*;
use skyborn_core::{BackendFloat, PAR_WORK_THRESHOLD};

use crate::{initialize_ring_values, InitMode};

/// Parameters controlling Dawson's 5-point Poisson SOR relaxation.
#[derive(Clone, Copy, Debug)]
pub struct DawsonOptions {
    pub relaxc: f64,
    pub tolerance: f64,
    pub itermax: u32,
    pub cyclic: bool,
    pub init_mode: InitMode,
}

impl Default for DawsonOptions {
    fn default() -> Self {
        Self {
            relaxc: 0.6,
            tolerance: 1e-4,
            itermax: 500,
            cyclic: true,
            init_mode: InitMode::ZonalMean,
        }
    }
}

/// Precomputed per-row missing runs inside `1..nlon-1` plus explicit edge flags.
struct RowSchedule {
    im1: usize,
    i: usize,
    ip1: usize,
    left_edge: bool,
    right_edge: bool,
    span_start: usize,
    span_end: usize,
}

/// Build the exact missing-cell sweep schedule and return total missing count.
fn build_row_schedules(
    mask: &[i32],
    nlat: usize,
    nlon: usize,
    rows: &mut Vec<RowSchedule>,
    spans: &mut Vec<(usize, usize)>,
) -> usize {
    rows.clear();
    spans.clear();
    let mut missing = 0usize;

    for i in 0..nlat {
        let im1 = if i == 0 { 1 } else { i - 1 };
        let ip1 = if i + 1 == nlat { nlat - 2 } else { i + 1 };
        let mrow = &mask[i * nlon..(i + 1) * nlon];

        let left_edge = mrow[0] != 0;
        let right_edge = mrow[nlon - 1] != 0;
        if left_edge {
            missing += 1;
        }
        if right_edge {
            missing += 1;
        }

        let span_start = spans.len();
        let mut j = 1usize;
        let last_inner = nlon - 1;
        while j < last_inner {
            if mrow[j] != 0 {
                let s = j;
                while j < last_inner && mrow[j] != 0 {
                    j += 1;
                }
                missing += j - s;
                spans.push((s, j));
            } else {
                j += 1;
            }
        }
        let span_end = spans.len();

        if left_edge || right_edge || span_start < span_end {
            rows.push(RowSchedule {
                im1,
                i,
                ip1,
                left_edge,
                right_edge,
                span_start,
                span_end,
            });
        }
    }

    missing
}

/// Run Dawson 5-point SOR in-place on one contiguous `(nlat, nlon)` `f64` grid and matching mask.
///
/// Visits missing cells in the exact `(i, j)` lexicographical sweep order of Dawson's `_gridfill.pyx`
/// and applies identical boundary & initialization semantics.
pub fn poisson_fill_slice_inplace(
    grid: &mut [f64],
    mask: &[i32],
    nlat: usize,
    nlon: usize,
    opts: &DawsonOptions,
) -> Result<(u32, f64), String> {
    let fallback = match opts.init_mode {
        InitMode::Constant(v) => v,
        InitMode::ZonalMean | InitMode::ZonalLinear => 0.0,
    };
    poisson_fill_slice_inplace_with_const(grid, mask, nlat, nlon, opts, fallback)
}

/// Fill a 3D `(nlat, nlon, ngrid)` gridfill batch given arbitrary array strides (in element units),
/// matching `skybornbackend.gridfill._gridfill.poisson_fill_grids` bit-for-bit in `numiter`,
/// `resmax`, and filled values.
pub fn poisson_fill_grids_strided(
    grids: &mut [f64],
    g_strides: [isize; 3],
    masks: &[i32],
    m_strides: [isize; 3],
    shape: [usize; 3],
    opts: &DawsonOptions,
    constant_fallback: f64,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    let [nlat, nlon, ngrid] = shape;
    if nlat < 3 || nlon < 3 {
        return Err(format!(
            "The x and y directions must have at least 3 points, got x: {nlon} and y: {nlat}"
        ));
    }
    if ngrid == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    // Check fast zero-copy single-grid C-order path.
    if ngrid == 1
        && g_strides[1] == g_strides[2].abs().max(1)
        && g_strides[0] == (nlon as isize) * g_strides[1]
        && m_strides[0] == (nlon as isize) * m_strides[1]
        && g_strides[1] == 1
        && m_strides[1] == 1
        && grids.len() >= nlat * nlon
        && masks.len() >= nlat * nlon
    {
        let (it, res) = poisson_fill_slice_inplace_with_const(
            &mut grids[..nlat * nlon],
            &masks[..nlat * nlon],
            nlat,
            nlon,
            opts,
            constant_fallback,
        )?;
        return Ok((vec![it], vec![res]));
    }

    // Pack each grid `(i, j, k)` into a contiguous `(nlat, nlon)` workspace, solve in parallel across `k`,
    // then scatter updated missing entries back. We store the strided address as `usize` only if disjoint:
    // here we pack upfront and scatter sequentially so there is zero `unsafe`.
    let plane = nlat * nlon;
    let mut packed_grids = vec![0.0_f64; ngrid * plane];
    let mut packed_masks = vec![0_i32; ngrid * plane];
    for k in 0..ngrid {
        let g_base = (k as isize) * g_strides[2];
        let m_base = (k as isize) * m_strides[2];
        let dst_g = &mut packed_grids[k * plane..(k + 1) * plane];
        let dst_m = &mut packed_masks[k * plane..(k + 1) * plane];
        for i in 0..nlat {
            let gi = g_base + (i as isize) * g_strides[0];
            let mi = m_base + (i as isize) * m_strides[0];
            for j in 0..nlon {
                let g_idx = (gi + (j as isize) * g_strides[1]) as usize;
                let m_idx = (mi + (j as isize) * m_strides[1]) as usize;
                dst_g[i * nlon + j] = grids[g_idx];
                dst_m[i * nlon + j] = masks[m_idx];
            }
        }
    }

    let mut numiter = vec![0_u32; ngrid];
    let mut resmax = vec![0.0_f64; ngrid];
    let par = ngrid >= 2 && ngrid * plane >= PAR_WORK_THRESHOLD;

    if par {
        packed_grids
            .par_chunks_mut(plane)
            .zip(packed_masks.par_chunks(plane))
            .zip(numiter.par_iter_mut())
            .zip(resmax.par_iter_mut())
            .for_each(|(((g, m), ni), rm)| {
                let (it, rs) = poisson_fill_slice_inplace_with_const(
                    g,
                    m,
                    nlat,
                    nlon,
                    opts,
                    constant_fallback,
                )
                .expect("validated shape");
                *ni = it;
                *rm = rs;
            });
    } else {
        for k in 0..ngrid {
            let g = &mut packed_grids[k * plane..(k + 1) * plane];
            let m = &packed_masks[k * plane..(k + 1) * plane];
            let (it, rs) = poisson_fill_slice_inplace_with_const(
                g,
                m,
                nlat,
                nlon,
                opts,
                constant_fallback,
            )?;
            numiter[k] = it;
            resmax[k] = rs;
        }
    }

    // Scatter solved values back.
    for k in 0..ngrid {
        let g_base = (k as isize) * g_strides[2];
        let src_g = &packed_grids[k * plane..(k + 1) * plane];
        let src_m = &packed_masks[k * plane..(k + 1) * plane];
        for i in 0..nlat {
            let gi = g_base + (i as isize) * g_strides[0];
            for j in 0..nlon {
                let idx = i * nlon + j;
                if src_m[idx] != 0 {
                    let g_idx = (gi + (j as isize) * g_strides[1]) as usize;
                    grids[g_idx] = src_g[idx];
                }
            }
        }
    }

    Ok((numiter, resmax))
}

/// Exact Dawson 5-point SOR variant preserving explicit `constant_fallback` for all-missing rows
/// under `InitMode::ZonalLinear`.
pub fn poisson_fill_slice_inplace_with_const(
    grid: &mut [f64],
    mask: &[i32],
    nlat: usize,
    nlon: usize,
    opts: &DawsonOptions,
    constant_fallback: f64,
) -> Result<(u32, f64), String> {
    if nlat < 3 || nlon < 3 {
        return Err(format!(
            "The x and y directions must have at least 3 points, got x: {nlon} and y: {nlat}"
        ));
    }
    let plane = nlat * nlon;
    if grid.len() < plane || mask.len() < plane {
        return Err("grid or mask buffer shorter than nlat * nlon".to_string());
    }
    let mut rows = Vec::with_capacity(nlat);
    let mut spans = Vec::new();
    let missing = build_row_schedules(mask, nlat, nlon, &mut rows, &mut spans);
    if missing == 0 {
        return Ok((0, 0.0));
    }

    let mut seg_s = Vec::new();
    let mut seg_s_val = Vec::new();
    let mut seg_e = Vec::new();
    let mut seg_e_val = Vec::new();
    for i in 0..nlat {
        let g_row = &mut grid[i * nlon..(i + 1) * nlon];
        let m_row = &mask[i * nlon..(i + 1) * nlon];
        let row_fallback = match opts.init_mode {
            InitMode::ZonalMean => f64::NAN,
            InitMode::ZonalLinear | InitMode::Constant(_) => constant_fallback,
        };
        initialize_ring_values(
            g_row,
            m_row,
            opts.init_mode,
            opts.cyclic,
            row_fallback,
            &mut seg_s,
            &mut seg_s_val,
            &mut seg_e,
            &mut seg_e_val,
        );
    }

    let last = nlon - 1;
    let jm0 = if opts.cyclic { last } else { 1 };
    let jp_last = if opts.cyclic { 0 } else { nlon - 2 };
    let relaxc = opts.relaxc;
    let tolerance = opts.tolerance;
    let itermax = opts.itermax;

    let mut numiter: u32 = 0;
    let mut resmax: f64 = 0.0;
    let base = grid.as_mut_ptr();

    while numiter < itermax {
        resmax = 0.0;
        numiter += 1;

        for rs in &rows {
            // SAFETY: `grid.len() >= nlat * nlon` is verified above, `im1/i/ip1 < nlat` by
            // `build_row_schedules`, `jm0 < nlon`, `jp_last < nlon`, and every span `(s, e)`
            // satisfies `1 <= s < e <= nlon - 1` so `j - 1 >= 0` and `j + 1 < nlon`.
            unsafe {
                let row_cur = base.add(rs.i * nlon);
                let row_up = base.add(rs.im1 * nlon);
                let row_dn = base.add(rs.ip1 * nlon);

                if rs.left_edge {
                    let cur = *row_cur;
                    let avg = 0.25 * (*row_up + *row_dn + *row_cur.add(jm0) + *row_cur.add(1));
                    let res = (avg - cur) * relaxc;
                    *row_cur = cur + res;
                    resmax = resmax.max(res.abs());
                }

                for &(s, e) in &spans[rs.span_start..rs.span_end] {
                    let mut left = *row_cur.add(s - 1);
                    for j in s..e {
                        let up = *row_up.add(j);
                        let dn = *row_dn.add(j);
                        let right = *row_cur.add(j + 1);
                        let cur = *row_cur.add(j);
                        let res = (0.25 * (up + dn + left + right) - cur) * relaxc;
                        let next = cur + res;
                        *row_cur.add(j) = next;
                        left = next;
                        resmax = resmax.max(res.abs());
                    }
                }

                if rs.right_edge {
                    let cur = *row_cur.add(last);
                    let avg = 0.25
                        * (*row_up.add(last)
                            + *row_dn.add(last)
                            + *row_cur.add(last - 1)
                            + *row_cur.add(jp_last));
                    let res = (avg - cur) * relaxc;
                    *row_cur.add(last) = cur + res;
                    resmax = resmax.max(res.abs());
                }
            }
        }

        if resmax <= tolerance {
            break;
        }
    }

    Ok((numiter, resmax))
}

/// Zero-copy C-order `(nt, nlat, nlon)` Dawson SOR batch fill supporting `f32` and `f64`.
/// If `masks` is `None`, non-finite values (`!v.is_finite()`) are treated as missing.
pub fn poisson_fill_corder<T: BackendFloat>(
    grids: &mut [T],
    masks: Option<&[i32]>,
    nt: usize,
    nlat: usize,
    nlon: usize,
    opts: &DawsonOptions,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    if nlat < 3 || nlon < 3 {
        return Err(format!(
            "The x and y directions must have at least 3 points, got x: {nlon} and y: {nlat}"
        ));
    }
    let plane = nlat * nlon;
    if grids.len() < nt * plane {
        return Err("grids buffer shorter than nt * nlat * nlon".to_string());
    }
    if let Some(m) = masks {
        if m.len() < nt * plane {
            return Err("masks buffer shorter than nt * nlat * nlon".to_string());
        }
    }
    if nt == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut numiter = vec![0_u32; nt];
    let mut resmax = vec![0.0_f64; nt];

    let solve_one = |(k, g_slice, ni, rm): (usize, &mut [T], &mut u32, &mut f64)| {
        let mut work = vec![0.0_f64; plane];
        let mut derived_mask;
        let m_slice: &[i32] = if let Some(m) = masks {
            for (dst, &src) in work.iter_mut().zip(g_slice.iter()) {
                *dst = src.to_f64();
            }
            &m[k * plane..(k + 1) * plane]
        } else {
            derived_mask = vec![0_i32; plane];
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for ((dst, dm), &src) in work.iter_mut().zip(derived_mask.iter_mut()).zip(g_slice.iter())
            {
                let v = src.to_f64();
                *dst = v;
                if v.is_finite() {
                    sum += v;
                    count += 1;
                } else {
                    *dm = 1;
                }
            }
            let global_mean = if count > 0 { sum / (count as f64) } else { 0.0 };
            for (dst, &dm) in work.iter_mut().zip(derived_mask.iter()) {
                if dm != 0 {
                    *dst = global_mean;
                }
            }
            &derived_mask
        };

        let (it, rs) = poisson_fill_slice_inplace(&mut work, m_slice, nlat, nlon, opts)
            .expect("validated dims");
        *ni = it;
        *rm = rs;
        for (dst, (&w, &m)) in g_slice.iter_mut().zip(work.iter().zip(m_slice.iter())) {
            if m != 0 {
                *dst = T::from_f64(w);
            }
        }
    };

    if nt >= 2 && nt * plane >= PAR_WORK_THRESHOLD {
        grids[..nt * plane]
            .par_chunks_mut(plane)
            .enumerate()
            .zip(numiter.par_iter_mut())
            .zip(resmax.par_iter_mut())
            .for_each(|(((k, g), ni), rm)| solve_one((k, g, ni, rm)));
    } else {
        for ((k, g), (ni, rm)) in grids[..nt * plane]
            .chunks_mut(plane)
            .enumerate()
            .zip(numiter.iter_mut().zip(resmax.iter_mut()))
        {
            solve_one((k, g, ni, rm));
        }
    }

    Ok((numiter, resmax))
}
