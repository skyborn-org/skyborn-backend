//! True spherical-metric conservative Poisson / Laplace SOR solver for regular
//! (including polar rows) and full Gaussian latitude-longitude grids.

use rayon::prelude::*;
use skyborn_core::{BackendFloat, PAR_WORK_THRESHOLD};

use crate::{global_valid_mean, initialize_ring_values, spherical_ring_weights, InitMode};

/// Options controlling spherical-metric Poisson/Laplace grid filling on regular, Gaussian,
/// and reduced Gaussian grids.
#[derive(Clone, Copy, Debug)]
pub struct SphericalOptions {
    /// Relaxation parameter (`0 < omega < 2`). `None` uses a Chebyshev-derived safe SOR factor (`1.35`).
    pub omega: Option<f64>,
    pub tolerance: f64,
    pub itermax: u32,
    pub init_mode: InitMode,
}

impl Default for SphericalOptions {
    fn default() -> Self {
        Self {
            omega: None,
            tolerance: 1e-5,
            itermax: 1000,
            init_mode: InitMode::ZonalMean,
        }
    }
}

struct SphericalRowSchedule {
    i: usize,
    im1: usize,
    ip1: usize,
    is_pole: bool,
    cn: f64,
    cs: f64,
    cew: f64,
    left_edge: bool,
    right_edge: bool,
    span_start: usize,
    span_end: usize,
}

/// Conservative spherical finite-volume Poisson SOR on `(nt, nlat, nlon)` regular or Gaussian grids.
///
/// - `colat_rad`: strictly monotonic colatitudes in radians (`0..=pi`), supporting both N2S and S2N.
/// - Handles exact poles (`sin(theta) < 1e-12`) cleanly by relaxing toward the adjacent ring mean.
/// - If `masks` is `None`, non-finite grid entries (`!val.is_finite()`) are filled automatically.
pub fn spherical_poisson_fill_batch<T: BackendFloat>(
    grids: &mut [T],
    masks: Option<&[i32]>,
    nt: usize,
    nlat: usize,
    nlon: usize,
    colat_rad: &[f64],
    opts: &SphericalOptions,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    if nlat < 3 || nlon < 3 {
        return Err(format!(
            "Regular/Gaussian spherical gridfill requires nlat >= 3 and nlon >= 3, got ({nlat}, {nlon})"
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
    let pl = vec![nlon; nlat];
    let (cn, cs, cew, is_pole) = spherical_ring_weights(colat_rad, &pl)?;
    let omega = opts.omega.unwrap_or(1.35);
    if !(0.0..2.0).contains(&omega) || omega == 0.0 {
        return Err(format!("relaxation parameter omega must lie in (0, 2), got {omega}"));
    }
    if nt == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut numiter = vec![0_u32; nt];
    let mut resmax = vec![0.0_f64; nt];

    let solve_one = |k: usize, g_slice: &mut [T], ni: &mut u32, rm: &mut f64| {
        let mut work = vec![0.0_f64; plane];
        let mut derived_mask;
        let m_slice: &[i32] = if let Some(m) = masks {
            for (dst, &src) in work.iter_mut().zip(g_slice.iter()) {
                *dst = src.to_f64();
            }
            &m[k * plane..(k + 1) * plane]
        } else {
            derived_mask = vec![0_i32; plane];
            for ((dst, dm), &src) in work.iter_mut().zip(derived_mask.iter_mut()).zip(g_slice.iter())
            {
                let v = src.to_f64();
                *dst = v;
                if !v.is_finite() {
                    *dm = 1;
                }
            }
            &derived_mask
        };

        let mut rows = Vec::with_capacity(nlat);
        let mut spans = Vec::new();
        let mut missing = 0usize;
        for i in 0..nlat {
            let mrow = &m_slice[i * nlon..(i + 1) * nlon];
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
            while j < nlon - 1 {
                if mrow[j] != 0 {
                    let s = j;
                    while j < nlon - 1 && mrow[j] != 0 {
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
                rows.push(SphericalRowSchedule {
                    i,
                    im1: if i == 0 { 1 } else { i - 1 },
                    ip1: if i + 1 == nlat { nlat - 2 } else { i + 1 },
                    is_pole: is_pole[i],
                    cn: cn[i],
                    cs: cs[i],
                    cew: cew[i],
                    left_edge,
                    right_edge,
                    span_start,
                    span_end,
                });
            }
        }

        if missing == 0 {
            *ni = 0;
            *rm = 0.0;
            return;
        }

        let fallback = match opts.init_mode {
            InitMode::Constant(v) => v,
            InitMode::ZonalMean | InitMode::ZonalLinear => global_valid_mean(&work, m_slice),
        };
        let mut seg_s = Vec::new();
        let mut seg_s_val = Vec::new();
        let mut seg_e = Vec::new();
        let mut seg_e_val = Vec::new();
        for i in 0..nlat {
            initialize_ring_values(
                &mut work[i * nlon..(i + 1) * nlon],
                &m_slice[i * nlon..(i + 1) * nlon],
                opts.init_mode,
                true,
                fallback,
                &mut seg_s,
                &mut seg_s_val,
                &mut seg_e,
                &mut seg_e_val,
            );
        }

        let inv_nlon = 1.0 / (nlon as f64);
        let mut iter = 0_u32;
        let mut rmax = 0.0_f64;

        while iter < opts.itermax {
            rmax = 0.0;
            iter += 1;

            for rs in &rows {
                let i_off = rs.i * nlon;
                if rs.is_pole {
                    let adj_row = if rs.i == 0 { 1 } else { nlat - 2 };
                    let adj_off = adj_row * nlon;
                    let mut sum = 0.0_f64;
                    for &v in &work[adj_off..adj_off + nlon] {
                        sum += v;
                    }
                    let ring_mean = sum * inv_nlon;
                    let mrow = &m_slice[i_off..i_off + nlon];
                    for (dst, &m) in work[i_off..i_off + nlon].iter_mut().zip(mrow.iter()) {
                        if m != 0 {
                            let res = (ring_mean - *dst) * omega;
                            *dst += res;
                            let ar = res.abs();
                            if ar > rmax {
                                rmax = ar;
                            }
                        }
                    }
                    continue;
                }

                let im1_off = rs.im1 * nlon;
                let ip1_off = rs.ip1 * nlon;
                let w_n = rs.cn;
                let w_s = rs.cs;
                let w_ew = rs.cew;

                if rs.left_edge {
                    let target = w_n * work[im1_off]
                        + w_s * work[ip1_off]
                        + w_ew * (work[i_off + nlon - 1] + work[i_off + 1]);
                    let res = (target - work[i_off]) * omega;
                    work[i_off] += res;
                    let ar = res.abs();
                    if ar > rmax {
                        rmax = ar;
                    }
                }

                for &(s, e) in &spans[rs.span_start..rs.span_end] {
                    for j in s..e {
                        let target = w_n * work[im1_off + j]
                            + w_s * work[ip1_off + j]
                            + w_ew * (work[i_off + j - 1] + work[i_off + j + 1]);
                        let cur = work[i_off + j];
                        let res = (target - cur) * omega;
                        work[i_off + j] = cur + res;
                        let ar = res.abs();
                        if ar > rmax {
                            rmax = ar;
                        }
                    }
                }

                if rs.right_edge {
                    let last = nlon - 1;
                    let target = w_n * work[im1_off + last]
                        + w_s * work[ip1_off + last]
                        + w_ew * (work[i_off + last - 1] + work[i_off]);
                    let res = (target - work[i_off + last]) * omega;
                    work[i_off + last] += res;
                    let ar = res.abs();
                    if ar > rmax {
                        rmax = ar;
                    }
                }
            }

            if rmax <= opts.tolerance {
                break;
            }
        }

        *ni = iter;
        *rm = rmax;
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
            .for_each(|(((k, g), ni), rm)| solve_one(k, g, ni, rm));
    } else {
        for ((k, g), (ni, rm)) in grids[..nt * plane]
            .chunks_mut(plane)
            .enumerate()
            .zip(numiter.iter_mut().zip(resmax.iter_mut()))
        {
            solve_one(k, g, ni, rm);
        }
    }

    Ok((numiter, resmax))
}
