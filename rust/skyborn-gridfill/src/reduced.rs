//! Spherical-metric conservative Poisson / Laplace SOR solver on packed reduced
//! Gaussian grids (`pl[j]`, such as ECMWF IFS `O80`–`O1280` and `N320`).

use rayon::prelude::*;
use skyborn_core::{BackendFloat, PAR_WORK_THRESHOLD};

use crate::spherical::SphericalOptions;
use crate::{global_valid_mean, initialize_ring_values, spherical_ring_weights, InitMode};

/// Precompiled neighbor indices & normalized spherical weights for one missing reduced-grid point.
#[derive(Clone, Copy)]
struct ReducedNode {
    idx: usize,
    w_idx: usize,
    e_idx: usize,
    n0: usize,
    n1: usize,
    s0: usize,
    s1: usize,
    wew: f64,
    wn0: f64,
    wn1: f64,
    ws0: f64,
    ws1: f64,
}

#[inline]
fn angular_pair(i: usize, n_cur: usize, n_adj: usize, adj_off: usize) -> (usize, usize, f64) {
    let u = (i as f64) * (n_adj as f64) / (n_cur as f64);
    let fl = u.floor();
    let alpha = u - fl;
    let i0 = (fl as usize) % n_adj;
    let i1 = (i0 + 1) % n_adj;
    (adj_off + i0, adj_off + i1, alpha)
}

/// Conservative spherical Poisson SOR on packed `(nt, sum(pl))` reduced Gaussian grids.
///
/// - `pl`: longitudes per latitude ring (`pl.len() == nlat`), ordered consistently with `colat_rad`.
/// - `colat_rad`: strictly monotonic colatitudes in radians (`0..=pi`).
/// - If `masks` is `None`, non-finite entries (`!val.is_finite()`) are filled automatically.
pub fn reduced_gaussian_poisson_fill_batch<T: BackendFloat>(
    grids: &mut [T],
    masks: Option<&[i32]>,
    nt: usize,
    pl: &[usize],
    colat_rad: &[f64],
    opts: &SphericalOptions,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    let nlat = pl.len();
    if nlat < 3 {
        return Err("Reduced Gaussian gridfill requires nlat >= 3".to_string());
    }
    let (cn, cs, cew, is_pole) = spherical_ring_weights(colat_rad, pl)?;
    let omega = opts.omega.unwrap_or(1.35);
    if !(0.0..2.0).contains(&omega) || omega == 0.0 {
        return Err(format!("relaxation parameter omega must lie in (0, 2), got {omega}"));
    }

    let mut offsets = Vec::with_capacity(nlat + 1);
    offsets.push(0usize);
    let mut npoints = 0usize;
    for &p in pl {
        npoints += p;
        offsets.push(npoints);
    }

    if grids.len() < nt * npoints {
        return Err("grids buffer shorter than nt * sum(pl)".to_string());
    }
    if let Some(m) = masks {
        if m.len() < nt * npoints {
            return Err("masks buffer shorter than nt * sum(pl)".to_string());
        }
    }
    if nt == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut numiter = vec![0_u32; nt];
    let mut resmax = vec![0.0_f64; nt];

    let solve_one = |k: usize, g_slice: &mut [T], ni: &mut u32, rm: &mut f64| {
        let mut work = vec![0.0_f64; npoints];
        let mut derived_mask;
        let m_slice: &[i32] = if let Some(m) = masks {
            for (dst, &src) in work.iter_mut().zip(g_slice.iter()) {
                *dst = src.to_f64();
            }
            &m[k * npoints..(k + 1) * npoints]
        } else {
            derived_mask = vec![0_i32; npoints];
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

        let mut nodes = Vec::new();
        for j in 0..nlat {
            let row_nlon = pl[j];
            let off = offsets[j];
            let mrow = &m_slice[off..off + row_nlon];
            for i in 0..row_nlon {
                if mrow[i] == 0 {
                    continue;
                }
                let idx = off + i;
                if is_pole[j] {
                    let adj_j = if j == 0 { 1 } else { nlat - 2 };
                    let adj_n = pl[adj_j];
                    let adj_off = offsets[adj_j];
                    let (n0, n1, alpha) = angular_pair(i, row_nlon, adj_n, adj_off);
                    nodes.push(ReducedNode {
                        idx,
                        w_idx: idx,
                        e_idx: idx,
                        n0,
                        n1,
                        s0: idx,
                        s1: idx,
                        wew: 0.0,
                        wn0: 1.0 - alpha,
                        wn1: alpha,
                        ws0: 0.0,
                        ws1: 0.0,
                    });
                    continue;
                }

                let w_i = if i == 0 { row_nlon - 1 } else { i - 1 };
                let e_i = if i + 1 == row_nlon { 0 } else { i + 1 };
                let (n0, n1, wn0, wn1) = if j > 0 {
                    let (a0, a1, alpha) = angular_pair(i, row_nlon, pl[j - 1], offsets[j - 1]);
                    (a0, a1, cn[j] * (1.0 - alpha), cn[j] * alpha)
                } else {
                    (idx, idx, 0.0, 0.0)
                };
                let (s0, s1, ws0, ws1) = if j + 1 < nlat {
                    let (b0, b1, beta) = angular_pair(i, row_nlon, pl[j + 1], offsets[j + 1]);
                    (b0, b1, cs[j] * (1.0 - beta), cs[j] * beta)
                } else {
                    (idx, idx, 0.0, 0.0)
                };
                nodes.push(ReducedNode {
                    idx,
                    w_idx: off + w_i,
                    e_idx: off + e_i,
                    n0,
                    n1,
                    s0,
                    s1,
                    wew: cew[j],
                    wn0,
                    wn1,
                    ws0,
                    ws1,
                });
            }
        }

        if nodes.is_empty() {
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
        for j in 0..nlat {
            let s = offsets[j];
            let e = offsets[j + 1];
            initialize_ring_values(
                &mut work[s..e],
                &m_slice[s..e],
                opts.init_mode,
                true,
                fallback,
                &mut seg_s,
                &mut seg_s_val,
                &mut seg_e,
                &mut seg_e_val,
            );
        }

        let mut iter = 0_u32;
        let mut rmax = 0.0_f64;

        while iter < opts.itermax {
            rmax = 0.0;
            iter += 1;

            for node in &nodes {
                let target = node.wew * (work[node.w_idx] + work[node.e_idx])
                    + node.wn0 * work[node.n0]
                    + node.wn1 * work[node.n1]
                    + node.ws0 * work[node.s0]
                    + node.ws1 * work[node.s1];
                let cur = work[node.idx];
                let res = (target - cur) * omega;
                work[node.idx] = cur + res;
                let ar = res.abs();
                if ar > rmax {
                    rmax = ar;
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

    if nt >= 2 && nt * npoints >= PAR_WORK_THRESHOLD {
        grids[..nt * npoints]
            .par_chunks_mut(npoints)
            .enumerate()
            .zip(numiter.par_iter_mut())
            .zip(resmax.par_iter_mut())
            .for_each(|(((k, g), ni), rm)| solve_one(k, g, ni, rm));
    } else {
        for ((k, g), (ni, rm)) in grids[..nt * npoints]
            .chunks_mut(npoints)
            .enumerate()
            .zip(numiter.iter_mut().zip(resmax.iter_mut()))
        {
            solve_one(k, g, ni, rm);
        }
    }

    Ok((numiter, resmax))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use crate::dawson::{poisson_fill_slice_inplace, DawsonOptions};
    use crate::reduced::reduced_gaussian_poisson_fill_batch;
    use crate::spherical::{spherical_poisson_fill_batch, SphericalOptions};
    use crate::InitMode;

    #[test]
    fn dawson_exact_constant_and_convergence() {
        let nlat = 16;
        let nlon = 32;
        let mut grid = vec![42.5_f64; nlat * nlon];
        let mut mask = vec![0_i32; nlat * nlon];
        for i in 4..10 {
            for j in 8..18 {
                grid[i * nlon + j] = -999.0;
                mask[i * nlon + j] = 1;
            }
        }
        let opts = DawsonOptions {
            relaxc: 0.6,
            tolerance: 1e-10,
            itermax: 2000,
            cyclic: true,
            init_mode: InitMode::ZonalMean,
        };
        let (nit, res) = poisson_fill_slice_inplace(&mut grid, &mask, nlat, nlon, &opts).unwrap();
        assert!(res <= 1e-10 && nit > 0);
        for &v in &grid {
            assert!((v - 42.5).abs() < 1e-8);
        }
    }

    #[test]
    fn spherical_regular_and_s2n_symmetry_plus_max_principle() {
        let nlat = 19;
        let nlon = 36;
        let colat_n2s: Vec<f64> = (0..nlat).map(|j| PI * (j as f64) / ((nlat - 1) as f64)).collect();
        let colat_s2n: Vec<f64> = colat_n2s.iter().copied().rev().collect();

        let mut g_n2s = vec![0.0_f64; nlat * nlon];
        let mut m_n2s = vec![0_i32; nlat * nlon];
        let mut g_s2n = vec![0.0_f64; nlat * nlon];
        let mut m_s2n = vec![0_i32; nlat * nlon];

        let mut obs_min = f64::INFINITY;
        let mut obs_max = f64::NEG_INFINITY;
        for i in 0..nlat {
            let lat = PI / 2.0 - colat_n2s[i];
            for j in 0..nlon {
                let lon = 2.0 * PI * (j as f64) / (nlon as f64);
                let val = 280.0 + 15.0 * lat.cos() * lon.cos() + 5.0 * lat.sin();
                let masked = (i >= 5 && i <= 11 && j >= 10 && j <= 20) || i == 0;
                let si = nlat - 1 - i;
                if masked {
                    m_n2s[i * nlon + j] = 1;
                    m_s2n[si * nlon + j] = 1;
                    g_n2s[i * nlon + j] = f64::NAN;
                    g_s2n[si * nlon + j] = f64::NAN;
                } else {
                    g_n2s[i * nlon + j] = val;
                    g_s2n[si * nlon + j] = val;
                    obs_min = obs_min.min(val);
                    obs_max = obs_max.max(val);
                }
            }
        }

        let opts = SphericalOptions {
            omega: Some(1.4),
            tolerance: 1e-8,
            itermax: 2000,
            init_mode: InitMode::ZonalMean,
        };
        let (_, r1) =
            spherical_poisson_fill_batch(&mut g_n2s, None, 1, nlat, nlon, &colat_n2s, &opts).unwrap();
        let (_, r2) =
            spherical_poisson_fill_batch(&mut g_s2n, None, 1, nlat, nlon, &colat_s2n, &opts).unwrap();
        assert!(r1[0] <= 1e-8 && r2[0] <= 1e-8);

        for i in 0..nlat {
            let si = nlat - 1 - i;
            for j in 0..nlon {
                let v = g_n2s[i * nlon + j];
                assert!(v.is_finite() && v >= obs_min - 1e-9 && v <= obs_max + 1e-9);
                let vs = g_s2n[si * nlon + j];
                assert!((v - vs).abs() < 1e-4, "N2S vs S2N diff at ({i},{j}): {v} vs {vs}");
            }
        }
    }

    #[test]
    fn reduced_gaussian_o24_convergence_and_bounds() {
        let half = 24usize;
        let nlat = 2 * half;
        let mut pl = Vec::with_capacity(nlat);
        for j in 0..half {
            pl.push(20 + 4 * j);
        }
        for j in (0..half).rev() {
            pl.push(20 + 4 * j);
        }
        let colat: Vec<f64> = (0..nlat)
            .map(|j| PI * ((j as f64) + 0.5) / (nlat as f64))
            .collect();
        let npoints: usize = pl.iter().sum();

        let mut grid = vec![0.0_f64; npoints];
        let mut off = 0usize;
        let mut obs_min = f64::INFINITY;
        let mut obs_max = f64::NEG_INFINITY;
        for j in 0..nlat {
            let p = pl[j];
            let lat = PI / 2.0 - colat[j];
            for i in 0..p {
                let lon = 2.0 * PI * (i as f64) / (p as f64);
                let val = 300.0 + 20.0 * lat.cos() * lon.sin() - 8.0 * lat.sin();
                let masked = (j >= 14 && j <= 28 && i >= p / 4 && i <= p / 2) || j == 0;
                if masked {
                    grid[off + i] = f64::NAN;
                } else {
                    grid[off + i] = val;
                    obs_min = obs_min.min(val);
                    obs_max = obs_max.max(val);
                }
            }
            off += p;
        }

        let opts = SphericalOptions {
            omega: Some(1.35),
            tolerance: 1e-8,
            itermax: 2000,
            init_mode: InitMode::ZonalLinear,
        };
        let (nit, res) =
            reduced_gaussian_poisson_fill_batch(&mut grid, None, 1, &pl, &colat, &opts).unwrap();
        assert!(res[0] <= 1e-8 && nit[0] < 2000, "nit={}, res={}", nit[0], res[0]);
        for &v in &grid {
            assert!(v.is_finite() && v >= obs_min - 1e-8 && v <= obs_max + 1e-8);
        }
    }
}
