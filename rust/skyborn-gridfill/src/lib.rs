//! Pure-Rust Poisson / Laplace grid filling for regular, Gaussian, and packed reduced Gaussian grids.
//!
//! Includes:
//! - [`dawson`]: Exact parity implementation of Dawson's `gridfill` 5-point SOR relaxation,
//!   accelerated with span-compressed branchless sweeps and `rayon` batch parallelism.
//! - [`spherical`]: True spherical-metric conservative finite-volume Poisson SOR on regular
//!   (including poles) and full Gaussian grids.
//! - [`reduced`]: True spherical-metric conservative Poisson SOR on packed ECMWF-style
//!   reduced Gaussian grids (`pl[j]`).

pub mod dawson;
pub mod reduced;
pub mod spherical;

/// Initial guess strategy for masked / missing grid cells prior to SOR relaxation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InitMode {
    /// Fill missing cells with a constant (default `0.0`).
    Constant(f64),
    /// Fill missing cells on each latitude ring with that ring's valid mean.
    ZonalMean,
    /// Fill missing segments on each latitude ring by cyclic/bounded linear interpolation.
    ZonalLinear,
}

impl Default for InitMode {
    fn default() -> Self {
        Self::ZonalMean
    }
}

/// Compute initial-guess ring fill in cyclic mode (`ZonalMean`, `ZonalLinear`, or `Constant`)
/// for a single slice of contiguous rings.
pub(crate) fn initialize_ring_values(
    ring: &mut [f64],
    mask: &[i32],
    mode: InitMode,
    cyclic: bool,
    fallback_val: f64,
    seg_s: &mut Vec<usize>,
    seg_s_val: &mut Vec<f64>,
    seg_e: &mut Vec<usize>,
    seg_e_val: &mut Vec<f64>,
) {
    let nlon = ring.len();
    match mode {
        InitMode::ZonalMean => {
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for (&val, &m) in ring.iter().zip(mask.iter()) {
                if m == 0 {
                    sum += val;
                    count += 1;
                }
            }
            if count > 0 {
                let mean = sum / (count as f64);
                for (dst, &m) in ring.iter_mut().zip(mask.iter()) {
                    if m != 0 {
                        *dst = mean;
                    }
                }
            } else if fallback_val.is_finite() {
                for (dst, &m) in ring.iter_mut().zip(mask.iter()) {
                    if m != 0 {
                        *dst = fallback_val;
                    }
                }
            }
        }
        InitMode::ZonalLinear => {
            seg_s.clear();
            seg_s_val.clear();
            seg_e.clear();
            seg_e_val.clear();
            for j in 0..nlon {
                let jm1 = if cyclic {
                    if j == 0 {
                        nlon - 1
                    } else {
                        j - 1
                    }
                } else if j == 0 {
                    1
                } else {
                    j - 1
                };
                if mask[jm1] == 0 && mask[j] != 0 {
                    seg_s.push(j);
                    seg_s_val.push(ring[jm1]);
                } else if mask[jm1] != 0 && mask[j] == 0 {
                    seg_e.push(j);
                    seg_e_val.push(ring[j]);
                }
            }
            let ns = seg_s.len();
            let ne = seg_e.len();
            if ns == 0 {
                for (dst, &m) in ring.iter_mut().zip(mask.iter()) {
                    if m != 0 {
                        *dst = fallback_val;
                    }
                }
            } else if ns == ne {
                if seg_s[0] < seg_e[0] {
                    for s in 0..ns {
                        let start = seg_s[s];
                        let end = seg_e[s];
                        let slope = (seg_e_val[s] - seg_s_val[s]) / ((end - start) as f64);
                        let base = seg_s_val[s];
                        for (off, jj) in (start..end).enumerate() {
                            ring[jj] = (off as f64) * slope + base;
                        }
                    }
                } else {
                    for s in 0..ns - 1 {
                        let start = seg_s[s];
                        let end = seg_e[s + 1];
                        let slope = (seg_e_val[s + 1] - seg_s_val[s]) / ((end - start) as f64);
                        let base = seg_s_val[s];
                        for (off, jj) in (start..end).enumerate() {
                            ring[jj] = (off as f64) * slope + base;
                        }
                    }
                    let start = seg_s[ns - 1];
                    let end = seg_e[0];
                    let denom = (nlon - start + end) as f64;
                    let base = seg_s_val[ns - 1];
                    let slope = (seg_e_val[0] - base) / denom;
                    let mut njj = 0usize;
                    for jj in start..nlon {
                        ring[jj] = (njj as f64) * slope + base;
                        njj += 1;
                    }
                    for jj in 0..end {
                        ring[jj] = (njj as f64) * slope + base;
                        njj += 1;
                    }
                }
            }
        }
        InitMode::Constant(c) => {
            for (dst, &m) in ring.iter_mut().zip(mask.iter()) {
                if m != 0 {
                    *dst = c;
                }
            }
        }
    }
}

/// Compute global mean of unmasked finite points, or `0.0` if none exist.
pub(crate) fn global_valid_mean(grid: &[f64], mask: &[i32]) -> f64 {
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for (&v, &m) in grid.iter().zip(mask.iter()) {
        if m == 0 && v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    if count > 0 {
        sum / (count as f64)
    } else {
        0.0
    }
}

/// Compute conservative finite-volume north/south/zonal stencil weights `(cn, cs, cew, is_pole)`
/// for each latitude ring `j` given `colat_rad` (supports both N2S and S2N ordering).
pub(crate) fn spherical_ring_weights(
    colat_rad: &[f64],
    pl: &[usize],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<bool>), String> {
    let nlat = colat_rad.len();
    if nlat < 3 || pl.len() != nlat {
        return Err("colat_rad and pl must match and have nlat >= 3".to_string());
    }
    for &c in colat_rad {
        if !c.is_finite() || !(0.0..=std::f64::consts::PI).contains(&c) {
            return Err("colatitude values must be finite and in [0, pi]".to_string());
        }
    }
    let increasing = colat_rad[1] > colat_rad[0];
    for j in 1..nlat {
        let diff = colat_rad[j] - colat_rad[j - 1];
        if (increasing && diff <= 0.0) || (!increasing && diff >= 0.0) {
            return Err("colatitude values must be strictly monotonic".to_string());
        }
    }

    let mut cn = vec![0.0_f64; nlat];
    let mut cs = vec![0.0_f64; nlat];
    let mut cew = vec![0.0_f64; nlat];
    let mut is_pole = vec![false; nlat];

    for j in 0..nlat {
        if pl[j] < 3 {
            return Err(format!("each latitude ring must have at least 3 longitudes, got {}", pl[j]));
        }
        let sin_j = colat_rad[j].sin();
        if sin_j < 1e-12 {
            is_pole[j] = true;
            continue;
        }
        let theta_n_mid = if j > 0 {
            0.5 * (colat_rad[j - 1] + colat_rad[j])
        } else {
            colat_rad[0]
        };
        let theta_s_mid = if j + 1 < nlat {
            0.5 * (colat_rad[j] + colat_rad[j + 1])
        } else {
            colat_rad[nlat - 1]
        };
        let dtheta_cell = (theta_s_mid - theta_n_mid).abs().max(1e-12);
        let dlam = 2.0 * std::f64::consts::PI / (pl[j] as f64);

        let gn = if j > 0 {
            theta_n_mid.sin().max(0.0) / (colat_rad[j] - colat_rad[j - 1]).abs()
        } else {
            0.0
        };
        let gs = if j + 1 < nlat {
            theta_s_mid.sin().max(0.0) / (colat_rad[j + 1] - colat_rad[j]).abs()
        } else {
            0.0
        };
        let gew = dtheta_cell / (sin_j * dlam * dlam);
        let tot = gn + gs + 2.0 * gew;
        cn[j] = gn / tot;
        cs[j] = gs / tot;
        cew[j] = gew / tot;
    }

    Ok((cn, cs, cew, is_pole))
}
