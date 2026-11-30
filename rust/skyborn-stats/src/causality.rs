//! Liang–Kleeman (2005/2014) causal information flow and AR(1) surrogate filtering kernels.

use rayon::prelude::*;

/// Single-series Liang–Kleeman information flow result.
#[derive(Clone, Copy, Debug)]
pub struct LiangResult {
    pub t21: f64,
    pub tau21: f64,
    pub z: f64,
    pub dh1_star: f64,
    pub dh1_noise: f64,
}

/// Core error codes matching the legacy `causality_core.f90` kernel (`1..=5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CausalityError {
    TooShort = 1,
    NonFinite = 2,
    SingularCov = 3,
    ZeroNorm = 4,
    InvalidAr1Dims = 5,
}

impl CausalityError {
    pub fn message(self) -> String {
        match self {
            Self::TooShort => "npt must leave at least two differenced samples".to_string(),
            Self::NonFinite => "Liang inputs must contain only finite values".to_string(),
            Self::SingularCov => {
                "Liang information flow is undefined for singular covariance".to_string()
            }
            Self::ZeroNorm => "Liang information flow normalization is undefined".to_string(),
            Self::InvalidAr1Dims => "AR(1) filter dimensions are invalid".to_string(),
        }
    }
}

/// Compute Liang–Kleeman information flow for one pair of 1D series `(y1, y2)` with step `npt`.
pub fn liang_single(y1: &[f64], y2: &[f64], npt: usize) -> Result<LiangResult, CausalityError> {
    let nm = y1.len();
    if y2.len() != nm || npt < 1 || nm <= npt + 1 {
        return Err(CausalityError::TooShort);
    }
    for (&a, &b) in y1.iter().zip(y2.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return Err(CausalityError::NonFinite);
        }
    }

    let n = nm - npt;
    let inv_n = 1.0 / (n as f64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);
    let inv_npt = 1.0 / (npt as f64);

    let mut mean_y1 = 0.0_f64;
    let mut mean_y2 = 0.0_f64;
    let mut mean_g1 = 0.0_f64;
    for i in 0..n {
        mean_y1 += y1[i];
        mean_y2 += y2[i];
        mean_g1 += (y1[i + npt] - y1[i]) * inv_npt;
    }
    mean_y1 *= inv_n;
    mean_y2 *= inv_n;
    mean_g1 *= inv_n;

    let mut c11 = 0.0_f64;
    let mut c12 = 0.0_f64;
    let mut c22 = 0.0_f64;
    let mut dc11 = 0.0_f64;
    let mut dc21 = 0.0_f64;
    for i in 0..n {
        let dy1 = y1[i] - mean_y1;
        let dy2 = y2[i] - mean_y2;
        let dg1 = (y1[i + npt] - y1[i]) * inv_npt - mean_g1;
        c11 += dy1 * dy1;
        c12 += dy1 * dy2;
        c22 += dy2 * dy2;
        dc11 += dy1 * dg1;
        dc21 += dy2 * dg1;
    }
    c11 *= inv_nm1;
    c12 *= inv_nm1;
    c22 *= inv_nm1;
    dc11 *= inv_nm1;
    dc21 *= inv_nm1;

    let c21 = c12;
    let det_c = c11 * c22 - c12 * c21;
    if c11 == 0.0 || det_c.abs() <= 1.0e-12 * (c11 * c22).abs() {
        return Err(CausalityError::SingularCov);
    }

    let a11 = (c22 * dc11 - c12 * dc21) / det_c;
    let a12 = (-c12 * dc11 + c11 * dc21) / det_c;
    let t21 = (c12 / c11) * (-c21 * dc11 + c11 * dc21) / det_c;

    let f1 = mean_g1 - a11 * mean_y1 - a12 * mean_y2;
    let mut q1 = 0.0_f64;
    for i in 0..n {
        let g1 = (y1[i + npt] - y1[i]) * inv_npt;
        let res = g1 - (f1 + a11 * y1[i] + a12 * y2[i]);
        q1 += res * res;
    }

    let b1 = (q1 * inv_n).sqrt();
    let dh1_star_raw = a11;
    let dh1_noise_raw = (b1 * b1) / (2.0 * c11);
    let z = t21.abs() + dh1_star_raw.abs() + dh1_noise_raw.abs();
    if z == 0.0 || !z.is_finite() {
        return Err(CausalityError::ZeroNorm);
    }

    Ok(LiangResult {
        t21,
        tau21: t21 / z,
        z,
        dh1_star: dh1_star_raw / z,
        dh1_noise: dh1_noise_raw / z,
    })
}

/// Column-major `(nm, nsim)` batched Liang–Kleeman computation with `rayon` parallelism (`nsim >= 32`).
pub fn liang_batch_cols(
    y1: &[f64],
    y2: &[f64],
    nm: usize,
    nsim: usize,
    npt: usize,
) -> Result<(Vec<f64>, Vec<f64>), CausalityError> {
    let mut t21 = vec![f64::NAN; nsim];
    let mut tau21 = vec![f64::NAN; nsim];

    let compute_col = |(col_y1, col_y2): (&[f64], &[f64])| liang_single(col_y1, col_y2, npt);

    let results: Vec<Result<LiangResult, CausalityError>> = if nsim >= 32 {
        y1[..nm * nsim]
            .par_chunks(nm)
            .zip(y2[..nm * nsim].par_chunks(nm))
            .map(compute_col)
            .collect()
    } else {
        y1[..nm * nsim]
            .chunks(nm)
            .zip(y2[..nm * nsim].chunks(nm))
            .map(compute_col)
            .collect()
    };

    let mut first_err: Option<CausalityError> = None;
    for (i, res) in results.into_iter().enumerate() {
        match res {
            Ok(v) => {
                t21[i] = v.t21;
                tau21[i] = v.tau21;
            }
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    if let Some(e) = first_err {
        return Err(e);
    }
    Ok((t21, tau21))
}

/// Column-major `(nnoise, nsim) -> (nout, nsim)` AR(1) filter `x_t = g * x_{t-1} + eps_t`
/// discarding the initial `burnin` samples (`burnin = 50` in legacy kernel).
pub fn ar1_filter_batch_cols(
    innovations: &[f64],
    nnoise: usize,
    nsim: usize,
    nout: usize,
    burnin: usize,
    g: f64,
) -> Result<Vec<f64>, CausalityError> {
    if nnoise < 1 || nsim < 1 || nout < 1 || burnin + nout > nnoise {
        return Err(CausalityError::InvalidAr1Dims);
    }
    let mut output = vec![0.0_f64; nout * nsim];

    let run_col = |(in_col, out_col): (&[f64], &mut [f64])| {
        let mut state = 0.0_f64;
        for (i, &eps) in in_col.iter().enumerate() {
            state = g * state + eps;
            if i >= burnin && i < burnin + nout {
                out_col[i - burnin] = state;
            }
        }
    };

    if nsim >= 32 {
        innovations[..nnoise * nsim]
            .par_chunks(nnoise)
            .zip(output.par_chunks_mut(nout))
            .for_each(run_col);
    } else {
        for pair in innovations[..nnoise * nsim]
            .chunks(nnoise)
            .zip(output.chunks_mut(nout))
        {
            run_col(pair);
        }
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn liang_single_and_ar1_smoke() {
        let n = 200usize;
        let y2: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin()).collect();
        let y1: Vec<f64> = (0..n)
            .map(|i| 0.7 * y2[i.saturating_sub(1)] + 0.2 * (i as f64 * 0.23).cos())
            .collect();
        let res = liang_single(&y1, &y2, 1).unwrap();
        assert!(res.t21.is_finite() && res.tau21.abs() <= 1.0);

        let innov = vec![1.0_f64; 60 * 40];
        let out = ar1_filter_batch_cols(&innov, 60, 40, 10, 50, 0.5).unwrap();
        assert_eq!(out.len(), 400);
        assert!((out[9] - 2.0).abs() < 1e-12);
    }
}
