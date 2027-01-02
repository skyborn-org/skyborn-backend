//! Liang–Kleeman (2005/2014) causal information flow and AR(1) surrogate filtering kernels.

use skyborn_core::parallel::{current_num_threads, par_for_each_range, DisjointChunksMut};
use std::mem::MaybeUninit;
use std::sync::Mutex;

/// Minimum scalar work elements before spinning up `rayon` parallel dispatch.
const CAUSALITY_PAR_WORK_THRESHOLD: usize = 65_536;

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

#[inline]
fn pass3_residual_ss_strided(
    y1: &[f64],
    y2: &[f64],
    stride: usize,
    col: usize,
    n: usize,
    npt: usize,
    coeffs: [f64; 4], // [inv_npt, f1, a11, a12]
) -> f64 {
    let [inv_npt, f1, a11, a12] = coeffs;
    let mut q1 = 0.0_f64;
    for i in 0..n {
        let idx = i * stride + col;
        let idx_n = (i + npt) * stride + col;
        let g1 = (y1[idx_n] - y1[idx]) * inv_npt;
        let res = g1 - (f1 + a11 * y1[idx] + a12 * y2[idx]);
        q1 += res * res;
    }
    q1
}

#[inline]
fn pass3_residual_ss_contig(
    y1a: &[f64],
    y1b: &[f64],
    y2a: &[f64],
    inv_npt: f64,
    f1: f64,
    a11: f64,
    a12: f64,
) -> f64 {
    let n = y1a.len();
    let mut q0 = 0.0_f64;
    let mut q1 = 0.0_f64;
    let mut q2 = 0.0_f64;
    let mut q3 = 0.0_f64;
    let mut i = 0usize;
    while i + 4 <= n {
        let a = &y1a[i..i + 4];
        let b = &y1b[i..i + 4];
        let c = &y2a[i..i + 4];
        let r0 = (b[0] - a[0]) * inv_npt - (f1 + a11 * a[0] + a12 * c[0]);
        let r1 = (b[1] - a[1]) * inv_npt - (f1 + a11 * a[1] + a12 * c[1]);
        let r2 = (b[2] - a[2]) * inv_npt - (f1 + a11 * a[2] + a12 * c[2]);
        let r3 = (b[3] - a[3]) * inv_npt - (f1 + a11 * a[3] + a12 * c[3]);
        q0 += r0 * r0;
        q1 += r1 * r1;
        q2 += r2 * r2;
        q3 += r3 * r3;
        i += 4;
    }
    let mut sum = (q0 + q1) + (q2 + q3);
    while i < n {
        let r = (y1b[i] - y1a[i]) * inv_npt - (f1 + a11 * y1a[i] + a12 * y2a[i]);
        sum += r * r;
        i += 1;
    }
    sum
}

/// Compute Liang–Kleeman information flow for one pair of 1D series `(y1, y2)` with step `npt`.
pub fn liang_single(y1: &[f64], y2: &[f64], npt: usize) -> Result<LiangResult, CausalityError> {
    let nm = y1.len();
    if y2.len() != nm || npt < 1 || nm <= npt + 1 {
        return Err(CausalityError::TooShort);
    }

    let n = nm - npt;
    let inv_n = 1.0 / (n as f64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);
    let inv_npt = 1.0 / (npt as f64);

    let y1a = &y1[..n];
    let y1b = &y1[npt..nm];
    let y2a = &y2[..n];

    // Shifted single-pass (anchor at index 0), 2-way unrolled to break FADD dependency chains.
    let x0 = y1a[0];
    let z0 = y2a[0];
    let d0 = y1b[0] - x0;

    let mut chk0 = x0 * 0.0 + z0 * 0.0;
    let mut chk1 = 0.0_f64;
    let (mut su0, mut su1) = (0.0_f64, 0.0_f64);
    let (mut sv0, mut sv1) = (0.0_f64, 0.0_f64);
    let (mut sw0, mut sw1) = (0.0_f64, 0.0_f64);
    let (mut suu0, mut suu1) = (0.0_f64, 0.0_f64);
    let (mut suv0, mut suv1) = (0.0_f64, 0.0_f64);
    let (mut svv0, mut svv1) = (0.0_f64, 0.0_f64);
    let (mut suw0, mut suw1) = (0.0_f64, 0.0_f64);
    let (mut svw0, mut svw1) = (0.0_f64, 0.0_f64);
    let (mut sww0, mut sww1) = (0.0_f64, 0.0_f64);

    let mut i = 1usize;
    while i + 2 <= n {
        let a0 = y1a[i];
        let a1 = y1a[i + 1];
        let b0 = y2a[i];
        let b1 = y2a[i + 1];
        let an0 = y1b[i];
        let an1 = y1b[i + 1];
        chk0 += a0 * 0.0 + b0 * 0.0;
        chk1 += a1 * 0.0 + b1 * 0.0;
        let u0 = a0 - x0;
        let u1 = a1 - x0;
        let v0 = b0 - z0;
        let v1 = b1 - z0;
        let w0 = (an0 - a0) - d0;
        let w1 = (an1 - a1) - d0;
        su0 += u0;
        su1 += u1;
        sv0 += v0;
        sv1 += v1;
        sw0 += w0;
        sw1 += w1;
        suu0 += u0 * u0;
        suu1 += u1 * u1;
        suv0 += u0 * v0;
        suv1 += u1 * v1;
        svv0 += v0 * v0;
        svv1 += v1 * v1;
        suw0 += u0 * w0;
        suw1 += u1 * w1;
        svw0 += v0 * w0;
        svw1 += v1 * w1;
        sww0 += w0 * w0;
        sww1 += w1 * w1;
        i += 2;
    }
    if i < n {
        let a = y1a[i];
        let b = y2a[i];
        let an = y1b[i];
        chk0 += a * 0.0 + b * 0.0;
        let u = a - x0;
        let v = b - z0;
        let w = (an - a) - d0;
        su0 += u;
        sv0 += v;
        sw0 += w;
        suu0 += u * u;
        suv0 += u * v;
        svv0 += v * v;
        suw0 += u * w;
        svw0 += v * w;
        sww0 += w * w;
    }
    for (&a, &b) in y1[n..nm].iter().zip(y2[n..nm].iter()) {
        chk0 += a * 0.0 + b * 0.0;
    }
    if (chk0 + chk1).is_nan() {
        return Err(CausalityError::NonFinite);
    }

    let su = su0 + su1;
    let sv = sv0 + sv1;
    let sw = sw0 + sw1;
    let suu = suu0 + suu1;
    let suv = suv0 + suv1;
    let svv = svv0 + svv1;
    let suw = suw0 + suw1;
    let svw = svw0 + svw1;
    let sww = sww0 + sww1;

    let mu = su * inv_n;
    let mv = sv * inv_n;
    let mw = sw * inv_n;
    let mean_y1 = x0 + mu;
    let mean_y2 = z0 + mv;
    let mean_g1 = (d0 + mw) * inv_npt;

    let shift_u = su * mu;
    let shift_v = sv * mv;
    let shift_w = sw * mw;
    let var_u = suu - shift_u;
    let var_v = svv - shift_v;
    let var_w = sww - shift_w;

    // Require tight conditioning (shift <= var, losing <= 1 bit) to skip Pass 2;
    // otherwise fall back to exact two-pass centered accumulation.
    let (c11, c12, c22, dc11, dc21, cg1g1) = if var_u > 0.0
        && var_v > 0.0
        && shift_u <= var_u
        && shift_v <= var_v
        && shift_w <= var_w.max(0.0)
    {
        (
            var_u * inv_nm1,
            (suv - su * mv) * inv_nm1,
            var_v * inv_nm1,
            (suw - su * mw) * inv_nm1 * inv_npt,
            (svw - sv * mw) * inv_nm1 * inv_npt,
            var_w * inv_nm1 * (inv_npt * inv_npt),
        )
    } else {
        let (mut c11_0, mut c11_1) = (0.0, 0.0);
        let (mut c12_0, mut c12_1) = (0.0, 0.0);
        let (mut c22_0, mut c22_1) = (0.0, 0.0);
        let (mut dc11_0, mut dc11_1) = (0.0, 0.0);
        let (mut dc21_0, mut dc21_1) = (0.0, 0.0);
        let (mut cg1_0, mut cg1_1) = (0.0, 0.0);

        let mut j = 0usize;
        while j + 2 <= n {
            let dy1_0 = y1a[j] - mean_y1;
            let dy1_1 = y1a[j + 1] - mean_y1;
            let dy2_0 = y2a[j] - mean_y2;
            let dy2_1 = y2a[j + 1] - mean_y2;
            let dg1_0 = (y1b[j] - y1a[j]) * inv_npt - mean_g1;
            let dg1_1 = (y1b[j + 1] - y1a[j + 1]) * inv_npt - mean_g1;
            c11_0 += dy1_0 * dy1_0;
            c11_1 += dy1_1 * dy1_1;
            c12_0 += dy1_0 * dy2_0;
            c12_1 += dy1_1 * dy2_1;
            c22_0 += dy2_0 * dy2_0;
            c22_1 += dy2_1 * dy2_1;
            dc11_0 += dy1_0 * dg1_0;
            dc11_1 += dy1_1 * dg1_1;
            dc21_0 += dy2_0 * dg1_0;
            dc21_1 += dy2_1 * dg1_1;
            cg1_0 += dg1_0 * dg1_0;
            cg1_1 += dg1_1 * dg1_1;
            j += 2;
        }
        if j < n {
            let dy1 = y1a[j] - mean_y1;
            let dy2 = y2a[j] - mean_y2;
            let dg1 = (y1b[j] - y1a[j]) * inv_npt - mean_g1;
            c11_0 += dy1 * dy1;
            c12_0 += dy1 * dy2;
            c22_0 += dy2 * dy2;
            dc11_0 += dy1 * dg1;
            dc21_0 += dy2 * dg1;
            cg1_0 += dg1 * dg1;
        }

        (
            (c11_0 + c11_1) * inv_nm1,
            (c12_0 + c12_1) * inv_nm1,
            (c22_0 + c22_1) * inv_nm1,
            (dc11_0 + dc11_1) * inv_nm1,
            (dc21_0 + dc21_1) * inv_nm1,
            (cg1_0 + cg1_1) * inv_nm1,
        )
    };

    let c21 = c12;
    let det_c = c11 * c22 - c12 * c21;
    if c11 == 0.0 || det_c.abs() <= 1.0e-12 * (c11 * c22).abs() {
        return Err(CausalityError::SingularCov);
    }

    let inv_det = 1.0 / det_c;
    let a11 = (c22 * dc11 - c12 * dc21) * inv_det;
    let a12 = (-c12 * dc11 + c11 * dc21) * inv_det;
    let t21 = (c12 / c11) * (-c21 * dc11 + c11 * dc21) * inv_det;

    // Normal equations identity: q1/(n-1) = cg1g1 - a11*dc11 - a12*dc21.
    // Use it directly when well-conditioned (R^2 <= 0.90), else run exact residual loop.
    let res_var = cg1g1 - (a11 * dc11 + a12 * dc21);
    let q1 = if cg1g1 > 0.0 && res_var >= 0.1 * cg1g1 {
        ((n - 1) as f64) * res_var
    } else {
        let f1 = mean_g1 - a11 * mean_y1 - a12 * mean_y2;
        pass3_residual_ss_contig(y1a, y1b, y2a, inv_npt, f1, a11, a12)
    };

    let dh1_star_raw = a11;
    let dh1_noise_raw = (q1.max(0.0) * inv_n) / (2.0 * c11);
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

/// Compute 4 contiguous F-order columns simultaneously using 4-lane SIMD-friendly arrays.
#[inline]
#[allow(clippy::too_many_arguments)]
fn liang_f_4cols(
    y1_blk: &[f64],
    y2_blk: &[f64],
    nm: usize,
    npt: usize,
    t21_out: &mut [MaybeUninit<f64>],
    tau21_out: &mut [MaybeUninit<f64>],
) -> Result<(), (usize, CausalityError)> {
    let n = nm - npt;
    let inv_n = 1.0 / (n as f64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);
    let inv_npt = 1.0 / (npt as f64);

    let y1_0 = &y1_blk[..nm];
    let y1_1 = &y1_blk[nm..2 * nm];
    let y1_2 = &y1_blk[2 * nm..3 * nm];
    let y1_3 = &y1_blk[3 * nm..4 * nm];

    let y2_0 = &y2_blk[..nm];
    let y2_1 = &y2_blk[nm..2 * nm];
    let y2_2 = &y2_blk[2 * nm..3 * nm];
    let y2_3 = &y2_blk[3 * nm..4 * nm];

    let mut chk = [0.0_f64; 4];
    let mut sy1 = [0.0_f64; 4];
    let mut sy2 = [0.0_f64; 4];
    let mut sg1 = [0.0_f64; 4];

    for i in 0..n {
        let a = [y1_0[i], y1_1[i], y1_2[i], y1_3[i]];
        let b = [y2_0[i], y2_1[i], y2_2[i], y2_3[i]];
        let an = [y1_0[i + npt], y1_1[i + npt], y1_2[i + npt], y1_3[i + npt]];
        for k in 0..4 {
            chk[k] += a[k] * 0.0 + b[k] * 0.0;
            sy1[k] += a[k];
            sy2[k] += b[k];
            sg1[k] += an[k] - a[k];
        }
    }
    for i in n..nm {
        let a = [y1_0[i], y1_1[i], y1_2[i], y1_3[i]];
        let b = [y2_0[i], y2_1[i], y2_2[i], y2_3[i]];
        for k in 0..4 {
            chk[k] += a[k] * 0.0 + b[k] * 0.0;
        }
    }

    let mut mean_y1 = [0.0_f64; 4];
    let mut mean_y2 = [0.0_f64; 4];
    let mut mean_g1 = [0.0_f64; 4];
    for k in 0..4 {
        mean_y1[k] = sy1[k] * inv_n;
        mean_y2[k] = sy2[k] * inv_n;
        mean_g1[k] = sg1[k] * inv_npt * inv_n;
    }

    let mut c11 = [0.0_f64; 4];
    let mut c12 = [0.0_f64; 4];
    let mut c22 = [0.0_f64; 4];
    let mut dc11 = [0.0_f64; 4];
    let mut dc21 = [0.0_f64; 4];
    let mut cg1g1 = [0.0_f64; 4];

    for i in 0..n {
        let a = [y1_0[i], y1_1[i], y1_2[i], y1_3[i]];
        let b = [y2_0[i], y2_1[i], y2_2[i], y2_3[i]];
        let an = [y1_0[i + npt], y1_1[i + npt], y1_2[i + npt], y1_3[i + npt]];
        for k in 0..4 {
            let dy1 = a[k] - mean_y1[k];
            let dy2 = b[k] - mean_y2[k];
            let dg1 = (an[k] - a[k]) * inv_npt - mean_g1[k];
            c11[k] += dy1 * dy1;
            c12[k] += dy1 * dy2;
            c22[k] += dy2 * dy2;
            dc11[k] += dy1 * dg1;
            dc21[k] += dy2 * dg1;
            cg1g1[k] += dg1 * dg1;
        }
    }

    let y1_cols = [y1_0, y1_1, y1_2, y1_3];
    let y2_cols = [y2_0, y2_1, y2_2, y2_3];

    for k in 0..4 {
        if chk[k].is_nan() {
            return Err((k, CausalityError::NonFinite));
        }
        let s11 = c11[k] * inv_nm1;
        let s12 = c12[k] * inv_nm1;
        let s22 = c22[k] * inv_nm1;
        let d11 = dc11[k] * inv_nm1;
        let d21 = dc21[k] * inv_nm1;
        let sg = cg1g1[k] * inv_nm1;

        let det_c = s11 * s22 - s12 * s12;
        if s11 == 0.0 || det_c.abs() <= 1.0e-12 * (s11 * s22).abs() {
            return Err((k, CausalityError::SingularCov));
        }

        let inv_det = 1.0 / det_c;
        let a11 = (s22 * d11 - s12 * d21) * inv_det;
        let a12 = (-s12 * d11 + s11 * d21) * inv_det;
        let t21 = (s12 / s11) * (-s12 * d11 + s11 * d21) * inv_det;

        let res_var = sg - (a11 * d11 + a12 * d21);
        let q1 = if sg > 0.0 && res_var >= 0.1 * sg {
            ((n - 1) as f64) * res_var
        } else {
            let f1 = mean_g1[k] - a11 * mean_y1[k] - a12 * mean_y2[k];
            pass3_residual_ss_contig(
                &y1_cols[k][..n],
                &y1_cols[k][npt..nm],
                &y2_cols[k][..n],
                inv_npt,
                f1,
                a11,
                a12,
            )
        };

        let dh1_noise_raw = (q1.max(0.0) * inv_n) / (2.0 * s11);
        let z = t21.abs() + a11.abs() + dh1_noise_raw.abs();
        if z == 0.0 || !z.is_finite() {
            return Err((k, CausalityError::ZeroNorm));
        }

        t21_out[k].write(t21);
        tau21_out[k].write(t21 / z);
    }

    Ok(())
}

#[inline]
fn liang_f_chunk(
    y1_blk: &[f64],
    y2_blk: &[f64],
    nm: usize,
    npt: usize,
    t21_blk: &mut [MaybeUninit<f64>],
    tau21_blk: &mut [MaybeUninit<f64>],
) -> Result<(), (usize, CausalityError)> {
    let ncols = t21_blk.len();
    let mut c = 0usize;
    while c + 4 <= ncols {
        let y1_4 = &y1_blk[c * nm..(c + 4) * nm];
        let y2_4 = &y2_blk[c * nm..(c + 4) * nm];
        if let Err((off, e)) = liang_f_4cols(
            y1_4,
            y2_4,
            nm,
            npt,
            &mut t21_blk[c..c + 4],
            &mut tau21_blk[c..c + 4],
        ) {
            return Err((c + off, e));
        }
        c += 4;
    }
    while c < ncols {
        let c1 = &y1_blk[c * nm..(c + 1) * nm];
        let c2 = &y2_blk[c * nm..(c + 1) * nm];
        match liang_single(c1, c2, npt) {
            Ok(v) => {
                t21_blk[c].write(v.t21);
                tau21_blk[c].write(v.tau21);
            }
            Err(e) => return Err((c, e)),
        }
        c += 1;
    }
    Ok(())
}

/// Column-major `(nm, nsim)` batched Liang–Kleeman writing directly into uninitialized outputs.
pub fn liang_batch_f_uninit(
    y1: &[f64],
    y2: &[f64],
    nm: usize,
    nsim: usize,
    npt: usize,
    t21_out: &mut [MaybeUninit<f64>],
    tau21_out: &mut [MaybeUninit<f64>],
) -> Result<(), CausalityError> {
    if nsim == 0 {
        return Ok(());
    }
    if npt < 1 || nm <= npt + 1 {
        return Err(CausalityError::TooShort);
    }

    let total = nm * nsim;
    if total >= CAUSALITY_PAR_WORK_THRESHOLD && nsim >= 32 {
        let target_tasks = current_num_threads() * 4;
        let cols_per_task = ((nsim / target_tasks).max(16) + 3) & !3;
        let y1_src = &y1[..total];
        let y2_src = &y2[..total];
        let t_chunks = DisjointChunksMut::new(&mut t21_out[..nsim], cols_per_task);
        let tau_chunks = DisjointChunksMut::new(&mut tau21_out[..nsim], cols_per_task);
        let min_err: Mutex<Option<(usize, CausalityError)>> = Mutex::new(None);
        par_for_each_range(nsim, cols_per_task, &|ci, col0, col1| {
            let elem0 = col0 * nm;
            let elem1 = col1 * nm;
            if let Err((off, e)) = liang_f_chunk(
                &y1_src[elem0..elem1],
                &y2_src[elem0..elem1],
                nm,
                npt,
                t_chunks.take(ci),
                tau_chunks.take(ci),
            ) {
                let col = col0 + off;
                let mut guard = min_err.lock().unwrap_or_else(|err| err.into_inner());
                if guard.as_ref().is_none_or(|&(prev, _)| col < prev) {
                    *guard = Some((col, e));
                }
            }
        });
        if let Some((_, e)) = min_err.into_inner().unwrap_or_else(|err| err.into_inner()) {
            return Err(e);
        }
    } else {
        if let Err((_, e)) = liang_f_chunk(
            &y1[..total],
            &y2[..total],
            nm,
            npt,
            &mut t21_out[..nsim],
            &mut tau21_out[..nsim],
        ) {
            return Err(e);
        }
    }

    Ok(())
}

/// Process one tile of `b <= TILE` contiguous columns from C-order `(nm, nsim)` inputs.
#[inline]
#[allow(clippy::too_many_arguments)]
fn liang_c_tile<const TILE: usize>(
    y1: &[f64],
    y2: &[f64],
    nm: usize,
    nsim: usize,
    npt: usize,
    col0: usize,
    t21_blk: &mut [MaybeUninit<f64>],
    tau21_blk: &mut [MaybeUninit<f64>],
) -> Result<(), (usize, CausalityError)> {
    let b = t21_blk.len();
    debug_assert!(b <= TILE);

    let n = nm - npt;
    let inv_n = 1.0 / (n as f64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);
    let inv_npt = 1.0 / (npt as f64);

    let mut chk = [0.0_f64; TILE];
    let mut mean_y1 = [0.0_f64; TILE];
    let mut mean_y2 = [0.0_f64; TILE];
    let mut mean_g1 = [0.0_f64; TILE];

    for i in 0..n {
        let off = i * nsim + col0;
        let off_n = (i + npt) * nsim + col0;
        let r1 = &y1[off..off + b];
        let r1n = &y1[off_n..off_n + b];
        let r2 = &y2[off..off + b];
        for c in 0..b {
            let a = r1[c];
            let bv = r2[c];
            let an = r1n[c];
            chk[c] += a * 0.0 + bv * 0.0;
            mean_y1[c] += a;
            mean_y2[c] += bv;
            mean_g1[c] += an - a;
        }
    }
    for i in n..nm {
        let off = i * nsim + col0;
        let r1 = &y1[off..off + b];
        let r2 = &y2[off..off + b];
        for c in 0..b {
            chk[c] += r1[c] * 0.0 + r2[c] * 0.0;
        }
    }

    for c in 0..b {
        mean_y1[c] *= inv_n;
        mean_y2[c] *= inv_n;
        mean_g1[c] *= inv_npt * inv_n;
    }

    let mut c11 = [0.0_f64; TILE];
    let mut c12 = [0.0_f64; TILE];
    let mut c22 = [0.0_f64; TILE];
    let mut dc11 = [0.0_f64; TILE];
    let mut dc21 = [0.0_f64; TILE];
    let mut cg1g1 = [0.0_f64; TILE];

    for i in 0..n {
        let off = i * nsim + col0;
        let off_n = (i + npt) * nsim + col0;
        let r1 = &y1[off..off + b];
        let r1n = &y1[off_n..off_n + b];
        let r2 = &y2[off..off + b];
        for c in 0..b {
            let dy1 = r1[c] - mean_y1[c];
            let dy2 = r2[c] - mean_y2[c];
            let dg1 = (r1n[c] - r1[c]) * inv_npt - mean_g1[c];
            c11[c] += dy1 * dy1;
            c12[c] += dy1 * dy2;
            c22[c] += dy2 * dy2;
            dc11[c] += dy1 * dg1;
            dc21[c] += dy2 * dg1;
            cg1g1[c] += dg1 * dg1;
        }
    }

    for c in 0..b {
        if chk[c].is_nan() {
            return Err((col0 + c, CausalityError::NonFinite));
        }
        let s11 = c11[c] * inv_nm1;
        let s12 = c12[c] * inv_nm1;
        let s22 = c22[c] * inv_nm1;
        let d11 = dc11[c] * inv_nm1;
        let d21 = dc21[c] * inv_nm1;
        let sg = cg1g1[c] * inv_nm1;

        let det_c = s11 * s22 - s12 * s12;
        if s11 == 0.0 || det_c.abs() <= 1.0e-12 * (s11 * s22).abs() {
            return Err((col0 + c, CausalityError::SingularCov));
        }

        let inv_det = 1.0 / det_c;
        let a11 = (s22 * d11 - s12 * d21) * inv_det;
        let a12 = (-s12 * d11 + s11 * d21) * inv_det;
        let t21 = (s12 / s11) * (-s12 * d11 + s11 * d21) * inv_det;

        let res_var = sg - (a11 * d11 + a12 * d21);
        let q1 = if sg > 0.0 && res_var >= 0.1 * sg {
            ((n - 1) as f64) * res_var
        } else {
            let f1 = mean_g1[c] - a11 * mean_y1[c] - a12 * mean_y2[c];
            pass3_residual_ss_strided(y1, y2, nsim, col0 + c, n, npt, [inv_npt, f1, a11, a12])
        };

        let dh1_noise_raw = (q1.max(0.0) * inv_n) / (2.0 * s11);
        let z = t21.abs() + a11.abs() + dh1_noise_raw.abs();
        if z == 0.0 || !z.is_finite() {
            return Err((col0 + c, CausalityError::ZeroNorm));
        }

        t21_blk[c].write(t21);
        tau21_blk[c].write(t21 / z);
    }

    Ok(())
}

/// Row-major (C-order) `(nm, nsim)` batched Liang–Kleeman writing directly into uninitialized outputs.
pub fn liang_batch_c_uninit(
    y1: &[f64],
    y2: &[f64],
    nm: usize,
    nsim: usize,
    npt: usize,
    t21_out: &mut [MaybeUninit<f64>],
    tau21_out: &mut [MaybeUninit<f64>],
) -> Result<(), CausalityError> {
    if nsim == 0 {
        return Ok(());
    }
    if npt < 1 || nm <= npt + 1 {
        return Err(CausalityError::TooShort);
    }

    const TILE: usize = 64;
    let total = nm * nsim;
    if total >= CAUSALITY_PAR_WORK_THRESHOLD && nsim > TILE {
        let t_chunks = DisjointChunksMut::new(&mut t21_out[..nsim], TILE);
        let tau_chunks = DisjointChunksMut::new(&mut tau21_out[..nsim], TILE);
        let min_err: Mutex<Option<(usize, CausalityError)>> = Mutex::new(None);
        par_for_each_range(nsim, TILE, &|ti, col0, _| {
            if let Err((col, e)) = liang_c_tile::<TILE>(
                y1,
                y2,
                nm,
                nsim,
                npt,
                col0,
                t_chunks.take(ti),
                tau_chunks.take(ti),
            ) {
                let mut guard = min_err.lock().unwrap_or_else(|err| err.into_inner());
                if guard.as_ref().is_none_or(|&(prev, _)| col < prev) {
                    *guard = Some((col, e));
                }
            }
        });
        if let Some((_, e)) = min_err.into_inner().unwrap_or_else(|err| err.into_inner()) {
            return Err(e);
        }
    } else {
        for (ti, (t_blk, tau_blk)) in t21_out[..nsim]
            .chunks_mut(TILE)
            .zip(tau21_out[..nsim].chunks_mut(TILE))
            .enumerate()
        {
            let col0 = ti * TILE;
            if let Err((_, e)) = liang_c_tile::<TILE>(y1, y2, nm, nsim, npt, col0, t_blk, tau_blk) {
                return Err(e);
            }
        }
    }

    Ok(())
}

#[inline]
fn ar1_run_col_uninit(
    in_col: &[f64],
    burnin: usize,
    nout: usize,
    g: f64,
    out_col: &mut [MaybeUninit<f64>],
) {
    let mut state = 0.0_f64;
    for &eps in &in_col[..burnin] {
        state = g * state + eps;
    }
    for (&eps, dst) in in_col[burnin..burnin + nout]
        .iter()
        .zip(out_col[..nout].iter_mut())
    {
        state = g * state + eps;
        dst.write(state);
    }
}

/// Column-major `(nnoise, nsim) -> (nout, nsim)` AR(1) filter writing into uninitialized F-order output.
pub fn ar1_filter_batch_f_uninit(
    innovations: &[f64],
    nnoise: usize,
    nsim: usize,
    nout: usize,
    burnin: usize,
    g: f64,
    out_f: &mut [MaybeUninit<f64>],
) -> Result<(), CausalityError> {
    if nnoise < 1 || nsim < 1 || nout < 1 || burnin + nout > nnoise {
        return Err(CausalityError::InvalidAr1Dims);
    }
    let total_in = nnoise * nsim;
    let total_out = nout * nsim;

    if total_in >= CAUSALITY_PAR_WORK_THRESHOLD && nsim >= 32 {
        let cols_per_task = (nsim / current_num_threads()).max(16);
        let src = &innovations[..total_in];
        let out_chunks = DisjointChunksMut::new(&mut out_f[..total_out], cols_per_task * nout);
        par_for_each_range(nsim, cols_per_task, &|ci, col0, col1| {
            let in_blk = &src[col0 * nnoise..col1 * nnoise];
            let out_blk = out_chunks.take(ci);
            for (in_col, out_col) in in_blk.chunks(nnoise).zip(out_blk.chunks_mut(nout)) {
                ar1_run_col_uninit(in_col, burnin, nout, g, out_col);
            }
        });
    } else {
        for (in_col, out_col) in innovations[..total_in]
            .chunks(nnoise)
            .zip(out_f[..total_out].chunks_mut(nout))
        {
            ar1_run_col_uninit(in_col, burnin, nout, g, out_col);
        }
    }

    Ok(())
}

/// Row-major (C-order) `(nnoise, nsim)` AR(1) filter writing directly into uninitialized F-order `(nout, nsim)` output.
pub fn ar1_filter_batch_c_to_f_uninit(
    innovations: &[f64],
    nnoise: usize,
    nsim: usize,
    nout: usize,
    burnin: usize,
    g: f64,
    out_f: &mut [MaybeUninit<f64>],
) -> Result<(), CausalityError> {
    if nnoise < 1 || nsim < 1 || nout < 1 || burnin + nout > nnoise {
        return Err(CausalityError::InvalidAr1Dims);
    }
    const TILE: usize = 64;
    let total_in = nnoise * nsim;
    let total_out = nout * nsim;

    let run_tile = |col0: usize, out_blk: &mut [MaybeUninit<f64>]| {
        let b = out_blk.len() / nout;
        let mut state = [0.0_f64; TILE];
        for i in 0..burnin {
            let row = &innovations[i * nsim + col0..i * nsim + col0 + b];
            for c in 0..b {
                state[c] = g * state[c] + row[c];
            }
        }
        for k in 0..nout {
            let i = burnin + k;
            let row = &innovations[i * nsim + col0..i * nsim + col0 + b];
            for c in 0..b {
                let s = g * state[c] + row[c];
                state[c] = s;
                out_blk[c * nout + k].write(s);
            }
        }
    };

    if total_in >= CAUSALITY_PAR_WORK_THRESHOLD && nsim > TILE {
        let out_chunks = DisjointChunksMut::new(&mut out_f[..total_out], TILE * nout);
        par_for_each_range(nsim, TILE, &|ti, col0, _| {
            run_tile(col0, out_chunks.take(ti));
        });
    } else {
        for (ti, out_blk) in out_f[..total_out].chunks_mut(TILE * nout).enumerate() {
            run_tile(ti * TILE, out_blk);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn liang_single_reference(y1: &[f64], y2: &[f64], npt: usize) -> LiangResult {
        let nm = y1.len();
        let n = nm - npt;
        let inv_n = 1.0 / (n as f64);
        let inv_nm1 = 1.0 / ((n - 1) as f64);
        let inv_npt = 1.0 / (npt as f64);
        let mut my1 = 0.0;
        let mut my2 = 0.0;
        let mut mg1 = 0.0;
        for i in 0..n {
            my1 += y1[i];
            my2 += y2[i];
            mg1 += (y1[i + npt] - y1[i]) * inv_npt;
        }
        my1 *= inv_n;
        my2 *= inv_n;
        mg1 *= inv_n;
        let (mut c11, mut c12, mut c22, mut dc11, mut dc21) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let dy1 = y1[i] - my1;
            let dy2 = y2[i] - my2;
            let dg1 = (y1[i + npt] - y1[i]) * inv_npt - mg1;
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
        let det = c11 * c22 - c12 * c12;
        let a11 = (c22 * dc11 - c12 * dc21) / det;
        let a12 = (-c12 * dc11 + c11 * dc21) / det;
        let t21 = (c12 / c11) * (-c12 * dc11 + c11 * dc21) / det;
        let f1 = mg1 - a11 * my1 - a12 * my2;
        let mut q1 = 0.0;
        for i in 0..n {
            let res = (y1[i + npt] - y1[i]) * inv_npt - (f1 + a11 * y1[i] + a12 * y2[i]);
            q1 += res * res;
        }
        let b1 = (q1 * inv_n).sqrt();
        let dh1_noise = (b1 * b1) / (2.0 * c11);
        let z = t21.abs() + a11.abs() + dh1_noise.abs();
        LiangResult {
            t21,
            tau21: t21 / z,
            z,
            dh1_star: a11 / z,
            dh1_noise: dh1_noise / z,
        }
    }

    #[test]
    fn liang_single_and_ar1_smoke() {
        let n = 200usize;
        let y2: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin()).collect();
        let y1: Vec<f64> = (0..n)
            .map(|i| 0.7 * y2[i.saturating_sub(1)] + 0.2 * (i as f64 * 0.23).cos())
            .collect();
        let res = liang_single(&y1, &y2, 1).unwrap();
        let ref_res = liang_single_reference(&y1, &y2, 1);
        assert!((res.t21 - ref_res.t21).abs() < 1e-14);
        assert!((res.tau21 - ref_res.tau21).abs() < 1e-14);
        assert!((res.z - ref_res.z).abs() < 1e-14);

        let innov = vec![1.0_f64; 60 * 40];
        let mut out = Vec::<f64>::with_capacity(10 * 40);
        ar1_filter_batch_f_uninit(
            &innov,
            60,
            40,
            10,
            50,
            0.5,
            &mut out.spare_capacity_mut()[..10 * 40],
        )
        .unwrap();
        // SAFETY: `ar1_filter_batch_f_uninit` initialized all `10 * 40` elements.
        unsafe { out.set_len(10 * 40) };
        assert_eq!(out.len(), 400);
        assert!((out[9] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn liang_batch_c_vs_f_and_ar1_c_vs_f_parity() {
        let (nm, nsim) = (200usize, 137usize);
        let mut y1_f = vec![0.0_f64; nm * nsim];
        let mut y2_f = vec![0.0_f64; nm * nsim];
        let mut y1_c = vec![0.0_f64; nm * nsim];
        let mut y2_c = vec![0.0_f64; nm * nsim];
        for col in 0..nsim {
            for row in 0..nm {
                let v2 = ((row * 3 + col * 7) as f64 * 0.11).sin() + 100.0;
                let v1 = 0.6 * ((row * 3 + col * 7) as f64 * 0.09).cos()
                    + 0.3 * ((row.saturating_sub(1) * 3 + col * 7) as f64 * 0.11).sin()
                    + 50.0;
                y1_f[col * nm + row] = v1;
                y2_f[col * nm + row] = v2;
                y1_c[row * nsim + col] = v1;
                y2_c[row * nsim + col] = v2;
            }
        }
        let mut tf = Vec::<f64>::with_capacity(nsim);
        let mut tauf = Vec::<f64>::with_capacity(nsim);
        liang_batch_f_uninit(
            &y1_f,
            &y2_f,
            nm,
            nsim,
            2,
            &mut tf.spare_capacity_mut()[..nsim],
            &mut tauf.spare_capacity_mut()[..nsim],
        )
        .unwrap();
        // SAFETY: `liang_batch_f_uninit` initialized all `nsim` elements of `tf` and `tauf`.
        unsafe {
            tf.set_len(nsim);
            tauf.set_len(nsim);
        }

        let mut tc = Vec::<f64>::with_capacity(nsim);
        let mut tauc = Vec::<f64>::with_capacity(nsim);
        liang_batch_c_uninit(
            &y1_c,
            &y2_c,
            nm,
            nsim,
            2,
            &mut tc.spare_capacity_mut()[..nsim],
            &mut tauc.spare_capacity_mut()[..nsim],
        )
        .unwrap();
        // SAFETY: `liang_batch_c_uninit` initialized all `nsim` elements of `tc` and `tauc`.
        unsafe {
            tc.set_len(nsim);
            tauc.set_len(nsim);
        }

        for col in 0..nsim {
            let ref_r = liang_single_reference(
                &y1_f[col * nm..(col + 1) * nm],
                &y2_f[col * nm..(col + 1) * nm],
                2,
            );
            assert!((tf[col] - ref_r.t21).abs() < 1e-14);
            assert!((tauf[col] - ref_r.tau21).abs() < 1e-14);
            assert!((tc[col] - tf[col]).abs() < 1e-14);
            assert!((tauc[col] - tauf[col]).abs() < 1e-14);
        }

        // AR(1) C-to-F vs F-to-F parity
        let (nnoise, nout, burnin) = (120usize, 40usize, 50usize);
        let mut inn_f = vec![0.0_f64; nnoise * nsim];
        let mut inn_c = vec![0.0_f64; nnoise * nsim];
        for col in 0..nsim {
            for row in 0..nnoise {
                let v = ((row * 5 + col * 11) as f64 * 0.13).sin();
                inn_f[col * nnoise + row] = v;
                inn_c[row * nsim + col] = v;
            }
        }
        let mut out_f = Vec::<f64>::with_capacity(nout * nsim);
        ar1_filter_batch_f_uninit(
            &inn_f,
            nnoise,
            nsim,
            nout,
            burnin,
            0.72,
            &mut out_f.spare_capacity_mut()[..nout * nsim],
        )
        .unwrap();
        // SAFETY: `ar1_filter_batch_f_uninit` initialized all `nout * nsim` elements.
        unsafe { out_f.set_len(nout * nsim) };
        let mut out_c_to_f = Vec::<f64>::with_capacity(nout * nsim);
        ar1_filter_batch_c_to_f_uninit(
            &inn_c,
            nnoise,
            nsim,
            nout,
            burnin,
            0.72,
            &mut out_c_to_f.spare_capacity_mut()[..nout * nsim],
        )
        .unwrap();
        // SAFETY: `ar1_filter_batch_c_to_f_uninit` initialized all `nout * nsim` elements.
        unsafe { out_c_to_f.set_len(nout * nsim) };
        for i in 0..nout * nsim {
            assert!((out_f[i] - out_c_to_f[i]).abs() < 1e-14);
        }

        // Large-offset and near-deterministic (Pass 3 fallback) parity checks
        let mut y1_off = Vec::with_capacity(nm);
        let mut y2_off = Vec::with_capacity(nm);
        let mut y1_nd = Vec::with_capacity(nm);
        let mut y2_nd = Vec::with_capacity(nm);
        for row in 0..nm {
            let v2_o = (row as f64 * 0.13).sin() + 1e5;
            let v1_o = 0.6 * (row as f64 * 0.23).cos()
                + 0.3 * (row.saturating_sub(1) as f64 * 0.13).sin()
                + 5e4;
            y1_off.push(v1_o);
            y2_off.push(v2_o);

            let v2_n = (row as f64 * 0.13).sin();
            let v1_n = 0.7 * (row.saturating_sub(1) as f64 * 0.13).sin()
                + 1e-4 * (row as f64 * 0.37).cos();
            y1_nd.push(v1_n);
            y2_nd.push(v2_n);
        }
        let r_off = liang_single(&y1_off, &y2_off, 1).unwrap();
        let ref_off = liang_single_reference(&y1_off, &y2_off, 1);
        assert!(
            (r_off.t21 - ref_off.t21).abs() < 1e-12,
            "large-offset t21 diff: {}",
            (r_off.t21 - ref_off.t21).abs()
        );
        assert!(
            (r_off.tau21 - ref_off.tau21).abs() < 1e-13,
            "large-offset tau21 diff: {}",
            (r_off.tau21 - ref_off.tau21).abs()
        );

        let r_nd = liang_single(&y1_nd, &y2_nd, 1).unwrap();
        let ref_nd = liang_single_reference(&y1_nd, &y2_nd, 1);
        assert!(
            (r_nd.t21 - ref_nd.t21).abs() < 1e-14,
            "near-det t21 diff: {}",
            (r_nd.t21 - ref_nd.t21).abs()
        );
        assert!(
            (r_nd.tau21 - ref_nd.tau21).abs() < 1e-14,
            "near-det tau21 diff: {}",
            (r_nd.tau21 - ref_nd.tau21).abs()
        );
    }
}
