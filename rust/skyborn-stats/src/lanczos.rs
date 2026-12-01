//! Duchon (1979) Lanczos-windowed sinc filter weights and 1D/2D/3D reflect & periodic convolutions.

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LanczosError {
    WindowTooSmall = 1,
    WindowEven = 2,
    CutoffOutOfRange = 3,
    WeightNormFailed = 4,
    InvalidPassType = 5,
}

/// Compute normalized Duchon (1979) Lanczos low-pass (`pass_type == 1`) or high-pass (`2`) weights.
pub fn compute_lanczos_weights(
    cutoff_freq: f64,
    nwt: usize,
    pass_type: i32,
) -> Result<Vec<f64>, LanczosError> {
    if nwt < 3 {
        return Err(LanczosError::WindowTooSmall);
    }
    if nwt % 2 == 0 {
        return Err(LanczosError::WindowEven);
    }
    if cutoff_freq <= 0.0 || cutoff_freq >= 0.5 {
        return Err(LanczosError::CutoffOutOfRange);
    }

    let mwt = (nwt - 1) / 2;
    let fcon = 2.0 * cutoff_freq;
    let mwt_f = mwt as f64;
    let mut weights = vec![0.0_f64; nwt];

    for (idx, w) in weights.iter_mut().enumerate() {
        let k = (idx as isize) - (mwt as isize);
        if k == 0 {
            *w = fcon;
        } else {
            let x = k as f64;
            let fact = (fcon * PI * x).sin() / (PI * x);
            let pxm = PI * x / mwt_f;
            let sigma = pxm.sin() / pxm;
            *w = fact * sigma;
        }
    }

    let sumw: f64 = weights.iter().sum();
    if sumw.abs() <= 1.0e-10 {
        return Err(LanczosError::WeightNormFailed);
    }
    let inv = 1.0 / sumw;
    for w in &mut weights {
        *w *= inv;
    }

    match pass_type {
        1 => Ok(weights),
        2 => {
            for w in &mut weights {
                *w = -*w;
            }
            weights[mwt] += 1.0;
            Ok(weights)
        }
        _ => Err(LanczosError::InvalidPassType),
    }
}

#[inline(always)]
fn reflect_index(k: isize, n: usize) -> usize {
    if k < 0 {
        ((-k) as usize).min(n - 1)
    } else if (k as usize) >= n {
        let rem = (2 * (n as isize) - 2 - k).max(0) as usize;
        rem.min(n - 1)
    } else {
        k as usize
    }
}

/// Apply 1D Lanczos filter with mirror/reflect boundaries (`idx = |k|` at 0, `2n-2-k` at `n-1`).
pub fn apply_filter_1d(data: &[f64], weights: &[f64], out: &mut [f64]) {
    let n = data.len();
    let nwt = weights.len();
    let mwt = ((nwt - 1) / 2) as isize;
    if n == 0 || nwt == 0 {
        return;
    }

    let do_range = |start: usize, dst: &mut [f64]| {
        for (off, out_val) in dst.iter_mut().enumerate() {
            let i = start + off;
            let mut acc = 0.0_f64;
            let ii = i as isize;
            if ii >= mwt && ii + mwt < n as isize {
                let base = (ii - mwt) as usize;
                for (wj, &w) in weights.iter().enumerate() {
                    acc += data[base + wj] * w;
                }
            } else {
                for (wj, &w) in weights.iter().enumerate() {
                    let k = ii + (wj as isize) - mwt;
                    acc += data[reflect_index(k, n)] * w;
                }
            }
            *out_val = acc;
        }
    };

    if n * nwt >= PAR_WORK_THRESHOLD * 4 {
        let chunk = (n / rayon::current_num_threads().max(1)).max(256);
        out[..n]
            .par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(ci, dst)| {
                let s = ci * chunk;
                do_range(s, dst);
            });
    } else {
        do_range(0, &mut out[..n]);
    }
}

/// Apply 1D Lanczos filter with periodic boundaries.
pub fn apply_filter_1d_periodic(data: &[f64], weights: &[f64], out: &mut [f64]) {
    let n = data.len();
    let nwt = weights.len();
    let mwt = ((nwt - 1) / 2) as isize;
    if n == 0 || nwt == 0 {
        return;
    }

    let do_range = |start: usize, dst: &mut [f64]| {
        for (off, out_val) in dst.iter_mut().enumerate() {
            let i = start + off;
            let ii = i as isize;
            let mut acc = 0.0_f64;
            if ii >= mwt && ii + mwt < n as isize {
                let base = (ii - mwt) as usize;
                for (wj, &w) in weights.iter().enumerate() {
                    acc += data[base + wj] * w;
                }
            } else {
                for (wj, &w) in weights.iter().enumerate() {
                    let idx = (ii + (wj as isize) - mwt).rem_euclid(n as isize) as usize;
                    acc += data[idx] * w;
                }
            }
            *out_val = acc;
        }
    };

    if n * nwt >= PAR_WORK_THRESHOLD * 4 {
        let chunk = (n / rayon::current_num_threads().max(1)).max(256);
        out[..n]
            .par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(ci, dst)| do_range(ci * chunk, dst));
    } else {
        do_range(0, &mut out[..n]);
    }
}

/// Batched C-order `(nseries, n)` 1D filter with `rayon` over independent series.
pub fn apply_filter_1d_batch(
    data: &[f64],
    nseries: usize,
    n: usize,
    weights: &[f64],
    periodic: bool,
    out: &mut [f64],
) {
    let par = nseries >= 2 && nseries * n * weights.len() >= PAR_WORK_THRESHOLD;
    let run_one = |(src, dst): (&[f64], &mut [f64])| {
        if periodic {
            apply_filter_1d_periodic(src, weights, dst);
        } else {
            apply_filter_1d(src, weights, dst);
        }
    };
    if par {
        data[..nseries * n]
            .par_chunks(n)
            .zip(out[..nseries * n].par_chunks_mut(n))
            .for_each(run_one);
    } else {
        for pair in data[..nseries * n]
            .chunks(n)
            .zip(out[..nseries * n].chunks_mut(n))
        {
            run_one(pair);
        }
    }
}

/// Filter column-major `temp_in(ny, nx)` into C/strided or F-order axis pass.
/// Specifically handles column-major `(ny, nx)`: axis `y` (stride 1, len `ny`), then axis `x` (stride `ny`, len `nx`).
pub fn apply_filter_2d_f(
    data: &[f64],
    ny: usize,
    nx: usize,
    weights_y: &[f64],
    weights_x: &[f64],
    filtered: &mut [f64],
) {
    let mut temp = vec![0.0_f64; ny * nx];
    let wy = weights_y.len();
    let mwy = ((wy - 1) / 2) as isize;
    let wx = weights_x.len();
    let mwx = ((wx - 1) / 2) as isize;

    // Pass 1: filter along y (contiguous columns of length ny)
    let pass_y = |(src_col, tmp_col): (&[f64], &mut [f64])| {
        for i in 0..ny {
            let mut acc = 0.0_f64;
            let ii = i as isize;
            for (wj, &w) in weights_y.iter().enumerate() {
                acc += src_col[reflect_index(ii + (wj as isize) - mwy, ny)] * w;
            }
            tmp_col[i] = acc;
        }
    };
    if nx >= 2 && ny * nx >= PAR_WORK_THRESHOLD {
        data[..ny * nx]
            .par_chunks(ny)
            .zip(temp.par_chunks_mut(ny))
            .for_each(pass_y);
    } else {
        for pair in data[..ny * nx].chunks(ny).zip(temp.chunks_mut(ny)) {
            pass_y(pair);
        }
    }

    // Pass 2: filter along x (write column by column into `filtered` using parallel j-chunks)
    let pass_x = |(j, dst_col): (usize, &mut [f64])| {
        let jj = j as isize;
        for i in 0..ny {
            let mut acc = 0.0_f64;
            for (wj, &w) in weights_x.iter().enumerate() {
                let x_idx = reflect_index(jj + (wj as isize) - mwx, nx);
                acc += temp[x_idx * ny + i] * w;
            }
            dst_col[i] = acc;
        }
    };
    if nx >= 2 && ny * nx >= PAR_WORK_THRESHOLD {
        filtered[..ny * nx]
            .par_chunks_mut(ny)
            .enumerate()
            .for_each(pass_x);
    } else {
        for pair in filtered[..ny * nx].chunks_mut(ny).enumerate() {
            pass_x(pair);
        }
    }
}

/// Filter column-major `data(nz, ny, nx)` along `z`, `y`, and `x` axes with reflect boundaries.
#[allow(clippy::too_many_arguments)]
pub fn apply_filter_3d_f(
    data: &[f64],
    nz: usize,
    ny: usize,
    nx: usize,
    weights_z: &[f64],
    weights_y: &[f64],
    weights_x: &[f64],
    filtered: &mut [f64],
) {
    let total = nz * ny * nx;
    let mut temp1 = vec![0.0_f64; total];
    let mut temp2 = vec![0.0_f64; total];
    let mwz = ((weights_z.len() - 1) / 2) as isize;
    let mwy = ((weights_y.len() - 1) / 2) as isize;
    let mwx = ((weights_x.len() - 1) / 2) as isize;
    let plane_zy = nz * ny;

    // Pass 1: z (contiguous length nz)
    let pass_z = |(src_col, dst_col): (&[f64], &mut [f64])| {
        for k in 0..nz {
            let mut acc = 0.0_f64;
            let kk = k as isize;
            for (wj, &w) in weights_z.iter().enumerate() {
                acc += src_col[reflect_index(kk + (wj as isize) - mwz, nz)] * w;
            }
            dst_col[k] = acc;
        }
    };
    if ny * nx >= 2 && total >= PAR_WORK_THRESHOLD {
        data[..total]
            .par_chunks(nz)
            .zip(temp1.par_chunks_mut(nz))
            .for_each(pass_z);
    } else {
        for pair in data[..total].chunks(nz).zip(temp1.chunks_mut(nz)) {
            pass_z(pair);
        }
    }

    // Pass 2: y (per x-plane temp2[:, :, j])
    let pass_y = |(j, dst_plane): (usize, &mut [f64])| {
        let src_plane = &temp1[j * plane_zy..(j + 1) * plane_zy];
        for i in 0..ny {
            let ii = i as isize;
            let dst_col = &mut dst_plane[i * nz..(i + 1) * nz];
            dst_col.fill(0.0);
            for (wj, &w) in weights_y.iter().enumerate() {
                let yi = reflect_index(ii + (wj as isize) - mwy, ny);
                let src_col = &src_plane[yi * nz..(yi + 1) * nz];
                for k in 0..nz {
                    dst_col[k] += src_col[k] * w;
                }
            }
        }
    };
    if nx >= 2 && total >= PAR_WORK_THRESHOLD {
        temp2.par_chunks_mut(plane_zy).enumerate().for_each(pass_y);
    } else {
        for pair in temp2.chunks_mut(plane_zy).enumerate() {
            pass_y(pair);
        }
    }

    // Pass 3: x (write plane by plane)
    let pass_x = |(j, dst_plane): (usize, &mut [f64])| {
        let jj = j as isize;
        dst_plane.fill(0.0);
        for (wj, &w) in weights_x.iter().enumerate() {
            let xj = reflect_index(jj + (wj as isize) - mwx, nx);
            let src_plane = &temp2[xj * plane_zy..(xj + 1) * plane_zy];
            for (d, &s) in dst_plane.iter_mut().zip(src_plane.iter()) {
                *d += s * w;
            }
        }
    };
    if nx >= 2 && total >= PAR_WORK_THRESHOLD {
        filtered[..total]
            .par_chunks_mut(plane_zy)
            .enumerate()
            .for_each(pass_x);
    } else {
        for pair in filtered[..total].chunks_mut(plane_zy).enumerate() {
            pass_x(pair);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanczos_weights_and_constant_preservation() {
        let w_lp = compute_lanczos_weights(0.1, 11, 1).unwrap();
        assert!((w_lp.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        let w_hp = compute_lanczos_weights(0.1, 11, 2).unwrap();
        assert!(w_hp.iter().sum::<f64>().abs() < 1e-14);

        let ones = vec![3.25_f64; 40];
        let mut out = vec![0.0_f64; 40];
        apply_filter_1d(&ones, &w_lp, &mut out);
        for &v in &out {
            assert!((v - 3.25).abs() < 1e-14);
        }
        apply_filter_1d_periodic(&ones, &w_lp, &mut out);
        for &v in &out {
            assert!((v - 3.25).abs() < 1e-14);
        }
    }
}
