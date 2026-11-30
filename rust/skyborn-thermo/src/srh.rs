//! Pure-Rust Storm-Relative Helicity (SRH) kernels.
//!
//! Preserves 1:1 numerical parity with `src/skybornbackend/calc/srh/fortran/srh.f90`
//! (AGL height conversion, ascending sort, boundary interpolation with `NaN` outside
//! `[h_min, h_max]`, and sign-split hodograph cross-product integration).

use std::mem::MaybeUninit;

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

const STACK_LEVELS: usize = 256;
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

/// Borrowed 3D `(nlev, nlat, nlon)` `float64` grid layout for zero-copy column access.
#[derive(Clone, Copy, Debug)]
pub enum GridInput3D<'a> {
    /// Fortran-contiguous `(nlev, nlat, nlon)`: level `k` is fastest; column `i * nlat + j` is contiguous.
    Fortran(&'a [f64]),
    /// C-contiguous `(nlev, nlat, nlon)`: longitude `i` is fastest; `(k, j, i)` is at `k * nlat * nlon + j * nlon + i`.
    COrder(&'a [f64]),
}

impl<'a> GridInput3D<'a> {
    #[inline]
    fn expected_len(self, nlev: usize, nlat: usize, nlon: usize) -> Option<usize> {
        nlev.checked_mul(nlat)?.checked_mul(nlon)
    }

    #[inline]
    fn slice_len(self) -> usize {
        match self {
            Self::Fortran(s) | Self::COrder(s) => s.len(),
        }
    }
}

#[inline]
fn interp_linear(z: f64, h: &[f64], val: &[f64]) -> f64 {
    let m = h.len();
    if m < 2 || z < h[0] || z > h[m - 1] {
        return f64::NAN;
    }
    if z == h[0] {
        return val[0];
    }
    for i in 0..m - 1 {
        if h[i] <= z && z <= h[i + 1] {
            if (h[i + 1] - h[i]).abs() < 1.0e-12 {
                return val[i];
            } else {
                let w = (z - h[i]) / (h[i + 1] - h[i]);
                return val[i] + w * (val[i + 1] - val[i]);
            }
        }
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
    depth_m: f64,
    bottom_m: f64,
    storm_u_ms: f64,
    storm_v_ms: f64,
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

    let top_m = bottom_m + depth_m;
    let mut n_lay = 0usize;
    for &hv in h.iter() {
        if hv >= bottom_m && hv <= top_m {
            h_lay[n_lay] = hv;
            n_lay += 1;
        }
    }

    let mut has_bottom = false;
    let mut has_top = false;
    for &hz in &h_lay[..n_lay] {
        if hz == bottom_m {
            has_bottom = true;
        }
        if hz == top_m {
            has_top = true;
        }
    }
    if !has_bottom {
        insert_bound(&mut n_lay, h_lay, bottom_m);
    }
    if !has_top {
        insert_bound(&mut n_lay, h_lay, top_m);
    }

    for k in 0..n_lay {
        u_lay[k] = interp_linear(h_lay[k], h, u) - storm_u_ms;
        v_lay[k] = interp_linear(h_lay[k], h, v) - storm_v_ms;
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
fn filter_finite_grid_col(
    nlev: usize,
    nlat: usize,
    nlon: usize,
    col_f: usize,
    height: GridInput3D<'_>,
    u: GridInput3D<'_>,
    v: GridInput3D<'_>,
    h_out: &mut [f64],
    u_out: &mut [f64],
    v_out: &mut [f64],
) -> usize {
    if let (GridInput3D::Fortran(hs), GridInput3D::Fortran(us), GridInput3D::Fortran(vs)) =
        (height, u, v)
    {
        let start = col_f * nlev;
        let end = start + nlev;
        return filter_finite_slices(&hs[start..end], &us[start..end], &vs[start..end], h_out, u_out, v_out);
    }

    let ncols = nlat * nlon;
    let i = col_f / nlat;
    let j = col_f - i * nlat;
    let col_c = j * nlon + i;
    let f_base = col_f * nlev;

    let mut m = 0usize;
    for k in 0..nlev {
        let hv = match height {
            GridInput3D::Fortran(s) => s[f_base + k],
            GridInput3D::COrder(s) => s[k * ncols + col_c],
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
            depth_m,
            bottom_m,
            storm_u_ms,
            storm_v_ms,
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
            depth_m,
            bottom_m,
            storm_u_ms,
            storm_v_ms,
        ))
    }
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
    let expected = height
        .expected_len(nlev, nlat, nlon)
        .ok_or_else(|| "grid dimensions overflow".to_string())?;
    if height.slice_len() != expected || u.slice_len() != expected || v.slice_len() != expected {
        return Err("height, u, and v must share a shape".to_string());
    }
    let ncols = nlat * nlon;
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

    let work_elems = nlev.saturating_mul(ncols);
    if work_elems >= PAR_WORK_THRESHOLD {
        let threads = rayon::current_num_threads().max(1);
        let chunk_cols = (ncols / (threads * 4)).clamp(64, 512);
        if nlev <= STACK_LEVELS {
            (
                pos_out.par_chunks_mut(chunk_cols),
                neg_out.par_chunks_mut(chunk_cols),
                tot_out.par_chunks_mut(chunk_cols),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(chunk_idx, (p_ch, n_ch, t_ch))| {
                    let mut h_buf = [0.0; STACK_LEVELS];
                    let mut u_buf = [0.0; STACK_LEVELS];
                    let mut v_buf = [0.0; STACK_LEVELS];
                    let mut h_lay = [0.0; STACK_LAY_LEVELS];
                    let mut u_lay = [0.0; STACK_LAY_LEVELS];
                    let mut v_lay = [0.0; STACK_LAY_LEVELS];
                    let base_col = chunk_idx * chunk_cols;
                    for offset in 0..p_ch.len() {
                        let m = filter_finite_grid_col(
                            nlev,
                            nlat,
                            nlon,
                            base_col + offset,
                            height,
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
                            depth_m,
                            bottom_m,
                            storm_u_ms,
                            storm_v_ms,
                        );
                        p_ch[offset].write(res.pos);
                        n_ch[offset].write(res.neg);
                        t_ch[offset].write(res.total);
                    }
                });
        } else {
            let lay_cap = 2 * nlev + 2;
            (
                pos_out.par_chunks_mut(chunk_cols),
                neg_out.par_chunks_mut(chunk_cols),
                tot_out.par_chunks_mut(chunk_cols),
            )
                .into_par_iter()
                .enumerate()
                .for_each_init(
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
                    |(h_buf, u_buf, v_buf, h_lay, u_lay, v_lay), (chunk_idx, (p_ch, n_ch, t_ch))| {
                        let base_col = chunk_idx * chunk_cols;
                        for offset in 0..p_ch.len() {
                            let m = filter_finite_grid_col(
                                nlev,
                                nlat,
                                nlon,
                                base_col + offset,
                                height,
                                u,
                                v,
                                h_buf,
                                u_buf,
                                v_buf,
                            );
                            let res = srh_from_clean(
                                &mut h_buf[..m],
                                &mut u_buf[..m],
                                &mut v_buf[..m],
                                &mut h_lay[..2 * m + 2],
                                &mut u_lay[..2 * m + 2],
                                &mut v_lay[..2 * m + 2],
                                depth_m,
                                bottom_m,
                                storm_u_ms,
                                storm_v_ms,
                            );
                            p_ch[offset].write(res.pos);
                            n_ch[offset].write(res.neg);
                            t_ch[offset].write(res.total);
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
            let m = filter_finite_grid_col(
                nlev,
                nlat,
                nlon,
                col_f,
                height,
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
                depth_m,
                bottom_m,
                storm_u_ms,
                storm_v_ms,
            );
            pos_out[col_f].write(res.pos);
            neg_out[col_f].write(res.neg);
            tot_out[col_f].write(res.total);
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
            let m = filter_finite_grid_col(
                nlev,
                nlat,
                nlon,
                col_f,
                height,
                u,
                v,
                &mut h_buf,
                &mut u_buf,
                &mut v_buf,
            );
            let res = srh_from_clean(
                &mut h_buf[..m],
                &mut u_buf[..m],
                &mut v_buf[..m],
                &mut h_lay[..2 * m + 2],
                &mut u_lay[..2 * m + 2],
                &mut v_lay[..2 * m + 2],
                depth_m,
                bottom_m,
                storm_u_ms,
                storm_v_ms,
            );
            pos_out[col_f].write(res.pos);
            neg_out[col_f].write(res.neg);
            tot_out[col_f].write(res.total);
        }
    }

    Ok(())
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
            let pf = unsafe { pos_f[idx].assume_init() };
            let pc = unsafe { pos_c[idx].assume_init() };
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
