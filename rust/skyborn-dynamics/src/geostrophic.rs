//! Pure-Rust geostrophic wind kernels (`z2geouv`, `z2geouv_3d`, `z2geouv_4d`, `zuvnew`, `z2guv`).
//!
//! Direct port of `z2geouv.f90` using Fortran column-major `(nlat, mlon, ...)` layout
//! with zero `O(nlat * mlon)` scratch allocations, precomputed latitude trigonometry,
//! and coarse `rayon` parallelism.

use std::mem::MaybeUninit;

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

/// Standard gravity used in the NCL/Fortran geostrophic wind kernel [m s^-2].
const GR: f64 = 9.80616;
/// Earth's angular velocity [rad s^-1].
const OMEGA: f64 = 7.292e-5;
/// Mean Earth radius used in the NCL/Fortran geostrophic wind kernel [m].
const RE: f64 = 6_371_220.0;
/// Degrees-to-radians conversion factor.
const RAD: f64 = std::f64::consts::PI / 180.0;
/// `g / (2 * omega)` factor.
const GR_OVER_TWO_OMEGA: f64 = GR / (2.0 * OMEGA);

mod private {
    use std::mem::MaybeUninit;

    pub trait OutSlot: Send {
        fn write(&mut self, val: f64);
    }

    impl OutSlot for f64 {
        #[inline(always)]
        fn write(&mut self, val: f64) {
            *self = val;
        }
    }

    impl OutSlot for MaybeUninit<f64> {
        #[inline(always)]
        fn write(&mut self, val: f64) {
            self.write(val);
        }
    }
}

use private::OutSlot;

#[inline(always)]
fn is_missing(val: f64, zmsg: f64) -> bool {
    if zmsg.is_nan() {
        val.is_nan()
    } else {
        val == zmsg
    }
}

#[inline]
fn fill_all<S: OutSlot>(buf: &mut [S], val: f64) {
    for slot in buf.iter_mut() {
        slot.write(val);
    }
}

/// Precomputed per-latitude Coriolis and metric grid factors for a `(nlat, mlon)` grid.
#[derive(Clone, Debug)]
pub struct GeostrophicGrid {
    nlat: usize,
    mlon: usize,
    iopt: i32,
    flip_lat: bool,
    gf: Vec<f64>,
    inv_dx: Vec<f64>,
    inv_dy: Vec<f64>,
    valid_lat: Vec<bool>,
}

impl GeostrophicGrid {
    /// Precompute per-latitude geostrophic factors for `glon` and `glat`.
    ///
    /// When `flip_lat` is `true`, latitude is traversed in reversed order (matching `zuvnew`).
    pub fn new(glon: &[f64], glat: &[f64], iopt: i32, flip_lat: bool) -> Result<Self, String> {
        let nlat = glat.len();
        let mlon = glon.len();
        if nlat < 2 || mlon < 2 {
            return Ok(Self {
                nlat,
                mlon,
                iopt,
                flip_lat,
                gf: Vec::new(),
                inv_dx: Vec::new(),
                inv_dy: Vec::new(),
                valid_lat: Vec::new(),
            });
        }

        let rr = RE * RAD;
        let dlon = rr * (glon[1] - glon[0]);
        let dlon2 = 2.0 * dlon;

        let mut gf = Vec::with_capacity(nlat);
        let mut inv_dx = Vec::with_capacity(nlat);
        let mut inv_dy = Vec::with_capacity(nlat);
        let mut valid_lat = Vec::with_capacity(nlat);

        let lat_at = |nl: usize| -> f64 {
            if flip_lat {
                glat[nlat - 1 - nl]
            } else {
                glat[nl]
            }
        };

        for nl in 0..nlat {
            let lat = lat_at(nl);
            let abs_lat = lat.abs();
            let valid = (lat != 0.0) && (abs_lat <= 89.999);
            valid_lat.push(valid);
            if valid {
                let sin_lat = (lat * RAD).sin();
                let cos_lat = (lat * RAD).cos();
                gf.push(GR_OVER_TWO_OMEGA / sin_lat);
                let dx = dlon2 * cos_lat;
                if dx != 0.0 {
                    inv_dx.push(1.0 / dx);
                } else {
                    inv_dx.push(0.0);
                }
            } else {
                gf.push(0.0);
                inv_dx.push(0.0);
            }
        }

        if lat_at(0) < -89.999 {
            inv_dx[0] = 0.0;
        }
        if lat_at(nlat - 1) > 89.999 {
            inv_dx[nlat - 1] = 0.0;
        }

        inv_dy.push(1.0 / ((lat_at(1) - lat_at(0)) * rr));
        for nl in 1..(nlat - 1) {
            inv_dy.push(1.0 / ((lat_at(nl + 1) - lat_at(nl - 1)) * rr));
        }
        inv_dy.push(1.0 / ((lat_at(nlat - 1) - lat_at(nlat - 2)) * rr));

        Ok(Self {
            nlat,
            mlon,
            iopt,
            flip_lat,
            gf,
            inv_dx,
            inv_dy,
            valid_lat,
        })
    }

    /// Number of latitude points.
    #[inline]
    pub fn nlat(&self) -> usize {
        self.nlat
    }

    /// Number of longitude points.
    #[inline]
    pub fn mlon(&self) -> usize {
        self.mlon
    }

    /// Returns `true` when either horizontal dimension is `< 2` (outputs are filled with `zmsg`).
    #[inline]
    pub fn is_degenerate(&self) -> bool {
        self.nlat < 2 || self.mlon < 2
    }

    #[inline(always)]
    fn zonal_neighbors(&self, ml: usize) -> (usize, usize, bool) {
        let ml_prev = if ml > 0 {
            ml - 1
        } else if self.iopt == 1 {
            self.mlon - 1
        } else {
            0
        };
        let ml_next = if ml + 1 < self.mlon {
            ml + 1
        } else if self.iopt == 1 {
            0
        } else {
            self.mlon - 1
        };
        let is_boundary = self.iopt != 1 && (ml == 0 || ml == self.mlon - 1);
        (ml_prev, ml_next, is_boundary)
    }

    #[inline(always)]
    fn eval_column_from_cols(
        &self,
        ml: usize,
        z_prev_col: &[f64],
        z_col: &[f64],
        z_next_col: &[f64],
        zmsg: f64,
        ug_col: &mut [impl OutSlot],
        vg_col: &mut [impl OutSlot],
    ) {
        let nlat = self.nlat;
        let is_zonal_boundary = self.iopt != 1 && (ml == 0 || ml == self.mlon - 1);

        if !self.flip_lat {
            for nl in 0..nlat {
                if !self.valid_lat[nl] {
                    ug_col[nl].write(zmsg);
                    vg_col[nl].write(zmsg);
                    continue;
                }
                let nl_prev = if nl > 0 { nl - 1 } else { 0 };
                let nl_next = if nl + 1 < nlat { nl + 1 } else { nlat - 1 };

                let z_up = z_col[nl_next];
                let z_dn = z_col[nl_prev];
                let z_rt = z_next_col[nl];
                let z_lt = z_prev_col[nl];

                let u = if !is_missing(z_up, zmsg) && !is_missing(z_dn, zmsg) {
                    -self.gf[nl] * (z_up - z_dn) * self.inv_dy[nl]
                } else {
                    zmsg
                };
                let mut v = if !is_missing(z_rt, zmsg) && !is_missing(z_lt, zmsg) {
                    self.gf[nl] * (z_rt - z_lt) * self.inv_dx[nl]
                } else {
                    zmsg
                };
                if is_zonal_boundary && !is_missing(v, zmsg) {
                    v *= 2.0;
                }
                ug_col[nl].write(u);
                vg_col[nl].write(v);
            }
        } else {
            for orig_nl in 0..nlat {
                let nl = nlat - 1 - orig_nl;
                if !self.valid_lat[nl] {
                    ug_col[orig_nl].write(zmsg);
                    vg_col[orig_nl].write(zmsg);
                    continue;
                }
                // In flipped coordinates, nl+1 corresponds to orig_nl-1 (clamped at 0),
                // and nl-1 corresponds to orig_nl+1 (clamped at nlat-1).
                let orig_nl_next = if orig_nl > 0 { orig_nl - 1 } else { 0 };
                let orig_nl_prev = if orig_nl + 1 < nlat {
                    orig_nl + 1
                } else {
                    nlat - 1
                };

                let z_up = z_col[orig_nl_next];
                let z_dn = z_col[orig_nl_prev];
                let z_rt = z_next_col[orig_nl];
                let z_lt = z_prev_col[orig_nl];

                let u = if !is_missing(z_up, zmsg) && !is_missing(z_dn, zmsg) {
                    -self.gf[nl] * (z_up - z_dn) * self.inv_dy[nl]
                } else {
                    zmsg
                };
                let mut v = if !is_missing(z_rt, zmsg) && !is_missing(z_lt, zmsg) {
                    self.gf[nl] * (z_rt - z_lt) * self.inv_dx[nl]
                } else {
                    zmsg
                };
                if is_zonal_boundary && !is_missing(v, zmsg) {
                    v *= 2.0;
                }
                ug_col[orig_nl].write(u);
                vg_col[orig_nl].write(v);
            }
        }
    }

    fn eval_f_slice<S: OutSlot>(
        &self,
        z: &[f64],
        zmsg: f64,
        ug: &mut [S],
        vg: &mut [S],
        allow_col_par: bool,
    ) {
        if self.is_degenerate() {
            fill_all(ug, zmsg);
            fill_all(vg, zmsg);
            return;
        }
        let nlat = self.nlat;
        let mlon = self.mlon;
        let total = nlat * mlon;

        if allow_col_par && total >= PAR_WORK_THRESHOLD && mlon >= 2 {
            let cols_per_chunk = (PAR_WORK_THRESHOLD / nlat).clamp(1, mlon);
            let chunk_elems = cols_per_chunk * nlat;
            ug.par_chunks_mut(chunk_elems)
                .zip(vg.par_chunks_mut(chunk_elems))
                .enumerate()
                .for_each(|(chunk_idx, (ug_chunk, vg_chunk))| {
                    let ml_start = chunk_idx * cols_per_chunk;
                    let chunk_cols = ug_chunk.len() / nlat;
                    for local_ml in 0..chunk_cols {
                        let ml = ml_start + local_ml;
                        let (ml_prev, ml_next, _) = self.zonal_neighbors(ml);
                        let z_prev_col = &z[ml_prev * nlat..(ml_prev + 1) * nlat];
                        let z_col = &z[ml * nlat..(ml + 1) * nlat];
                        let z_next_col = &z[ml_next * nlat..(ml_next + 1) * nlat];
                        let off = local_ml * nlat;
                        self.eval_column_from_cols(
                            ml,
                            z_prev_col,
                            z_col,
                            z_next_col,
                            zmsg,
                            &mut ug_chunk[off..off + nlat],
                            &mut vg_chunk[off..off + nlat],
                        );
                    }
                });
        } else {
            for ml in 0..mlon {
                let (ml_prev, ml_next, _) = self.zonal_neighbors(ml);
                let z_prev_col = &z[ml_prev * nlat..(ml_prev + 1) * nlat];
                let z_col = &z[ml * nlat..(ml + 1) * nlat];
                let z_next_col = &z[ml_next * nlat..(ml_next + 1) * nlat];
                let off = ml * nlat;
                self.eval_column_from_cols(
                    ml,
                    z_prev_col,
                    z_col,
                    z_next_col,
                    zmsg,
                    &mut ug[off..off + nlat],
                    &mut vg[off..off + nlat],
                );
            }
        }
    }

    /// Evaluate a single `(nlat, mlon)` slice from an arbitrary strided reader `z_at(nl, ml)`
    /// directly into uninitialized Fortran-order `(ug, vg)` buffers.
    ///
    /// When `allow_col_par` is `true` and `nlat * mlon >= PAR_WORK_THRESHOLD`, columns are
    /// evaluated in parallel across `rayon` threads.
    pub fn eval_strided_uninit<F>(
        &self,
        z_at: F,
        zmsg: f64,
        ug: &mut [MaybeUninit<f64>],
        vg: &mut [MaybeUninit<f64>],
        allow_col_par: bool,
    ) where
        F: Fn(usize, usize) -> f64 + Sync,
    {
        if self.is_degenerate() {
            fill_all(ug, zmsg);
            fill_all(vg, zmsg);
            return;
        }
        let nlat = self.nlat;
        let mlon = self.mlon;
        let total = nlat * mlon;

        let run_col = |ml: usize, ug_col: &mut [MaybeUninit<f64>], vg_col: &mut [MaybeUninit<f64>]| {
            let (ml_prev, ml_next, is_zonal_boundary) = self.zonal_neighbors(ml);
            if !self.flip_lat {
                for nl in 0..nlat {
                    if !self.valid_lat[nl] {
                        ug_col[nl].write(zmsg);
                        vg_col[nl].write(zmsg);
                        continue;
                    }
                    let nl_prev = if nl > 0 { nl - 1 } else { 0 };
                    let nl_next = if nl + 1 < nlat { nl + 1 } else { nlat - 1 };

                    let z_up = z_at(nl_next, ml);
                    let z_dn = z_at(nl_prev, ml);
                    let z_rt = z_at(nl, ml_next);
                    let z_lt = z_at(nl, ml_prev);

                    let u = if !is_missing(z_up, zmsg) && !is_missing(z_dn, zmsg) {
                        -self.gf[nl] * (z_up - z_dn) * self.inv_dy[nl]
                    } else {
                        zmsg
                    };
                    let mut v = if !is_missing(z_rt, zmsg) && !is_missing(z_lt, zmsg) {
                        self.gf[nl] * (z_rt - z_lt) * self.inv_dx[nl]
                    } else {
                        zmsg
                    };
                    if is_zonal_boundary && !is_missing(v, zmsg) {
                        v *= 2.0;
                    }
                    ug_col[nl].write(u);
                    vg_col[nl].write(v);
                }
            } else {
                for orig_nl in 0..nlat {
                    let nl = nlat - 1 - orig_nl;
                    if !self.valid_lat[nl] {
                        ug_col[orig_nl].write(zmsg);
                        vg_col[orig_nl].write(zmsg);
                        continue;
                    }
                    let orig_nl_next = if orig_nl > 0 { orig_nl - 1 } else { 0 };
                    let orig_nl_prev = if orig_nl + 1 < nlat {
                        orig_nl + 1
                    } else {
                        nlat - 1
                    };

                    let z_up = z_at(orig_nl_next, ml);
                    let z_dn = z_at(orig_nl_prev, ml);
                    let z_rt = z_at(orig_nl, ml_next);
                    let z_lt = z_at(orig_nl, ml_prev);

                    let u = if !is_missing(z_up, zmsg) && !is_missing(z_dn, zmsg) {
                        -self.gf[nl] * (z_up - z_dn) * self.inv_dy[nl]
                    } else {
                        zmsg
                    };
                    let mut v = if !is_missing(z_rt, zmsg) && !is_missing(z_lt, zmsg) {
                        self.gf[nl] * (z_rt - z_lt) * self.inv_dx[nl]
                    } else {
                        zmsg
                    };
                    if is_zonal_boundary && !is_missing(v, zmsg) {
                        v *= 2.0;
                    }
                    ug_col[orig_nl].write(u);
                    vg_col[orig_nl].write(v);
                }
            }
        };

        if allow_col_par && total >= PAR_WORK_THRESHOLD && mlon >= 2 {
            let cols_per_chunk = (PAR_WORK_THRESHOLD / nlat).clamp(1, mlon);
            let chunk_elems = cols_per_chunk * nlat;
            ug.par_chunks_mut(chunk_elems)
                .zip(vg.par_chunks_mut(chunk_elems))
                .enumerate()
                .for_each(|(chunk_idx, (ug_chunk, vg_chunk))| {
                    let ml_start = chunk_idx * cols_per_chunk;
                    let chunk_cols = ug_chunk.len() / nlat;
                    for local_ml in 0..chunk_cols {
                        let off = local_ml * nlat;
                        run_col(
                            ml_start + local_ml,
                            &mut ug_chunk[off..off + nlat],
                            &mut vg_chunk[off..off + nlat],
                        );
                    }
                });
        } else {
            for ml in 0..mlon {
                let off = ml * nlat;
                run_col(ml, &mut ug[off..off + nlat], &mut vg[off..off + nlat]);
            }
        }
    }
}

fn validate_2d_dims(
    z_len: usize,
    ug_len: usize,
    vg_len: usize,
    nlat: usize,
    mlon: usize,
    glon: &[f64],
    glat: &[f64],
) -> Result<(), String> {
    if glon.len() != mlon {
        return Err(format!(
            "glon length ({}) does not match mlon ({mlon})",
            glon.len()
        ));
    }
    if glat.len() != nlat {
        return Err(format!(
            "glat length ({}) does not match nlat ({nlat})",
            glat.len()
        ));
    }
    let expected = nlat
        .checked_mul(mlon)
        .ok_or_else(|| "grid size overflow".to_string())?;
    if z_len != expected || ug_len != expected || vg_len != expected {
        return Err("z, ug, and vg lengths must equal nlat * mlon".to_string());
    }
    Ok(())
}

fn z2geouv_impl<S: OutSlot>(
    z: &[f64],
    nlat: usize,
    mlon: usize,
    zmsg: f64,
    glon: &[f64],
    glat: &[f64],
    ug: &mut [S],
    vg: &mut [S],
    iopt: i32,
) -> Result<(), String> {
    validate_2d_dims(z.len(), ug.len(), vg.len(), nlat, mlon, glon, glat)?;
    if nlat < 2 || mlon < 2 {
        fill_all(ug, zmsg);
        fill_all(vg, zmsg);
        return Ok(());
    }
    let flip_lat = !(glat[1] > glat[0]);
    let grid = GeostrophicGrid::new(glon, glat, iopt, flip_lat)?;
    grid.eval_f_slice(z, zmsg, ug, vg, true);
    Ok(())
}

fn z2geouv_batched_impl<S: OutSlot>(
    z: &[f64],
    nlat: usize,
    mlon: usize,
    n_slices: usize,
    zmsg: f64,
    glon: &[f64],
    glat: &[f64],
    ug: &mut [S],
    vg: &mut [S],
    iopt: i32,
) -> Result<(), String> {
    if glon.len() != mlon {
        return Err(format!(
            "glon length ({}) does not match mlon ({mlon})",
            glon.len()
        ));
    }
    if glat.len() != nlat {
        return Err(format!(
            "glat length ({}) does not match nlat ({nlat})",
            glat.len()
        ));
    }
    let slice_len = nlat
        .checked_mul(mlon)
        .ok_or_else(|| "slice size overflow".to_string())?;
    let expected = slice_len
        .checked_mul(n_slices)
        .ok_or_else(|| "array size overflow".to_string())?;
    if z.len() != expected || ug.len() != expected || vg.len() != expected {
        return Err("z, ug, and vg lengths do not match grid dimensions".to_string());
    }
    if expected == 0 {
        return Ok(());
    }
    if nlat < 2 || mlon < 2 {
        fill_all(ug, zmsg);
        fill_all(vg, zmsg);
        return Ok(());
    }

    let flip_lat = !(glat[1] > glat[0]);
    let grid = GeostrophicGrid::new(glon, glat, iopt, flip_lat)?;

    if n_slices == 1 {
        grid.eval_f_slice(z, zmsg, ug, vg, true);
    } else if expected >= PAR_WORK_THRESHOLD {
        let slices_per_chunk = (PAR_WORK_THRESHOLD / slice_len.max(1)).max(1);
        let chunk_elems = slices_per_chunk * slice_len;
        z.par_chunks(chunk_elems)
            .zip(ug.par_chunks_mut(chunk_elems))
            .zip(vg.par_chunks_mut(chunk_elems))
            .for_each(|((z_chunk, ug_chunk), vg_chunk)| {
                for ((zs, ugs), vgs) in z_chunk
                    .chunks_exact(slice_len)
                    .zip(ug_chunk.chunks_exact_mut(slice_len))
                    .zip(vg_chunk.chunks_exact_mut(slice_len))
                {
                    grid.eval_f_slice(zs, zmsg, ugs, vgs, false);
                }
            });
    } else {
        for ((zs, ugs), vgs) in z
            .chunks_exact(slice_len)
            .zip(ug.chunks_exact_mut(slice_len))
            .zip(vg.chunks_exact_mut(slice_len))
        {
            grid.eval_f_slice(zs, zmsg, ugs, vgs, false);
        }
    }
    Ok(())
}

/// Compute 2D geostrophic wind components `(ug, vg)` in Fortran column-major `(nlat, mlon)` layout.
///
/// Automatically detects latitude ordering (`glat[1] > glat[0]` vs north-to-south).
#[allow(clippy::too_many_arguments)]
pub fn z2geouv(
    z: &[f64],
    nlat: usize,
    mlon: usize,
    zmsg: f64,
    glon: &[f64],
    glat: &[f64],
    ug: &mut [f64],
    vg: &mut [f64],
    iopt: i32,
) -> Result<(), String> {
    z2geouv_impl(z, nlat, mlon, zmsg, glon, glat, ug, vg, iopt)
}

/// Compute 2D geostrophic wind components directly into uninitialized Fortran-order buffers.
///
/// When `Ok(())` is returned, every element of `ug` and `vg` has been initialized.
#[allow(clippy::too_many_arguments)]
pub fn z2geouv_uninit(
    z: &[f64],
    nlat: usize,
    mlon: usize,
    zmsg: f64,
    glon: &[f64],
    glat: &[f64],
    ug: &mut [MaybeUninit<f64>],
    vg: &mut [MaybeUninit<f64>],
    iopt: i32,
) -> Result<(), String> {
    z2geouv_impl(z, nlat, mlon, zmsg, glon, glat, ug, vg, iopt)
}

/// Compute 3D batched geostrophic wind components `(ug, vg)` in Fortran `(nlat, mlon, n3rd)` layout.
#[allow(clippy::too_many_arguments)]
pub fn z2geouv_3d(
    z: &[f64],
    nlat: usize,
    mlon: usize,
    n3rd: usize,
    zmsg: f64,
    glon: &[f64],
    glat: &[f64],
    ug: &mut [f64],
    vg: &mut [f64],
    iopt: i32,
) -> Result<(), String> {
    z2geouv_batched_impl(z, nlat, mlon, n3rd, zmsg, glon, glat, ug, vg, iopt)
}

/// Compute 3D batched geostrophic wind components directly into uninitialized Fortran-order buffers.
///
/// When `Ok(())` is returned, every element of `ug` and `vg` has been initialized.
#[allow(clippy::too_many_arguments)]
pub fn z2geouv_3d_uninit(
    z: &[f64],
    nlat: usize,
    mlon: usize,
    n3rd: usize,
    zmsg: f64,
    glon: &[f64],
    glat: &[f64],
    ug: &mut [MaybeUninit<f64>],
    vg: &mut [MaybeUninit<f64>],
    iopt: i32,
) -> Result<(), String> {
    z2geouv_batched_impl(z, nlat, mlon, n3rd, zmsg, glon, glat, ug, vg, iopt)
}

/// Compute 4D batched geostrophic wind components `(ug, vg)` in Fortran `(nlat, mlon, n3rd, n4th)` layout.
#[allow(clippy::too_many_arguments)]
pub fn z2geouv_4d(
    z: &[f64],
    nlat: usize,
    mlon: usize,
    n3rd: usize,
    n4th: usize,
    zmsg: f64,
    glon: &[f64],
    glat: &[f64],
    ug: &mut [f64],
    vg: &mut [f64],
    iopt: i32,
) -> Result<(), String> {
    let n_slices = n3rd
        .checked_mul(n4th)
        .ok_or_else(|| "4D slice count overflow".to_string())?;
    z2geouv_batched_impl(z, nlat, mlon, n_slices, zmsg, glon, glat, ug, vg, iopt)
}

/// Compute 4D batched geostrophic wind components directly into uninitialized Fortran-order buffers.
///
/// When `Ok(())` is returned, every element of `ug` and `vg` has been initialized.
#[allow(clippy::too_many_arguments)]
pub fn z2geouv_4d_uninit(
    z: &[f64],
    nlat: usize,
    mlon: usize,
    n3rd: usize,
    n4th: usize,
    zmsg: f64,
    glon: &[f64],
    glat: &[f64],
    ug: &mut [MaybeUninit<f64>],
    vg: &mut [MaybeUninit<f64>],
    iopt: i32,
) -> Result<(), String> {
    let n_slices = n3rd
        .checked_mul(n4th)
        .ok_or_else(|| "4D slice count overflow".to_string())?;
    z2geouv_batched_impl(z, nlat, mlon, n_slices, zmsg, glon, glat, ug, vg, iopt)
}

/// Reorder north-to-south latitude input before computing 2D geostrophic wind components.
///
/// Mirrors the Fortran `zuvnew` kernel without allocating a 2D temporary copy of `z`.
#[allow(clippy::too_many_arguments)]
pub fn zuvnew(
    z: &[f64],
    nlat: usize,
    mlon: usize,
    zmsg: f64,
    glon: &[f64],
    glat: &[f64],
    ug: &mut [f64],
    vg: &mut [f64],
    iopt: i32,
) -> Result<(), String> {
    validate_2d_dims(z.len(), ug.len(), vg.len(), nlat, mlon, glon, glat)?;
    let grid = GeostrophicGrid::new(glon, glat, iopt, true)?;
    grid.eval_f_slice(z, zmsg, ug, vg, true);
    Ok(())
}

/// Reorder north-to-south latitude input directly into uninitialized Fortran-order buffers.
///
/// When `Ok(())` is returned, every element of `ug` and `vg` has been initialized.
#[allow(clippy::too_many_arguments)]
pub fn zuvnew_uninit(
    z: &[f64],
    nlat: usize,
    mlon: usize,
    zmsg: f64,
    glon: &[f64],
    glat: &[f64],
    ug: &mut [MaybeUninit<f64>],
    vg: &mut [MaybeUninit<f64>],
    iopt: i32,
) -> Result<(), String> {
    validate_2d_dims(z.len(), ug.len(), vg.len(), nlat, mlon, glon, glat)?;
    let grid = GeostrophicGrid::new(glon, glat, iopt, true)?;
    grid.eval_f_slice(z, zmsg, ug, vg, true);
    Ok(())
}

/// Compute the low-level 2D geostrophic wind kernel directly (assumes `glat` ordering as given).
#[allow(clippy::too_many_arguments)]
pub fn z2guv(
    z: &[f64],
    nlat: usize,
    mlon: usize,
    zmsg: f64,
    glon: &[f64],
    glat: &[f64],
    ug: &mut [f64],
    vg: &mut [f64],
    iopt: i32,
) -> Result<(), String> {
    validate_2d_dims(z.len(), ug.len(), vg.len(), nlat, mlon, glon, glat)?;
    let grid = GeostrophicGrid::new(glon, glat, iopt, false)?;
    grid.eval_f_slice(z, zmsg, ug, vg, true);
    Ok(())
}

/// Compute the low-level 2D geostrophic wind kernel directly into uninitialized Fortran-order buffers.
///
/// When `Ok(())` is returned, every element of `ug` and `vg` has been initialized.
#[allow(clippy::too_many_arguments)]
pub fn z2guv_uninit(
    z: &[f64],
    nlat: usize,
    mlon: usize,
    zmsg: f64,
    glon: &[f64],
    glat: &[f64],
    ug: &mut [MaybeUninit<f64>],
    vg: &mut [MaybeUninit<f64>],
    iopt: i32,
) -> Result<(), String> {
    validate_2d_dims(z.len(), ug.len(), vg.len(), nlat, mlon, glon, glat)?;
    let grid = GeostrophicGrid::new(glon, glat, iopt, false)?;
    grid.eval_f_slice(z, zmsg, ug, vg, true);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_f_order_z(glat: &[f64], glon: &[f64]) -> Vec<f64> {
        let nlat = glat.len();
        let mlon = glon.len();
        let mut z = vec![0.0; nlat * mlon];
        for (ml, &lon) in glon.iter().enumerate() {
            for (nl, &lat) in glat.iter().enumerate() {
                // Smooth height field: 5500 + 200 * sin(2*lat) + 100 * cos(lon)
                z[ml * nlat + nl] = 5500.0 + 200.0 * (2.0 * lat * RAD).sin() + 100.0 * (lon * RAD).cos();
            }
        }
        z
    }

    #[test]
    fn test_s2n_and_n2s_flip_parity() {
        let glat_s2n = [-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0];
        let glon: Vec<f64> = (0..12).map(|i| i as f64 * 30.0).collect();
        let z_s2n = make_f_order_z(&glat_s2n, &glon);

        let nlat = glat_s2n.len();
        let mlon = glon.len();
        let mut ug_s2n = vec![0.0; nlat * mlon];
        let mut vg_s2n = vec![0.0; nlat * mlon];
        z2geouv(&z_s2n, nlat, mlon, -999.0, &glon, &glat_s2n, &mut ug_s2n, &mut vg_s2n, 1).unwrap();

        // Poles (nl=0, nl=6) and equator (nl=3) must be zmsg
        for ml in 0..mlon {
            assert_eq!(ug_s2n[ml * nlat + 0], -999.0);
            assert_eq!(vg_s2n[ml * nlat + 0], -999.0);
            assert_eq!(ug_s2n[ml * nlat + 3], -999.0);
            assert_eq!(vg_s2n[ml * nlat + 3], -999.0);
            assert_eq!(ug_s2n[ml * nlat + 6], -999.0);
            assert_eq!(vg_s2n[ml * nlat + 6], -999.0);
        }

        // Flip latitude north-to-south and z along latitude
        let glat_n2s: Vec<f64> = glat_s2n.iter().rev().copied().collect();
        let mut z_n2s = vec![0.0; nlat * mlon];
        for ml in 0..mlon {
            for nl in 0..nlat {
                z_n2s[ml * nlat + (nlat - 1 - nl)] = z_s2n[ml * nlat + nl];
            }
        }
        let mut ug_n2s = vec![0.0; nlat * mlon];
        let mut vg_n2s = vec![0.0; nlat * mlon];
        z2geouv(&z_n2s, nlat, mlon, -999.0, &glon, &glat_n2s, &mut ug_n2s, &mut vg_n2s, 1).unwrap();

        for ml in 0..mlon {
            for nl in 0..nlat {
                let rev = nlat - 1 - nl;
                assert!(
                    (ug_n2s[ml * nlat + rev] - ug_s2n[ml * nlat + nl]).abs() < 1e-14,
                    "ug mismatch at ({nl}, {ml})"
                );
                assert!(
                    (vg_n2s[ml * nlat + rev] - vg_s2n[ml * nlat + nl]).abs() < 1e-14,
                    "vg mismatch at ({nl}, {ml})"
                );
            }
        }
    }

    #[test]
    fn test_non_cyclic_boundary_doubling_and_analytic_slope() {
        // Pure zonal ramp z(lat, lon) = 100.0 + 2.0 * ml, constant in lat => ug == 0, vg != 0
        let glat = [30.0, 40.0, 50.0];
        let glon = [0.0, 5.0, 10.0, 15.0];
        let nlat = glat.len();
        let mlon = glon.len();
        let mut z = vec![0.0; nlat * mlon];
        for ml in 0..mlon {
            for nl in 0..nlat {
                z[ml * nlat + nl] = 100.0 + 2.0 * (ml as f64);
            }
        }

        let mut ug = vec![0.0; nlat * mlon];
        let mut vg = vec![0.0; nlat * mlon];
        z2geouv(&z, nlat, mlon, -999.0, &glon, &glat, &mut ug, &mut vg, 0).unwrap();

        for ml in 0..mlon {
            for nl in 0..nlat {
                assert!(ug[ml * nlat + nl].abs() < 1e-14);
            }
        }
        // For linear ramp in lon with non-cyclic one-sided difference at boundaries,
        // vg at ml=0 and ml=mlon-1 equals interior vg (because *2 compensates half-width)!
        for nl in 0..nlat {
            let v_interior = vg[1 * nlat + nl];
            assert!((vg[0 * nlat + nl] - v_interior).abs() < 1e-13);
            assert!((vg[(mlon - 1) * nlat + nl] - v_interior).abs() < 1e-13);
        }
    }

    #[test]
    fn test_missing_values_partial_components_and_nan_sentinel() {
        let glat = [20.0, 30.0, 40.0];
        let glon = [0.0, 10.0, 20.0];
        let nlat = 3;
        let mlon = 3;
        let mut z = make_f_order_z(&glat, &glon);
        // Make (1, 0) missing; at (1, 1): zonal left is missing -> vg missing, ug still valid!
        z[0 * nlat + 1] = -999.0;

        let mut ug = vec![0.0; 9];
        let mut vg = vec![0.0; 9];
        z2geouv(&z, nlat, mlon, -999.0, &glon, &glat, &mut ug, &mut vg, 0).unwrap();
        assert_ne!(ug[1 * nlat + 1], -999.0);
        assert_eq!(vg[1 * nlat + 1], -999.0);

        // NaN sentinel
        z[0 * nlat + 1] = f64::NAN;
        z2geouv(&z, nlat, mlon, f64::NAN, &glon, &glat, &mut ug, &mut vg, 0).unwrap();
        assert!(ug[1 * nlat + 1].is_finite());
        assert!(vg[1 * nlat + 1].is_nan());
    }

    #[test]
    fn test_degenerate_and_3d_4d_parallel_parity() {
        let glat = [30.0];
        let glon = [0.0, 10.0];
        let z = vec![100.0, 200.0];
        let mut ug = vec![0.0; 2];
        let mut vg = vec![0.0; 2];
        z2geouv(&z, 1, 2, -999.0, &glon, &glat, &mut ug, &mut vg, 1).unwrap();
        assert_eq!(ug, vec![-999.0, -999.0]);
        assert_eq!(vg, vec![-999.0, -999.0]);

        // 3D and 4D exceeding PAR_WORK_THRESHOLD
        let glat = [-45.0, -15.0, 15.0, 45.0];
        let glon = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0];
        let nlat = glat.len();
        let mlon = glon.len();
        let slice_len = nlat * mlon;
        let base_z = make_f_order_z(&glat, &glon);

        let n3rd = 800; // 800 * 24 = 19,200 > PAR_WORK_THRESHOLD
        let mut z3 = Vec::with_capacity(n3rd * slice_len);
        for k in 0..n3rd {
            let scale = 1.0 + 0.01 * (k as f64);
            z3.extend(base_z.iter().map(|&v| v * scale));
        }
        let mut ug3 = vec![0.0; n3rd * slice_len];
        let mut vg3 = vec![0.0; n3rd * slice_len];
        z2geouv_3d(&z3, nlat, mlon, n3rd, -999.0, &glon, &glat, &mut ug3, &mut vg3, 1).unwrap();

        let mut ug_ref = vec![0.0; slice_len];
        let mut vg_ref = vec![0.0; slice_len];
        for k in [0, 399, 799] {
            z2geouv(
                &z3[k * slice_len..(k + 1) * slice_len],
                nlat,
                mlon,
                -999.0,
                &glon,
                &glat,
                &mut ug_ref,
                &mut vg_ref,
                1,
            )
            .unwrap();
            assert_eq!(&ug3[k * slice_len..(k + 1) * slice_len], &ug_ref[..]);
            assert_eq!(&vg3[k * slice_len..(k + 1) * slice_len], &vg_ref[..]);
        }

        // 4D check
        let mut ug4 = vec![0.0; n3rd * slice_len];
        let mut vg4 = vec![0.0; n3rd * slice_len];
        z2geouv_4d(&z3, nlat, mlon, 20, 40, -999.0, &glon, &glat, &mut ug4, &mut vg4, 1).unwrap();
        assert_eq!(ug4, ug3);
        assert_eq!(vg4, vg3);

        // Strided parity against F-order slice
        let grid = GeostrophicGrid::new(&glon, &glat, 1, false).unwrap();
        let mut ug_st = vec![MaybeUninit::uninit(); slice_len];
        let mut vg_st = vec![MaybeUninit::uninit(); slice_len];
        grid.eval_strided_uninit(
            |nl, ml| base_z[ml * nlat + nl],
            -999.0,
            &mut ug_st,
            &mut vg_st,
            false,
        );
        let ug_st_init: Vec<f64> = ug_st.iter().map(|v| unsafe { v.assume_init() }).collect();
        let vg_st_init: Vec<f64> = vg_st.iter().map(|v| unsafe { v.assume_init() }).collect();
        z2guv(&base_z, nlat, mlon, -999.0, &glon, &glat, &mut ug_ref, &mut vg_ref, 1).unwrap();
        assert_eq!(ug_st_init, ug_ref);
        assert_eq!(vg_st_init, vg_ref);
    }
}
