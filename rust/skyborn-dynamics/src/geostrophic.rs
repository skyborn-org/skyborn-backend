//! Pure-Rust geostrophic wind kernels (`z2geouv`, `z2geouv_3d`, `z2geouv_4d`, `zuvnew`, `z2guv`).
//!
//! Direct port of `z2geouv.f90` using Fortran column-major `(nlat, mlon, ...)` layout
//! with zero `O(nlat * mlon)` scratch allocations, precomputed combined latitude metric
//! factors `g/(f*dx)` and `-g/(f*dy)`, vectorized inner loops, and calibrated parallelism.

use std::mem::MaybeUninit;

use skyborn_core::parallel::{par_for_each_index, DisjointChunksMut};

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
/// Element threshold before dispatching `rayon` threads.
const GEOSTROPHIC_PAR_THRESHOLD: usize = 65_536;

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
    // Packed as [factor_y (nlat) | factor_x (nlat) | factor_x_bnd (nlat)] in a single Vec.
    factors: Vec<f64>,
    valid_lat: Vec<bool>,
    // Contiguous valid runs within interior indices `1..(nlat - 1)` for branchless SIMD.
    interior_runs: Vec<(usize, usize)>,
    invalid_interior: Vec<usize>,
}

impl GeostrophicGrid {
    /// Precompute per-latitude geostrophic factors for `glon` and `glat`.
    ///
    /// Note: `flip_lat` is accepted for API compatibility; finite differences in `u` are
    /// invariant under reversing both `glat` and the latitude axis of `z`, so factors are
    /// stored directly in input latitude index order `0..nlat`.
    pub fn new(glon: &[f64], glat: &[f64], iopt: i32, _flip_lat: bool) -> Result<Self, String> {
        let nlat = glat.len();
        let mlon = glon.len();
        if nlat < 2 || mlon < 2 {
            return Ok(Self {
                nlat,
                mlon,
                iopt,
                factors: Vec::new(),
                valid_lat: Vec::new(),
                interior_runs: Vec::new(),
                invalid_interior: Vec::new(),
            });
        }

        let rr = RE * RAD;
        let dlon = rr * (glon[1] - glon[0]);
        let dlon2 = 2.0 * dlon;

        let mut factors = vec![0.0_f64; 3 * nlat];
        let mut valid_lat = Vec::with_capacity(nlat);

        let (factor_y, rest) = factors.split_at_mut(nlat);
        let (factor_x, factor_x_bnd) = rest.split_at_mut(nlat);

        for nl in 0..nlat {
            let lat = glat[nl];
            let valid = (lat != 0.0) && (lat.abs() <= 89.999);
            valid_lat.push(valid);
            if valid {
                let (sin_lat, cos_lat) = (lat * RAD).sin_cos();
                let gf = GR_OVER_TWO_OMEGA / sin_lat;
                let dx = dlon2 * cos_lat;
                let nl_prev = nl.saturating_sub(1);
                let nl_next = if nl + 1 < nlat { nl + 1 } else { nlat - 1 };
                let dy = (glat[nl_next] - glat[nl_prev]) * rr;
                factor_y[nl] = -gf / dy;
                if dx != 0.0 {
                    let fx = gf / dx;
                    factor_x[nl] = fx;
                    factor_x_bnd[nl] = 2.0 * fx;
                }
            }
        }

        let mut interior_runs = Vec::with_capacity(2);
        let mut invalid_interior = Vec::new();
        if nlat > 2 {
            let mut run_start: Option<usize> = None;
            for (nl, &is_v) in valid_lat.iter().enumerate().take(nlat - 1).skip(1) {
                if is_v {
                    if run_start.is_none() {
                        run_start = Some(nl);
                    }
                } else {
                    if let Some(s) = run_start.take() {
                        interior_runs.push((s, nl));
                    }
                    invalid_interior.push(nl);
                }
            }
            if let Some(s) = run_start {
                interior_runs.push((s, nlat - 1));
            }
        }

        Ok(Self {
            nlat,
            mlon,
            iopt,
            factors,
            valid_lat,
            interior_runs,
            invalid_interior,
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
    fn factor_slices(&self) -> (&[f64], &[f64], &[f64]) {
        let n = self.nlat;
        let (fy, rest) = self.factors.split_at(n);
        let (fx, fx_bnd) = rest.split_at(n);
        (fy, fx, fx_bnd)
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
    #[allow(clippy::too_many_arguments)]
    fn eval_boundary_lat<S: OutSlot>(
        &self,
        nl: usize,
        nl_prev: usize,
        nl_next: usize,
        z_prev_col: &[f64],
        z_col: &[f64],
        z_next_col: &[f64],
        fy: &[f64],
        fx: &[f64],
        zmsg: f64,
        ug_col: &mut [S],
        vg_col: &mut [S],
    ) {
        if !self.valid_lat[nl] {
            ug_col[nl].write(zmsg);
            vg_col[nl].write(zmsg);
            return;
        }
        let z_up = z_col[nl_next];
        let z_dn = z_col[nl_prev];
        let z_rt = z_next_col[nl];
        let z_lt = z_prev_col[nl];
        let u = if !is_missing(z_up, zmsg) && !is_missing(z_dn, zmsg) {
            fy[nl] * (z_up - z_dn)
        } else {
            zmsg
        };
        let v = if !is_missing(z_rt, zmsg) && !is_missing(z_lt, zmsg) {
            fx[nl] * (z_rt - z_lt)
        } else {
            zmsg
        };
        ug_col[nl].write(u);
        vg_col[nl].write(v);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_column_from_cols<const ZMSG_IS_NAN: bool, S: OutSlot>(
        &self,
        ml: usize,
        z_prev_col: &[f64],
        z_col: &[f64],
        z_next_col: &[f64],
        zmsg: f64,
        ug_col: &mut [S],
        vg_col: &mut [S],
    ) {
        let nlat = self.nlat;
        let is_zonal_boundary = self.iopt != 1 && (ml == 0 || ml == self.mlon - 1);
        let (fy, fx_int, fx_bnd) = self.factor_slices();
        let fx = if is_zonal_boundary { fx_bnd } else { fx_int };

        // Peel nl = 0 and nl = nlat - 1 so interior runs have zero boundary clamping branches.
        self.eval_boundary_lat(
            0, 0, 1, z_prev_col, z_col, z_next_col, fy, fx, zmsg, ug_col, vg_col,
        );
        if nlat > 1 {
            let last = nlat - 1;
            self.eval_boundary_lat(
                last,
                last - 1,
                last,
                z_prev_col,
                z_col,
                z_next_col,
                fy,
                fx,
                zmsg,
                ug_col,
                vg_col,
            );
        }

        for &nl in &self.invalid_interior {
            ug_col[nl].write(zmsg);
            vg_col[nl].write(zmsg);
        }

        for &(lo, hi) in &self.interior_runs {
            let len = hi - lo;
            let z_up = &z_col[lo + 1..hi + 1];
            let z_dn = &z_col[lo - 1..hi - 1];
            let z_rt = &z_next_col[lo..hi];
            let z_lt = &z_prev_col[lo..hi];
            let fy_s = &fy[lo..hi];
            let fx_s = &fx[lo..hi];
            let ug_s = &mut ug_col[lo..hi];
            let vg_s = &mut vg_col[lo..hi];
            debug_assert_eq!(z_up.len(), len);
            debug_assert_eq!(z_dn.len(), len);

            if ZMSG_IS_NAN {
                for idx in 0..len {
                    let zu = z_up[idx];
                    let zd = z_dn[idx];
                    let zr = z_rt[idx];
                    let zl = z_lt[idx];
                    let u = fy_s[idx] * (zu - zd);
                    let v = fx_s[idx] * (zr - zl);
                    let ok_u = (!zu.is_nan()) & (!zd.is_nan());
                    let ok_v = (!zr.is_nan()) & (!zl.is_nan());
                    ug_s[idx].write(if ok_u { u } else { zmsg });
                    vg_s[idx].write(if ok_v { v } else { zmsg });
                }
            } else {
                for idx in 0..len {
                    let zu = z_up[idx];
                    let zd = z_dn[idx];
                    let zr = z_rt[idx];
                    let zl = z_lt[idx];
                    let u = fy_s[idx] * (zu - zd);
                    let v = fx_s[idx] * (zr - zl);
                    let ok_u = (zu != zmsg) & (zd != zmsg);
                    let ok_v = (zr != zmsg) & (zl != zmsg);
                    ug_s[idx].write(if ok_u { u } else { zmsg });
                    vg_s[idx].write(if ok_v { v } else { zmsg });
                }
            }
        }
    }

    #[inline]
    fn eval_f_slice_inner<const ZMSG_IS_NAN: bool, S: OutSlot>(
        &self,
        z: &[f64],
        zmsg: f64,
        ug: &mut [S],
        vg: &mut [S],
        allow_col_par: bool,
    ) {
        let nlat = self.nlat;
        let mlon = self.mlon;
        let total = nlat * mlon;

        if allow_col_par && total >= GEOSTROPHIC_PAR_THRESHOLD && mlon >= 2 {
            let cols_per_chunk = (GEOSTROPHIC_PAR_THRESHOLD / nlat).clamp(1, mlon);
            let chunk_elems = cols_per_chunk * nlat;
            let ug_ch = DisjointChunksMut::new(ug, chunk_elems);
            let vg_ch = DisjointChunksMut::new(vg, chunk_elems);
            par_for_each_index(ug_ch.len(), &|chunk_idx| {
                let ug_chunk = ug_ch.take(chunk_idx);
                let vg_chunk = vg_ch.take(chunk_idx);
                let ml_start = chunk_idx * cols_per_chunk;
                let chunk_cols = ug_chunk.len() / nlat;
                for local_ml in 0..chunk_cols {
                    let ml = ml_start + local_ml;
                    let (ml_prev, ml_next, _) = self.zonal_neighbors(ml);
                    let z_prev_col = &z[ml_prev * nlat..(ml_prev + 1) * nlat];
                    let z_col = &z[ml * nlat..(ml + 1) * nlat];
                    let z_next_col = &z[ml_next * nlat..(ml_next + 1) * nlat];
                    let off = local_ml * nlat;
                    self.eval_column_from_cols::<ZMSG_IS_NAN, S>(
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
                self.eval_column_from_cols::<ZMSG_IS_NAN, S>(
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
        if zmsg.is_nan() {
            self.eval_f_slice_inner::<true, S>(z, zmsg, ug, vg, allow_col_par);
        } else {
            self.eval_f_slice_inner::<false, S>(z, zmsg, ug, vg, allow_col_par);
        }
    }

    /// Evaluate a 2D C-contiguous `(nlat, mlon)` slice directly into uninitialized Fortran-order
    /// `(ug, vg)` buffers using contiguous latitude-row reads and precomputed grid factors.
    pub fn eval_2d_c_order_uninit(
        &self,
        z_c: &[f64],
        zmsg: f64,
        ug: &mut [MaybeUninit<f64>],
        vg: &mut [MaybeUninit<f64>],
    ) {
        if self.is_degenerate() {
            fill_all(ug, zmsg);
            fill_all(vg, zmsg);
            return;
        }
        let nlat = self.nlat;
        let mlon = self.mlon;
        debug_assert_eq!(z_c.len(), nlat * mlon);
        debug_assert_eq!(ug.len(), nlat * mlon);
        debug_assert_eq!(vg.len(), nlat * mlon);

        let (fy, fx_int, fx_bnd) = self.factor_slices();
        let zmsg_is_nan = zmsg.is_nan();

        for nl in 0..nlat {
            if !self.valid_lat[nl] {
                for ml in 0..mlon {
                    ug[ml * nlat + nl].write(zmsg);
                    vg[ml * nlat + nl].write(zmsg);
                }
                continue;
            }
            let nl_prev = nl.saturating_sub(1);
            let nl_next = if nl + 1 < nlat { nl + 1 } else { nlat - 1 };
            let z_up_row = &z_c[nl_next * mlon..(nl_next + 1) * mlon];
            let z_dn_row = &z_c[nl_prev * mlon..(nl_prev + 1) * mlon];
            let z_row = &z_c[nl * mlon..(nl + 1) * mlon];
            let fy_nl = fy[nl];
            let fx_nl = fx_int[nl];
            let fx_bnd_nl = fx_bnd[nl];

            // ml = 0
            {
                let ml_prev = if self.iopt == 1 { mlon - 1 } else { 0 };
                let ml_next = 1;
                let fx0 = if self.iopt == 1 { fx_nl } else { fx_bnd_nl };
                let zu = z_up_row[0];
                let zd = z_dn_row[0];
                let zr = z_row[ml_next];
                let zl = z_row[ml_prev];
                ug[nl].write(if !is_missing(zu, zmsg) && !is_missing(zd, zmsg) {
                    fy_nl * (zu - zd)
                } else {
                    zmsg
                });
                vg[nl].write(if !is_missing(zr, zmsg) && !is_missing(zl, zmsg) {
                    fx0 * (zr - zl)
                } else {
                    zmsg
                });
            }

            // Interior longitudes 1..mlon-1: contiguous reads along z_up_row, z_dn_row, z_row
            if zmsg_is_nan {
                for ml in 1..mlon - 1 {
                    let zu = z_up_row[ml];
                    let zd = z_dn_row[ml];
                    let zr = z_row[ml + 1];
                    let zl = z_row[ml - 1];
                    let off = ml * nlat + nl;
                    ug[off].write(if !zu.is_nan() && !zd.is_nan() {
                        fy_nl * (zu - zd)
                    } else {
                        zmsg
                    });
                    vg[off].write(if !zr.is_nan() && !zl.is_nan() {
                        fx_nl * (zr - zl)
                    } else {
                        zmsg
                    });
                }
            } else {
                for ml in 1..mlon - 1 {
                    let zu = z_up_row[ml];
                    let zd = z_dn_row[ml];
                    let zr = z_row[ml + 1];
                    let zl = z_row[ml - 1];
                    let off = ml * nlat + nl;
                    ug[off].write(if zu != zmsg && zd != zmsg {
                        fy_nl * (zu - zd)
                    } else {
                        zmsg
                    });
                    vg[off].write(if zr != zmsg && zl != zmsg {
                        fx_nl * (zr - zl)
                    } else {
                        zmsg
                    });
                }
            }

            // ml = mlon - 1
            {
                let ml = mlon - 1;
                let ml_prev = ml - 1;
                let ml_next = if self.iopt == 1 { 0 } else { ml };
                let fx_last = if self.iopt == 1 { fx_nl } else { fx_bnd_nl };
                let zu = z_up_row[ml];
                let zd = z_dn_row[ml];
                let zr = z_row[ml_next];
                let zl = z_row[ml_prev];
                let off = ml * nlat + nl;
                ug[off].write(if !is_missing(zu, zmsg) && !is_missing(zd, zmsg) {
                    fy_nl * (zu - zd)
                } else {
                    zmsg
                });
                vg[off].write(if !is_missing(zr, zmsg) && !is_missing(zl, zmsg) {
                    fx_last * (zr - zl)
                } else {
                    zmsg
                });
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn write_c_order_uv<const ZMSG_IS_NAN: bool>(
        zu_s: &[f64],
        zd_s: &[f64],
        zr_s: &[f64],
        zl_s: &[f64],
        k_c: usize,
        k_f: usize,
        slice_len: usize,
        col_off: usize,
        fy_nl: f64,
        fx_col: f64,
        zmsg: f64,
        ug_ptr: *mut MaybeUninit<f64>,
        vg_ptr: *mut MaybeUninit<f64>,
    ) {
        // SAFETY: Caller ensures `k_c` is in-bounds of `zu_s/zd_s/zr_s/zl_s` and
        // `k_f * slice_len + col_off` is within the allocated `ug_ptr`/`vg_ptr` buffers.
        unsafe {
            let zu = *zu_s.get_unchecked(k_c);
            let zd = *zd_s.get_unchecked(k_c);
            let zr = *zr_s.get_unchecked(k_c);
            let zl = *zl_s.get_unchecked(k_c);
            let (ok_u, ok_v) = if ZMSG_IS_NAN {
                (
                    (!zu.is_nan()) && (!zd.is_nan()),
                    (!zr.is_nan()) && (!zl.is_nan()),
                )
            } else {
                (zu != zmsg && zd != zmsg, zr != zmsg && zl != zmsg)
            };
            let u = if ok_u { fy_nl * (zu - zd) } else { zmsg };
            let v = if ok_v { fx_col * (zr - zl) } else { zmsg };
            (*ug_ptr.add(k_f * slice_len + col_off)).write(u);
            (*vg_ptr.add(k_f * slice_len + col_off)).write(v);
        }
    }

    fn eval_trailing_c_order_impl<const ZMSG_IS_NAN: bool, const TRANSPOSE_TRAILING: bool>(
        &self,
        z_c: &[f64],
        n3rd: usize,
        n4th: usize,
        zmsg: f64,
        ug: &mut [MaybeUninit<f64>],
        vg: &mut [MaybeUninit<f64>],
    ) {
        let nlat = self.nlat;
        let mlon = self.mlon;
        let slice_len = nlat * mlon;
        let n_trailing = n3rd * n4th;
        let row_stride = mlon * n_trailing;
        debug_assert_eq!(z_c.len(), slice_len * n_trailing);
        debug_assert_eq!(ug.len(), slice_len * n_trailing);
        debug_assert_eq!(vg.len(), slice_len * n_trailing);

        let (fy, fx_int, fx_bnd) = self.factor_slices();

        let eval_lat_row =
            |nl: usize, ug_ptr: *mut MaybeUninit<f64>, vg_ptr: *mut MaybeUninit<f64>| {
                if !self.valid_lat[nl] {
                    for ml in 0..mlon {
                        let col_off = ml * nlat + nl;
                        for k in 0..n_trailing {
                            // SAFETY: `k * slice_len + col_off < slice_len * n_trailing` and unique across `nl`.
                            unsafe {
                                (*ug_ptr.add(k * slice_len + col_off)).write(zmsg);
                                (*vg_ptr.add(k * slice_len + col_off)).write(zmsg);
                            }
                        }
                    }
                    return;
                }

                let nl_prev = nl.saturating_sub(1);
                let nl_next = if nl + 1 < nlat { nl + 1 } else { nlat - 1 };
                let z_up_row = &z_c[nl_next * row_stride..(nl_next + 1) * row_stride];
                let z_dn_row = &z_c[nl_prev * row_stride..(nl_prev + 1) * row_stride];
                let z_row = &z_c[nl * row_stride..(nl + 1) * row_stride];
                let fy_nl = fy[nl];
                let fx_nl = fx_int[nl];
                let fx_bnd_nl = fx_bnd[nl];

                for ml in 0..mlon {
                    let (ml_prev, ml_next, is_bnd) = self.zonal_neighbors(ml);
                    let fx_col = if is_bnd { fx_bnd_nl } else { fx_nl };
                    let base_cur = ml * n_trailing;
                    let base_rt = ml_next * n_trailing;
                    let base_lt = ml_prev * n_trailing;

                    let zu_s = &z_up_row[base_cur..base_cur + n_trailing];
                    let zd_s = &z_dn_row[base_cur..base_cur + n_trailing];
                    let zr_s = &z_row[base_rt..base_rt + n_trailing];
                    let zl_s = &z_row[base_lt..base_lt + n_trailing];

                    let col_off = ml * nlat + nl;
                    if TRANSPOSE_TRAILING {
                        for i3 in 0..n3rd {
                            let base_c = i3 * n4th;
                            for i4 in 0..n4th {
                                let k_c = base_c + i4;
                                let k_f = i4 * n3rd + i3;
                                // SAFETY: `k_c < n_trailing` and `(nl, ml, i3, i4)` maps bijectively to `k_f * slice_len + col_off`.
                                unsafe {
                                    Self::write_c_order_uv::<ZMSG_IS_NAN>(
                                        zu_s, zd_s, zr_s, zl_s, k_c, k_f, slice_len, col_off,
                                        fy_nl, fx_col, zmsg, ug_ptr, vg_ptr,
                                    );
                                }
                            }
                        }
                    } else {
                        for k in 0..n_trailing {
                            // SAFETY: `k < n_trailing` and `(nl, ml, k)` maps injectively to `k * slice_len + col_off`.
                            unsafe {
                                Self::write_c_order_uv::<ZMSG_IS_NAN>(
                                    zu_s, zd_s, zr_s, zl_s, k, k, slice_len, col_off, fy_nl,
                                    fx_col, zmsg, ug_ptr, vg_ptr,
                                );
                            }
                        }
                    }
                }
            };

        let ug_addr = ug.as_mut_ptr() as usize;
        let vg_addr = vg.as_mut_ptr() as usize;
        if slice_len * n_trailing >= GEOSTROPHIC_PAR_THRESHOLD {
            par_for_each_index(nlat, &|nl| {
                eval_lat_row(
                    nl,
                    ug_addr as *mut MaybeUninit<f64>,
                    vg_addr as *mut MaybeUninit<f64>,
                );
            });
        } else {
            for nl in 0..nlat {
                eval_lat_row(nl, ug.as_mut_ptr(), vg.as_mut_ptr());
            }
        }
    }

    /// Evaluate a 3D C-contiguous `(nlat, mlon, n3rd)` grid directly into uninitialized
    /// Fortran-order `(ug, vg)` buffers with L1-cached inner `n3rd` vectorization.
    pub fn eval_3d_c_order_uninit(
        &self,
        z_c: &[f64],
        n3rd: usize,
        zmsg: f64,
        ug: &mut [MaybeUninit<f64>],
        vg: &mut [MaybeUninit<f64>],
    ) {
        if self.is_degenerate() {
            fill_all(ug, zmsg);
            fill_all(vg, zmsg);
            return;
        }
        if zmsg.is_nan() {
            self.eval_trailing_c_order_impl::<true, false>(z_c, n3rd, 1, zmsg, ug, vg);
        } else {
            self.eval_trailing_c_order_impl::<false, false>(z_c, n3rd, 1, zmsg, ug, vg);
        }
    }

    /// Evaluate a 4D C-contiguous `(nlat, mlon, n3rd, n4th)` grid directly into uninitialized
    /// Fortran-order `[nlat, mlon, n3rd, n4th]` `(ug, vg)` buffers without scrambling `(n3rd, n4th)`.
    pub fn eval_4d_c_order_uninit(
        &self,
        z_c: &[f64],
        n3rd: usize,
        n4th: usize,
        zmsg: f64,
        ug: &mut [MaybeUninit<f64>],
        vg: &mut [MaybeUninit<f64>],
    ) {
        if n3rd <= 1 || n4th <= 1 {
            self.eval_3d_c_order_uninit(z_c, n3rd * n4th, zmsg, ug, vg);
            return;
        }
        if self.is_degenerate() {
            fill_all(ug, zmsg);
            fill_all(vg, zmsg);
            return;
        }
        if zmsg.is_nan() {
            self.eval_trailing_c_order_impl::<true, true>(z_c, n3rd, n4th, zmsg, ug, vg);
        } else {
            self.eval_trailing_c_order_impl::<false, true>(z_c, n3rd, n4th, zmsg, ug, vg);
        }
    }

    /// Evaluate a single `(nlat, mlon)` slice from an arbitrary strided reader `z_at(nl, ml)`
    /// directly into uninitialized Fortran-order `(ug, vg)` buffers.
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
        let (fy, fx_int, fx_bnd) = self.factor_slices();

        let run_col =
            |ml: usize, ug_col: &mut [MaybeUninit<f64>], vg_col: &mut [MaybeUninit<f64>]| {
                let (ml_prev, ml_next, is_zonal_boundary) = self.zonal_neighbors(ml);
                let fx = if is_zonal_boundary { fx_bnd } else { fx_int };
                for nl in 0..nlat {
                    if !self.valid_lat[nl] {
                        ug_col[nl].write(zmsg);
                        vg_col[nl].write(zmsg);
                        continue;
                    }
                    let nl_prev = nl.saturating_sub(1);
                    let nl_next = if nl + 1 < nlat { nl + 1 } else { nlat - 1 };

                    let z_up = z_at(nl_next, ml);
                    let z_dn = z_at(nl_prev, ml);
                    let z_rt = z_at(nl, ml_next);
                    let z_lt = z_at(nl, ml_prev);

                    let u = if !is_missing(z_up, zmsg) && !is_missing(z_dn, zmsg) {
                        fy[nl] * (z_up - z_dn)
                    } else {
                        zmsg
                    };
                    let v = if !is_missing(z_rt, zmsg) && !is_missing(z_lt, zmsg) {
                        fx[nl] * (z_rt - z_lt)
                    } else {
                        zmsg
                    };
                    ug_col[nl].write(u);
                    vg_col[nl].write(v);
                }
            };

        if allow_col_par && total >= GEOSTROPHIC_PAR_THRESHOLD && mlon >= 2 {
            let cols_per_chunk = (GEOSTROPHIC_PAR_THRESHOLD / nlat).clamp(1, mlon);
            let chunk_elems = cols_per_chunk * nlat;
            let ug_ch = DisjointChunksMut::new(ug, chunk_elems);
            let vg_ch = DisjointChunksMut::new(vg, chunk_elems);
            par_for_each_index(ug_ch.len(), &|chunk_idx| {
                let ug_chunk = ug_ch.take(chunk_idx);
                let vg_chunk = vg_ch.take(chunk_idx);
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

#[allow(clippy::too_many_arguments)]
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
    let flip_lat = glat[1].partial_cmp(&glat[0]) != Some(std::cmp::Ordering::Greater);
    let grid = GeostrophicGrid::new(glon, glat, iopt, flip_lat)?;
    grid.eval_f_slice(z, zmsg, ug, vg, true);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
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

    let flip_lat = glat[1].partial_cmp(&glat[0]) != Some(std::cmp::Ordering::Greater);
    let grid = GeostrophicGrid::new(glon, glat, iopt, flip_lat)?;

    if n_slices == 1 {
        grid.eval_f_slice(z, zmsg, ug, vg, true);
    } else if expected >= GEOSTROPHIC_PAR_THRESHOLD {
        let slices_per_chunk = n_slices.div_ceil(4).max(1);
        let chunk_elems = slices_per_chunk * slice_len;
        let ug_ch = DisjointChunksMut::new(ug, chunk_elems);
        let vg_ch = DisjointChunksMut::new(vg, chunk_elems);
        par_for_each_index(ug_ch.len(), &|ci| {
            let ug_chunk = ug_ch.take(ci);
            let vg_chunk = vg_ch.take(ci);
            let z_chunk = &z[ci * chunk_elems..ci * chunk_elems + ug_chunk.len()];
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
                z[ml * nlat + nl] =
                    5500.0 + 200.0 * (2.0 * lat * RAD).sin() + 100.0 * (lon * RAD).cos();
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
        z2geouv(
            &z_s2n,
            nlat,
            mlon,
            -999.0,
            &glon,
            &glat_s2n,
            &mut ug_s2n,
            &mut vg_s2n,
            1,
        )
        .unwrap();

        for ml in 0..mlon {
            assert_eq!(ug_s2n[ml * nlat], -999.0);
            assert_eq!(vg_s2n[ml * nlat], -999.0);
            assert_eq!(ug_s2n[ml * nlat + 3], -999.0);
            assert_eq!(vg_s2n[ml * nlat + 3], -999.0);
            assert_eq!(ug_s2n[ml * nlat + 6], -999.0);
            assert_eq!(vg_s2n[ml * nlat + 6], -999.0);
        }

        let glat_n2s: Vec<f64> = glat_s2n.iter().rev().copied().collect();
        let mut z_n2s = vec![0.0; nlat * mlon];
        for ml in 0..mlon {
            for nl in 0..nlat {
                z_n2s[ml * nlat + (nlat - 1 - nl)] = z_s2n[ml * nlat + nl];
            }
        }
        let mut ug_n2s = vec![0.0; nlat * mlon];
        let mut vg_n2s = vec![0.0; nlat * mlon];
        z2geouv(
            &z_n2s,
            nlat,
            mlon,
            -999.0,
            &glon,
            &glat_n2s,
            &mut ug_n2s,
            &mut vg_n2s,
            1,
        )
        .unwrap();

        for ml in 0..mlon {
            for nl in 0..nlat {
                let rev = nlat - 1 - nl;
                assert!((ug_n2s[ml * nlat + rev] - ug_s2n[ml * nlat + nl]).abs() < 1e-14);
                assert!((vg_n2s[ml * nlat + rev] - vg_s2n[ml * nlat + nl]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn test_non_cyclic_boundary_doubling_and_analytic_slope() {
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
        for nl in 0..nlat {
            let v_interior = vg[nlat + nl];
            assert!((vg[nl] - v_interior).abs() < 1e-13);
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
        z[1] = -999.0;

        let mut ug = vec![0.0; 9];
        let mut vg = vec![0.0; 9];
        z2geouv(&z, nlat, mlon, -999.0, &glon, &glat, &mut ug, &mut vg, 0).unwrap();
        assert_ne!(ug[nlat + 1], -999.0);
        assert_eq!(vg[nlat + 1], -999.0);

        z[1] = f64::NAN;
        z2geouv(&z, nlat, mlon, f64::NAN, &glon, &glat, &mut ug, &mut vg, 0).unwrap();
        assert!(ug[nlat + 1].is_finite());
        assert!(vg[nlat + 1].is_nan());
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

        let glat = [-45.0, -15.0, 15.0, 45.0];
        let glon = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0];
        let nlat = glat.len();
        let mlon = glon.len();
        let slice_len = nlat * mlon;
        let base_z = make_f_order_z(&glat, &glon);

        let n3rd = 800;
        let mut z3 = Vec::with_capacity(n3rd * slice_len);
        for k in 0..n3rd {
            let scale = 1.0 + 0.01 * (k as f64);
            z3.extend(base_z.iter().map(|&v| v * scale));
        }
        let mut ug3 = vec![0.0; n3rd * slice_len];
        let mut vg3 = vec![0.0; n3rd * slice_len];
        z2geouv_3d(
            &z3, nlat, mlon, n3rd, -999.0, &glon, &glat, &mut ug3, &mut vg3, 1,
        )
        .unwrap();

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

        let mut ug4 = vec![0.0; n3rd * slice_len];
        let mut vg4 = vec![0.0; n3rd * slice_len];
        z2geouv_4d(
            &z3, nlat, mlon, 20, 40, -999.0, &glon, &glat, &mut ug4, &mut vg4, 1,
        )
        .unwrap();
        assert_eq!(ug4, ug3);
        assert_eq!(vg4, vg3);

        // Verify C-order 2D and 3D fast paths match F-order exactly
        let mut z3_c = vec![0.0; n3rd * slice_len];
        for k in 0..n3rd {
            for ml in 0..mlon {
                for nl in 0..nlat {
                    z3_c[(nl * mlon + ml) * n3rd + k] = z3[k * slice_len + ml * nlat + nl];
                }
            }
        }
        let grid = GeostrophicGrid::new(&glon, &glat, 1, false).unwrap();
        let mut ug3_c: Vec<MaybeUninit<f64>> = vec![MaybeUninit::uninit(); n3rd * slice_len];
        let mut vg3_c: Vec<MaybeUninit<f64>> = vec![MaybeUninit::uninit(); n3rd * slice_len];
        grid.eval_3d_c_order_uninit(&z3_c, n3rd, -999.0, &mut ug3_c, &mut vg3_c);
        for idx in 0..n3rd * slice_len {
            // SAFETY: `eval_3d_c_order_uninit` initialized all `n3rd * slice_len` entries.
            unsafe {
                assert_eq!(ug3_c[idx].assume_init(), ug3[idx]);
                assert_eq!(vg3_c[idx].assume_init(), vg3[idx]);
            }
        }

        // Verify C-order 4D fast path with non-square trailing dims (20, 40) matches F-order
        let (d3, d4) = (20, 40);
        let mut z4_c = vec![0.0; n3rd * slice_len];
        for i4 in 0..d4 {
            for i3 in 0..d3 {
                let k_f = i4 * d3 + i3;
                let k_c = i3 * d4 + i4;
                for ml in 0..mlon {
                    for nl in 0..nlat {
                        z4_c[(nl * mlon + ml) * n3rd + k_c] = z3[k_f * slice_len + ml * nlat + nl];
                    }
                }
            }
        }
        let mut ug4_c: Vec<MaybeUninit<f64>> = vec![MaybeUninit::uninit(); n3rd * slice_len];
        let mut vg4_c: Vec<MaybeUninit<f64>> = vec![MaybeUninit::uninit(); n3rd * slice_len];
        grid.eval_4d_c_order_uninit(&z4_c, d3, d4, -999.0, &mut ug4_c, &mut vg4_c);
        for idx in 0..n3rd * slice_len {
            // SAFETY: `eval_4d_c_order_uninit` initialized all `n3rd * slice_len` entries.
            unsafe {
                assert_eq!(ug4_c[idx].assume_init(), ug4[idx]);
                assert_eq!(vg4_c[idx].assume_init(), vg4[idx]);
            }
        }

        let mut z2_c = vec![0.0; slice_len];
        for ml in 0..mlon {
            for nl in 0..nlat {
                z2_c[nl * mlon + ml] = base_z[ml * nlat + nl];
            }
        }
        let mut ug2_c: Vec<MaybeUninit<f64>> = vec![MaybeUninit::uninit(); slice_len];
        let mut vg2_c: Vec<MaybeUninit<f64>> = vec![MaybeUninit::uninit(); slice_len];
        grid.eval_2d_c_order_uninit(&z2_c, -999.0, &mut ug2_c, &mut vg2_c);
        z2guv(
            &base_z,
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
        for idx in 0..slice_len {
            // SAFETY: `eval_2d_c_order_uninit` initialized all `slice_len` entries.
            unsafe {
                assert_eq!(ug2_c[idx].assume_init(), ug_ref[idx]);
                assert_eq!(vg2_c[idx].assume_init(), vg_ref[idx]);
            }
        }
    }
}
