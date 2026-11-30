//! Pure-Rust Chemke-style barotropic and baroclinic normal-mode growth-rate kernels.
//!
//! Provides exact Pure-Rust ports of:
//! - EISPACK QZ generalized-eigenvalue routines ([`epslon`], [`qzhes`], [`qzit`], [`qzval`])
//! - [`dbarot_growth_rate_1d`]: barotropic growth-rate solver across 200 zonal wavenumbers
//! - [`dbaroc_growth_rate_1d`]: baroclinic growth-rate solver with optional spectrum smoothing
//! - [`dbaroc_growth_rate_profiles`] / [`dbaroc_growth_rate_profiles_layout_uninit`]:
//!   `rayon`-parallel batched baroclinic growth-rate solver with thread-local scratch matrices.

use std::f64::consts::PI;
use std::mem::MaybeUninit;

use rayon::prelude::*;
use skyborn_core::PAR_WORK_THRESHOLD;

/// Earth's angular rotation rate in `s^-1`.
pub const OMEGA: f64 = 7.292e-5;
/// Mean Earth radius in meters.
pub const RADIUS: f64 = 6.371e6;
/// Specific gas constant of dry air in `J kg^-1 K^-1`.
pub const GAS_CONSTANT_DRY: f64 = 287.04;
/// Specific heat capacity of dry air at constant pressure in `J kg^-1 K^-1`.
pub const HEAT_CAPACITY: f64 = 1004.7;
/// Poisson constant `R_d / c_p`.
pub const KAPPA: f64 = GAS_CONSTANT_DRY / HEAT_CAPACITY;
/// Standard reference pressure in Pascals (`1000 hPa`).
pub const REFERENCE_PRESSURE_PA: f64 = 1.0e5;
/// High-resolution zonal wavenumber step in `m^-1`.
pub const WAVENUMBER_STEP: f64 = 1.0e-7;
/// Number of wavenumbers sampled by [`dbarot_growth_rate_1d`].
pub const NWAVENUMBERS: usize = 200;

const DEG_TO_RAD: f64 = PI / 180.0;

/// Describes a borrowed 2D `(nlev, nprofile)` matrix in either Fortran or C memory order.
#[derive(Clone, Copy, Debug)]
pub struct ProfileMatrixView<'a> {
    /// Flat contiguous backing buffer of length `nlev * nprofile`.
    pub data: &'a [f64],
    /// Number of vertical levels (leading dimension in logical `(nlev, nprofile)` shape).
    pub nlev: usize,
    /// Number of independent atmospheric profiles (trailing dimension).
    pub nprofile: usize,
    /// `true` when `data` is column-major (Fortran order: level is contiguous);
    /// `false` when `data` is row-major (C order: profile is contiguous).
    pub is_f_order: bool,
}

impl<'a> ProfileMatrixView<'a> {
    /// Creates a Fortran-order (column-major) view of `(nlev, nprofile)`.
    #[inline]
    pub fn from_f_order(data: &'a [f64], nlev: usize, nprofile: usize) -> Self {
        Self {
            data,
            nlev,
            nprofile,
            is_f_order: true,
        }
    }

    #[inline]
    fn validate(&self, name: &str) -> Result<(), String> {
        let expected = self
            .nlev
            .checked_mul(self.nprofile)
            .ok_or_else(|| format!("{name} size overflow"))?;
        if self.data.len() != expected {
            return Err(format!(
                "{name} buffer length {} does not match nlev * nprofile ({expected})",
                self.data.len()
            ));
        }
        Ok(())
    }

    #[inline]
    fn copy_column_into(&self, col: usize, dst: &mut Vec<f64>) {
        dst.resize(self.nlev, 0.0);
        if self.is_f_order {
            let start = col * self.nlev;
            dst.copy_from_slice(&self.data[start..start + self.nlev]);
        } else {
            let stride = self.nprofile;
            for (lev, slot) in dst.iter_mut().enumerate() {
                *slot = self.data[lev * stride + col];
            }
        }
    }
}

/// Trait unifying writes to initialized slices and [`MaybeUninit`] NumPy buffers.
trait OutSlot<T>: Send {
    fn put(&mut self, val: T);
}

impl<T: Send> OutSlot<T> for T {
    #[inline(always)]
    fn put(&mut self, val: T) {
        *self = val;
    }
}

impl<T: Send> OutSlot<T> for MaybeUninit<T> {
    #[inline(always)]
    fn put(&mut self, val: T) {
        self.write(val);
    }
}

/// Reusable scratch matrices for solving `n x n` generalized QZ eigenproblems.
#[derive(Clone, Debug, Default)]
struct QzScratch {
    n: usize,
    a: Vec<f64>,
    b: Vec<f64>,
    alfr: Vec<f64>,
    alfi: Vec<f64>,
    beta: Vec<f64>,
}

impl QzScratch {
    fn with_order(n: usize) -> Self {
        let nn = n * n;
        Self {
            n,
            a: vec![0.0; nn],
            b: vec![0.0; nn],
            alfr: vec![0.0; n],
            alfi: vec![0.0; n],
            beta: vec![0.0; n],
        }
    }

    fn ensure_order(&mut self, n: usize) {
        self.n = n;
        let nn = n * n;
        if self.a.len() < nn {
            self.a.resize(nn, 0.0);
        }
        if self.b.len() < nn {
            self.b.resize(nn, 0.0);
        }
        if self.alfr.len() < n {
            self.alfr.resize(n, 0.0);
        }
        if self.alfi.len() < n {
            self.alfi.resize(n, 0.0);
        }
        if self.beta.len() < n {
            self.beta.resize(n, 0.0);
        }
    }
}

/// Scratch buffers used by `dbaroc_growth_rate_1d_impl`, kept disjoint from
/// profile-interpolation buffers so `solve_one_profile` can borrow both cleanly.
#[derive(Clone, Debug, Default)]
struct Baroc1dScratch {
    dz1: Vec<f64>,
    dz2: Vec<f64>,
    rho: Vec<f64>,
    nz: Vec<f64>,
    a_diag_linear: Vec<f64>,
    a_lower_coeff: Vec<f64>,
    a_upper_coeff: Vec<f64>,
    b_diag_base: Vec<f64>,
    b_lower_coeff: Vec<f64>,
    b_upper_coeff: Vec<f64>,
    growth: Vec<f64>,
    growth_smoothed: Vec<f64>,
    qz: QzScratch,
}

impl Baroc1dScratch {
    fn with_capacities(nlev_out: usize, wavenumber_count: usize) -> Self {
        let off = nlev_out.saturating_sub(1);
        Self {
            dz1: Vec::with_capacity(off),
            dz2: Vec::with_capacity(nlev_out),
            rho: Vec::with_capacity(nlev_out),
            nz: Vec::with_capacity(off),
            a_diag_linear: Vec::with_capacity(nlev_out),
            a_lower_coeff: Vec::with_capacity(off),
            a_upper_coeff: Vec::with_capacity(off),
            b_diag_base: Vec::with_capacity(nlev_out),
            b_lower_coeff: Vec::with_capacity(off),
            b_upper_coeff: Vec::with_capacity(off),
            growth: Vec::with_capacity(wavenumber_count),
            growth_smoothed: Vec::with_capacity(wavenumber_count),
            qz: QzScratch::with_order(nlev_out),
        }
    }
}

/// Reusable thread-local scratch workspace for batched baroclinic growth-rate profiles.
///
/// Pre-allocating one `BarocProfileScratch` per Rayon worker avoids per-profile and
/// per-wavenumber heap allocations during [`dbaroc_growth_rate_profiles`].
#[derive(Clone, Debug, Default)]
pub struct BarocProfileScratch {
    pressure_work: Vec<f64>,
    values_work: Vec<f64>,
    u_in_col: Vec<f64>,
    t_in_col: Vec<f64>,
    p_target_col: Vec<f64>,
    u_solver: Vec<f64>,
    temperature_solver: Vec<f64>,
    theta_solver: Vec<f64>,
    baroc_1d: Baroc1dScratch,
}

impl BarocProfileScratch {
    /// Creates a scratch workspace pre-sized for profiles with `nlev_in` source levels,
    /// `nlev_out` solver levels, and `wavenumber_count` zonal wavenumber samples.
    pub fn with_capacities(nlev_in: usize, nlev_out: usize, wavenumber_count: usize) -> Self {
        Self {
            pressure_work: Vec::with_capacity(nlev_in),
            values_work: Vec::with_capacity(nlev_in),
            u_in_col: Vec::with_capacity(nlev_in),
            t_in_col: Vec::with_capacity(nlev_in),
            p_target_col: Vec::with_capacity(nlev_out),
            u_solver: Vec::with_capacity(nlev_out),
            temperature_solver: Vec::with_capacity(nlev_out),
            theta_solver: Vec::with_capacity(nlev_out),
            baroc_1d: Baroc1dScratch::with_capacities(nlev_out, wavenumber_count),
        }
    }
}

/// Fortran `SIGN(a, b)` semantics: `|a|` if `b >= 0.0`, `-|a|` if `b < 0.0`.
#[inline(always)]
fn fortran_sign(a: f64, b: f64) -> f64 {
    if b < 0.0 {
        -a.abs()
    } else {
        a.abs()
    }
}

/// 1-based column-major matrix index for leading dimension `nm`.
#[inline(always)]
fn col_idx(nm: usize, row1: usize, col1: usize) -> usize {
    (col1 - 1) * nm + (row1 - 1)
}

#[inline(always)]
fn householder2_unchecked(a1: f64, a2: f64) -> (f64, f64, f64) {
    let s = a1.abs() + a2.abs();
    let u1 = a1 / s;
    let u2 = a2 / s;
    let r = fortran_sign((u1 * u1 + u2 * u2).sqrt(), u1);
    let v1 = -(u1 + r) / r;
    let v2 = -u2 / r;
    (v1, v2, v2 / v1)
}

#[inline(always)]
fn householder2(a1: f64, a2: f64) -> Option<(f64, f64, f64)> {
    let s = a1.abs() + a2.abs();
    if s == 0.0 {
        return None;
    }
    let u1 = a1 / s;
    let u2 = a2 / s;
    let r = fortran_sign((u1 * u1 + u2 * u2).sqrt(), u1);
    let v1 = -(u1 + r) / r;
    let v2 = -u2 / r;
    Some((v1, v2, v2 / v1))
}

#[inline(always)]
fn householder3(a1: f64, a2: f64, a3: f64) -> Option<(f64, f64, f64, f64, f64)> {
    let s = a1.abs() + a2.abs() + a3.abs();
    if s == 0.0 {
        return None;
    }
    let u1 = a1 / s;
    let u2 = a2 / s;
    let u3 = a3 / s;
    let r = fortran_sign((u1 * u1 + u2 * u2 + u3 * u3).sqrt(), u1);
    let v1 = -(u1 + r) / r;
    let v2 = -u2 / r;
    let v3 = -u3 / r;
    Some((v1, v2, v3, v2 / v1, v3 / v1))
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn apply_row_2(
    m: &mut [f64],
    nm: usize,
    r1: usize,
    r2: usize,
    col_start: usize,
    col_end: usize,
    v1: f64,
    v2: f64,
    u2: f64,
) {
    for j in col_start..=col_end {
        let base = (j - 1) * nm;
        let i1 = base + (r1 - 1);
        let i2 = base + (r2 - 1);
        let t = m[i1] + u2 * m[i2];
        m[i1] += t * v1;
        m[i2] += t * v2;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn apply_col_2(
    m: &mut [f64],
    nm: usize,
    c1: usize,
    c2: usize,
    row_start: usize,
    row_end: usize,
    v1: f64,
    v2: f64,
    u2: f64,
) {
    debug_assert_eq!(c1, c2 + 1);
    let r0 = row_start - 1;
    let (left, right) = m.split_at_mut((c1 - 1) * nm);
    let col_c2 = &mut left[(c2 - 1) * nm + r0..(c2 - 1) * nm + row_end];
    let col_c1 = &mut right[r0..row_end];
    for (x1, x2) in col_c1.iter_mut().zip(col_c2.iter_mut()) {
        let t = *x1 + u2 * *x2;
        *x1 += t * v1;
        *x2 += t * v2;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn apply_row_3(
    m: &mut [f64],
    nm: usize,
    r1: usize,
    r2: usize,
    r3: usize,
    col_start: usize,
    col_end: usize,
    v1: f64,
    v2: f64,
    v3: f64,
    u2: f64,
    u3: f64,
) {
    for j in col_start..=col_end {
        let base = (j - 1) * nm;
        let i1 = base + (r1 - 1);
        let i2 = base + (r2 - 1);
        let i3 = base + (r3 - 1);
        let t = m[i1] + u2 * m[i2] + u3 * m[i3];
        m[i1] += t * v1;
        m[i2] += t * v2;
        m[i3] += t * v3;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn apply_col_3(
    m: &mut [f64],
    nm: usize,
    c1: usize,
    c2: usize,
    c3: usize,
    row_start: usize,
    row_end: usize,
    v1: f64,
    v2: f64,
    v3: f64,
    u2: f64,
    u3: f64,
) {
    debug_assert_eq!(c1, c3 + 2);
    debug_assert_eq!(c2, c3 + 1);
    let r0 = row_start - 1;
    let (left1, right1) = m.split_at_mut((c1 - 1) * nm);
    let (left2, mid) = left1.split_at_mut((c2 - 1) * nm);
    let col_c3 = &mut left2[(c3 - 1) * nm + r0..(c3 - 1) * nm + row_end];
    let col_c2 = &mut mid[r0..row_end];
    let col_c1 = &mut right1[r0..row_end];
    for ((x1, x2), x3) in col_c1
        .iter_mut()
        .zip(col_c2.iter_mut())
        .zip(col_c3.iter_mut())
    {
        let t = *x1 + u2 * *x2 + u3 * *x3;
        *x1 += t * v1;
        *x2 += t * v2;
        *x3 += t * v3;
    }
}

/// Estimates unit roundoff in quantities of size `x` (EISPACK `epslon`).
#[inline]
pub fn epslon(x: f64) -> f64 {
    let a = std::hint::black_box(4.0_f64 / 3.0_f64);
    let b = a - 1.0_f64;
    let c = b + b + b;
    let eps = (c - 1.0_f64).abs();
    let eps = if eps == 0.0_f64 { f64::EPSILON } else { eps };
    eps * x.abs()
}

/// First step of the QZ algorithm (EISPACK `qzhes`): reduces `(a, b)` to upper Hessenberg
/// and upper triangular form via orthogonal transformations.
///
/// `a` and `b` are column-major matrices of leading dimension `nm` and order `n`.
pub fn qzhes(nm: usize, n: usize, a: &mut [f64], b: &mut [f64]) {
    if n <= 1 {
        return;
    }
    assert!(
        nm >= n && a.len() >= nm * n && b.len() >= nm * n,
        "qzhes matrix buffers too small for nm={nm}, n={n}"
    );

    let nm1 = n - 1;
    for l in 1..=nm1 {
        let l1 = l + 1;
        let mut s = 0.0;
        let bl_off = (l - 1) * nm;
        for i in l1..=n {
            s += b[bl_off + (i - 1)].abs();
        }
        if s == 0.0 {
            continue;
        }

        s += b[bl_off + (l - 1)].abs();
        let mut r = 0.0;
        for i in l..=n {
            let v = b[bl_off + (i - 1)] / s;
            b[bl_off + (i - 1)] = v;
            r += v * v;
        }

        r = fortran_sign(r.sqrt(), b[bl_off + (l - 1)]);
        b[bl_off + (l - 1)] += r;
        let rho = r * b[bl_off + (l - 1)];

        for j in l1..=n {
            let mut t = 0.0;
            let bj_off = (j - 1) * nm;
            for i in l..=n {
                t += b[bl_off + (i - 1)] * b[bj_off + (i - 1)];
            }
            t = -t / rho;
            for i in l..=n {
                b[bj_off + (i - 1)] += t * b[bl_off + (i - 1)];
            }
        }

        for j in 1..=n {
            let mut t = 0.0;
            let aj_off = (j - 1) * nm;
            for i in l..=n {
                t += b[bl_off + (i - 1)] * a[aj_off + (i - 1)];
            }
            t = -t / rho;
            for i in l..=n {
                a[aj_off + (i - 1)] += t * b[bl_off + (i - 1)];
            }
        }

        b[bl_off + (l - 1)] = -s * r;
        for i in l1..=n {
            b[bl_off + (i - 1)] = 0.0;
        }
    }

    if n == 2 {
        return;
    }

    let nm2 = n - 2;
    for k in 1..=nm2 {
        let nk1 = nm1 - k;
        for lb in 1..=nk1 {
            let l = n - lb;
            let l1 = l + 1;

            let Some((v1, v2, u2)) =
                householder2(a[col_idx(nm, l, k)], a[col_idx(nm, l1, k)])
            else {
                continue;
            };
            apply_row_2(a, nm, l, l1, k, n, v1, v2, u2);
            a[col_idx(nm, l1, k)] = 0.0;
            apply_row_2(b, nm, l, l1, l, n, v1, v2, u2);

            let Some((v1, v2, u2)) =
                householder2(b[col_idx(nm, l1, l1)], b[col_idx(nm, l1, l)])
            else {
                continue;
            };
            apply_col_2(b, nm, l1, l, 1, l1, v1, v2, u2);
            b[col_idx(nm, l1, l)] = 0.0;
            apply_col_2(a, nm, l1, l, 1, n, v1, v2, u2);
        }
    }
}

/// Second step of the QZ algorithm (EISPACK `qzit`): reduces upper Hessenberg `a` to
/// quasi-triangular form while keeping `b` upper triangular.
///
/// Returns `0` on convergence or `j` when `30 * n` iterations are exhausted on block `j`.
/// Stores `epsb` in `b(n, 1)` when `n > 1` for [`qzval`].
pub fn qzit(nm: usize, n: usize, a: &mut [f64], b: &mut [f64], eps1: f64) -> usize {
    if n == 0 {
        return 0;
    }
    assert!(
        nm >= n && a.len() >= nm * n && b.len() >= nm * n,
        "qzit matrix buffers too small for nm={nm}, n={n}"
    );

    let mut ierr = 0usize;
    let mut anorm = 0.0_f64;
    let mut bnorm = 0.0_f64;

    for i in 1..=n {
        let mut ani = if i != 1 {
            a[col_idx(nm, i, i - 1)].abs()
        } else {
            0.0
        };
        let mut bni = 0.0;
        for j in i..=n {
            ani += a[col_idx(nm, i, j)].abs();
            bni += b[col_idx(nm, i, j)].abs();
        }
        if ani > anorm {
            anorm = ani;
        }
        if bni > bnorm {
            bnorm = bni;
        }
    }

    if anorm == 0.0 {
        anorm = 1.0;
    }
    if bnorm == 0.0 {
        bnorm = 1.0;
    }
    let ep = if eps1 > 0.0 { eps1 } else { epslon(1.0) };
    let epsa = ep * anorm;
    let epsb = ep * bnorm;

    let mut lor1: usize;
    let mut enorn: usize;
    let mut en = n;
    let mut itn = 30 * n;

    'step_60: while en > 2 {
        enorn = en;
        let mut its = 0usize;
        let na = en - 1;
        let enm2 = na - 1;

        'step_70: loop {
            let mut ish = 2usize;
            let mut l = 1usize;
            let mut lm1 = 0usize;
            let mut at_95 = false;

            for ll_idx in 1..=en {
                lm1 = en - ll_idx;
                l = lm1 + 1;
                if l == 1 {
                    at_95 = true;
                    break;
                }
                if a[col_idx(nm, l, lm1)].abs() <= epsa {
                    break;
                }
            }

            if !at_95 {
                // Label 90
                a[col_idx(nm, l, lm1)] = 0.0;
                if l >= na {
                    en = lm1;
                    continue 'step_60;
                }
            }

            let mut a1: f64;
            let mut a2: f64;
            let mut a3 = 0.0_f64;
            let mut ld;

            'label_95: loop {
                ld = l;
                let mut sh = 0.0_f64;

                'label_100: loop {
                    let l1 = l + 1;
                    let b11 = b[col_idx(nm, l, l)];
                    if b11.abs() <= epsb {
                        b[col_idx(nm, l, l)] = 0.0;
                        let (v1, v2, u2) =
                            householder2_unchecked(a[col_idx(nm, l, l)], a[col_idx(nm, l1, l)]);
                        apply_row_2(a, nm, l, l1, l, enorn, v1, v2, u2);
                        apply_row_2(b, nm, l, l1, l, enorn, v1, v2, u2);
                        if l != 1 {
                            a[col_idx(nm, l, lm1)] = -a[col_idx(nm, l, lm1)];
                        }
                        lm1 = l;
                        l = l1;
                        // Label 90
                        a[col_idx(nm, l, lm1)] = 0.0;
                        if l >= na {
                            en = lm1;
                            continue 'step_60;
                        }
                        continue 'label_95;
                    }

                    // Label 120
                    let a11 = a[col_idx(nm, l, l)] / b11;
                    let a21 = a[col_idx(nm, l1, l)] / b11;
                    if ish == 1 {
                        // Label 140
                        a1 = a11 - sh;
                        a2 = a21;
                        if l != ld {
                            a[col_idx(nm, l, lm1)] = -a[col_idx(nm, l, lm1)];
                        }
                        break 'label_95;
                    }

                    if itn == 0 {
                        ierr = en;
                        break 'step_60;
                    }
                    if its == 10 {
                        // Label 155: ad hoc shift
                        a1 = 0.0;
                        a2 = 1.0;
                        a3 = 1.1605;
                        break 'label_95;
                    }

                    let mut b22 = b[col_idx(nm, l1, l1)];
                    if b22.abs() < epsb {
                        b22 = epsb;
                    }
                    let mut b33 = b[col_idx(nm, na, na)];
                    if b33.abs() < epsb {
                        b33 = epsb;
                    }
                    let mut b44 = b[col_idx(nm, en, en)];
                    if b44.abs() < epsb {
                        b44 = epsb;
                    }

                    let a33 = a[col_idx(nm, na, na)] / b33;
                    let a34 = a[col_idx(nm, na, en)] / b44;
                    let a43 = a[col_idx(nm, en, na)] / b33;
                    let a44 = a[col_idx(nm, en, en)] / b44;
                    let b34 = b[col_idx(nm, na, en)] / b44;
                    let t = 0.5 * (a43 * b34 - a33 - a44);
                    let r = t * t + a34 * a43 - a33 * a44;
                    if r < 0.0 {
                        // Label 150: double shift
                        let a12 = a[col_idx(nm, l, l1)] / b22;
                        let a22 = a[col_idx(nm, l1, l1)] / b22;
                        let b12 = b[col_idx(nm, l, l1)] / b22;
                        a1 = ((a33 - a11) * (a44 - a11) - a34 * a43 + a43 * b34 * a11) / a21
                            + a12
                            - a11 * b12;
                        a2 = (a22 - a11) - a21 * b12 - (a33 - a11) - (a44 - a11) + a43 * b34;
                        a3 = a[col_idx(nm, l1 + 1, l1)] / b22;
                        break 'label_95;
                    }

                    // Single shift
                    ish = 1;
                    let r_sqrt = r.sqrt();
                    sh = -t + r_sqrt;
                    let s = -t - r_sqrt;
                    if (s - a44).abs() < (sh - a44).abs() {
                        sh = s;
                    }

                    let mut restarted_100 = false;
                    for ll_idx in ld..=enm2 {
                        l = enm2 + ld - ll_idx;
                        if l == ld {
                            break;
                        }
                        lm1 = l - 1;
                        let l1_inner = l + 1;
                        let mut t_inner = a[col_idx(nm, l, l)];
                        if b[col_idx(nm, l, l)].abs() > epsb {
                            t_inner -= sh * b[col_idx(nm, l, l)];
                        }
                        if a[col_idx(nm, l, lm1)].abs()
                            <= (t_inner / a[col_idx(nm, l1_inner, l)]).abs() * epsa
                        {
                            restarted_100 = true;
                            break;
                        }
                    }
                    if restarted_100 {
                        continue 'label_100;
                    }

                    // Label 140
                    a1 = a11 - sh;
                    a2 = a21;
                    if l != ld {
                        a[col_idx(nm, l, lm1)] = -a[col_idx(nm, l, lm1)];
                    }
                    break 'label_95;
                }
            }

            // Label 160
            its += 1;
            itn -= 1;
            lor1 = ld;

            for k in l..=na {
                let notlas = k != na && ish == 2;
                let k1 = k + 1;
                let k2 = k + 2;
                let km1 = k.saturating_sub(1).max(l);
                let ll = en.min(k1 + ish);

                if !notlas {
                    if k != l {
                        a1 = a[col_idx(nm, k, km1)];
                        a2 = a[col_idx(nm, k1, km1)];
                    }
                    let Some((v1, v2, u2)) = householder2(a1, a2) else {
                        continue 'step_70;
                    };
                    apply_row_2(a, nm, k, k1, km1, enorn, v1, v2, u2);
                    apply_row_2(b, nm, k, k1, km1, enorn, v1, v2, u2);
                    if k != l {
                        a[col_idx(nm, k1, km1)] = 0.0;
                    }

                    // Label 240
                    if let Some((v1, v2, u2)) =
                        householder2(b[col_idx(nm, k1, k1)], b[col_idx(nm, k1, k)])
                    {
                        apply_col_2(a, nm, k1, k, lor1, ll, v1, v2, u2);
                        apply_col_2(b, nm, k1, k, lor1, ll, v1, v2, u2);
                        b[col_idx(nm, k1, k)] = 0.0;
                    }
                } else {
                    if k != l {
                        a1 = a[col_idx(nm, k, km1)];
                        a2 = a[col_idx(nm, k1, km1)];
                        a3 = a[col_idx(nm, k2, km1)];
                    }
                    let Some((v1, v2, v3, u2, u3)) = householder3(a1, a2, a3) else {
                        continue;
                    };
                    apply_row_3(a, nm, k, k1, k2, km1, enorn, v1, v2, v3, u2, u3);
                    apply_row_3(b, nm, k, k1, k2, km1, enorn, v1, v2, v3, u2, u3);
                    if k != l {
                        a[col_idx(nm, k1, km1)] = 0.0;
                        a[col_idx(nm, k2, km1)] = 0.0;
                    }

                    // Label 220
                    if let Some((v1, v2, v3, u2, u3)) = householder3(
                        b[col_idx(nm, k2, k2)],
                        b[col_idx(nm, k2, k1)],
                        b[col_idx(nm, k2, k)],
                    ) {
                        apply_col_3(a, nm, k2, k1, k, lor1, ll, v1, v2, v3, u2, u3);
                        apply_col_3(b, nm, k2, k1, k, lor1, ll, v1, v2, v3, u2, u3);
                        b[col_idx(nm, k2, k)] = 0.0;
                        b[col_idx(nm, k2, k1)] = 0.0;
                    }

                    // Label 240
                    if let Some((v1, v2, u2)) =
                        householder2(b[col_idx(nm, k1, k1)], b[col_idx(nm, k1, k)])
                    {
                        apply_col_2(a, nm, k1, k, lor1, ll, v1, v2, u2);
                        apply_col_2(b, nm, k1, k, lor1, ll, v1, v2, u2);
                        b[col_idx(nm, k1, k)] = 0.0;
                    }
                }
            }
        }
    }

    if n > 1 {
        b[col_idx(nm, n, 1)] = epsb;
    }
    ierr
}

/// Third step of the QZ algorithm (EISPACK `qzval`): extracts generalized eigenvalues
/// `(alfr + i * alfi) / beta` from the quasi-triangular/triangular pair `(a, b)`.
pub fn qzval(
    nm: usize,
    n: usize,
    a: &mut [f64],
    b: &mut [f64],
    alfr: &mut [f64],
    alfi: &mut [f64],
    beta: &mut [f64],
) {
    if n == 0 {
        return;
    }
    assert!(
        nm >= n
            && a.len() >= nm * n
            && b.len() >= nm * n
            && alfr.len() >= n
            && alfi.len() >= n
            && beta.len() >= n,
        "qzval buffers too small for nm={nm}, n={n}"
    );

    let epsb = b[col_idx(nm, n, 1)];
    let mut isw = 1usize;

    for nn in 1..=n {
        let en = n + 1 - nn;
        let na = en - 1;
        if isw == 2 {
            isw = 3 - isw;
            continue;
        }
        if en == 1 || a[col_idx(nm, en, na)] == 0.0 {
            let b_ee = b[col_idx(nm, en, en)];
            let mut val = a[col_idx(nm, en, en)];
            if b_ee < 0.0 {
                val = -val;
            }
            alfr[en - 1] = val;
            beta[en - 1] = b_ee.abs();
            alfi[en - 1] = 0.0;
            continue;
        }

        // 2-by-2 block
        enum RealQ {
            Skip,
            FromA,
            FromB,
        }
        let mut need_z = false;
        let mut real_q = RealQ::FromA;
        let mut a1 = 0.0_f64;
        let mut a2 = 0.0_f64;
        let mut an = 0.0_f64;
        let mut bn = 0.0_f64;
        let mut e = 0.0_f64;
        let mut complex_pair = false;
        let mut a11 = 0.0_f64;
        let mut a12 = 0.0_f64;
        let mut a21 = 0.0_f64;
        let mut a22 = 0.0_f64;
        let mut b11 = 0.0_f64;
        let mut b12 = 0.0_f64;
        let mut b22 = 0.0_f64;
        let mut c = 0.0_f64;
        let mut d = 0.0_f64;

        if b[col_idx(nm, na, na)].abs() > epsb {
            if b[col_idx(nm, en, en)].abs() <= epsb {
                a1 = a[col_idx(nm, en, en)];
                a2 = a[col_idx(nm, en, na)];
                need_z = true;
                real_q = RealQ::Skip;
            } else {
                an = a[col_idx(nm, na, na)].abs()
                    + a[col_idx(nm, na, en)].abs()
                    + a[col_idx(nm, en, na)].abs()
                    + a[col_idx(nm, en, en)].abs();
                bn = b[col_idx(nm, na, na)].abs()
                    + b[col_idx(nm, na, en)].abs()
                    + b[col_idx(nm, en, en)].abs();
                a11 = a[col_idx(nm, na, na)] / an;
                a12 = a[col_idx(nm, na, en)] / an;
                a21 = a[col_idx(nm, en, na)] / an;
                a22 = a[col_idx(nm, en, en)] / an;
                b11 = b[col_idx(nm, na, na)] / bn;
                b12 = b[col_idx(nm, na, en)] / bn;
                b22 = b[col_idx(nm, en, en)] / bn;
                e = a11 / b11;
                let ei = a22 / b22;
                let s = a21 / (b11 * b22);
                let mut t = (a22 - e * b22) / b22;
                if e.abs() > ei.abs() {
                    e = ei;
                    t = (a11 - e * b11) / b11;
                }
                c = 0.5 * (t - s * b12);
                d = c * c + s * (a12 - e * b12);
                if d < 0.0 {
                    complex_pair = true;
                } else {
                    e += c + fortran_sign(d.sqrt(), c);
                    a11 -= e * b11;
                    a12 -= e * b12;
                    a22 -= e * b22;
                    if a11.abs() + a12.abs() < a21.abs() + a22.abs() {
                        a1 = a22;
                        a2 = a21;
                    } else {
                        a1 = a12;
                        a2 = a11;
                    }
                    need_z = true;
                    real_q = if an < e.abs() * bn {
                        RealQ::FromA
                    } else {
                        RealQ::FromB
                    };
                }
            }
        }

        if !complex_pair {
            if need_z {
                let (v1, v2, u2) = householder2_unchecked(a1, a2);
                apply_col_2(a, nm, en, na, 1, en, v1, v2, u2);
                apply_col_2(b, nm, en, na, 1, en, v1, v2, u2);
            }

            let q_pair = match real_q {
                RealQ::Skip => None,
                RealQ::FromA => Some((a[col_idx(nm, na, na)], a[col_idx(nm, en, na)])),
                RealQ::FromB => Some((b[col_idx(nm, na, na)], b[col_idx(nm, en, na)])),
            };
            if let Some((q1, q2)) = q_pair {
                if let Some((v1, v2, u2)) = householder2(q1, q2) {
                    apply_row_2(a, nm, na, en, na, n, v1, v2, u2);
                    apply_row_2(b, nm, na, en, na, n, v1, v2, u2);
                }
            }

            a[col_idx(nm, en, na)] = 0.0;
            b[col_idx(nm, en, na)] = 0.0;
            let b_nn = b[col_idx(nm, na, na)];
            let b_ee = b[col_idx(nm, en, en)];
            alfr[na - 1] = if b_nn < 0.0 {
                -a[col_idx(nm, na, na)]
            } else {
                a[col_idx(nm, na, na)]
            };
            alfr[en - 1] = if b_ee < 0.0 {
                -a[col_idx(nm, en, en)]
            } else {
                a[col_idx(nm, en, en)]
            };
            beta[na - 1] = b_nn.abs();
            beta[en - 1] = b_ee.abs();
            alfi[en - 1] = 0.0;
            alfi[na - 1] = 0.0;
            isw = 3 - isw;
        } else {
            // Two complex roots (label 480)
            e += c;
            let ei = (-d).sqrt();
            let a11r = a11 - e * b11;
            let a11i = ei * b11;
            let a12r = a12 - e * b12;
            let a12i = ei * b12;
            let a22r = a22 - e * b22;
            let a22i = ei * b22;

            let (z1, z1i, z2, z2i) = if a11r.abs() + a11i.abs() + a12r.abs() + a12i.abs()
                < a21.abs() + a22r.abs() + a22i.abs()
            {
                (a22r, a22i, -a21, 0.0)
            } else {
                (a12r, a12i, -a11r, -a11i)
            };

            let mut cz = (z1 * z1 + z1i * z1i).sqrt();
            let (szr, szi) = if cz == 0.0 {
                (1.0, 0.0)
            } else {
                let szr0 = (z1 * z2 + z1i * z2i) / cz;
                let szi0 = (z1 * z2i - z1i * z2) / cz;
                let r = (cz * cz + szr0 * szr0 + szi0 * szi0).sqrt();
                cz /= r;
                (szr0 / r, szi0 / r)
            };

            let (q1, q1i, q2, q2i) = if an < (e.abs() + ei) * bn {
                (
                    cz * a11 + szr * a12,
                    szi * a12,
                    cz * a21 + szr * a22,
                    szi * a22,
                )
            } else {
                (
                    cz * b11 + szr * b12,
                    szi * b12,
                    szr * b22,
                    szi * b22,
                )
            };

            let mut cq = (q1 * q1 + q1i * q1i).sqrt();
            let (sqr, sqi) = if cq == 0.0 {
                (1.0, 0.0)
            } else {
                let sqr0 = (q1 * q2 + q1i * q2i) / cq;
                let sqi0 = (q1 * q2i - q1i * q2) / cq;
                let r = (cq * cq + sqr0 * sqr0 + sqi0 * sqi0).sqrt();
                cq /= r;
                (sqr0 / r, sqi0 / r)
            };

            let ssr = sqr * szr + sqi * szi;
            let ssi = sqr * szi - sqi * szr;

            for step in 1..=2 {
                let (tr, ti, dr, di) = if step == 1 {
                    (
                        cq * cz * a11 + cq * szr * a12 + sqr * cz * a21 + ssr * a22,
                        cq * szi * a12 - sqi * cz * a21 + ssi * a22,
                        cq * cz * b11 + cq * szr * b12 + ssr * b22,
                        cq * szi * b12 + ssi * b22,
                    )
                } else {
                    (
                        ssr * a11 - sqr * cz * a12 - cq * szr * a21 + cq * cz * a22,
                        -ssi * a11 - sqi * cz * a12 + cq * szi * a21,
                        ssr * b11 - sqr * cz * b12 + cq * cz * b22,
                        -ssi * b11 - sqi * cz * b12,
                    )
                };
                let t = ti * dr - tr * di;
                let j = if t < 0.0 { en } else { na };
                let r = (dr * dr + di * di).sqrt();
                beta[j - 1] = bn * r;
                alfr[j - 1] = an * (tr * dr + ti * di) / r;
                alfi[j - 1] = an * t / r;
            }

            isw = 3 - isw;
        }
    }

    b[col_idx(nm, n, 1)] = epsb;
}

/// Solves the `n x n` generalized eigenvalue problem `A x = lambda B x` via QZ and
/// returns `(max_imag, info)`, where `info == 0` on success.
pub fn generalized_eig_max_imag(
    n: usize,
    a: &mut [f64],
    b: &mut [f64],
    alfr: &mut [f64],
    alfi: &mut [f64],
    beta: &mut [f64],
) -> Result<(f64, i32), String> {
    if n == 0 {
        return Ok((f64::NAN, 1));
    }
    let nn = n
        .checked_mul(n)
        .ok_or_else(|| "matrix order overflow".to_string())?;
    if a.len() < nn || b.len() < nn || alfr.len() < n || alfi.len() < n || beta.len() < n {
        return Err("generalized_eig_max_imag workspace buffers are too small".to_string());
    }

    qzhes(n, n, a, b);
    let info = qzit(n, n, a, b, 0.0);
    if info != 0 {
        return Ok((f64::NAN, info as i32));
    }
    qzval(n, n, a, b, alfr, alfi, beta);

    let mut max_imag = f64::NAN;
    let mut has_valid = false;
    for i in 0..n {
        let bi = beta[i];
        if bi.abs() <= f64::MIN_POSITIVE {
            continue;
        }
        let imag_part = alfi[i] / bi;
        if !has_valid {
            max_imag = imag_part;
            has_valid = true;
        } else {
            max_imag = max_imag.max(imag_part);
        }
    }

    if !has_valid {
        Ok((f64::NAN, 1))
    } else {
        Ok((max_imag, 0))
    }
}

#[inline]
fn max_non_nan(values: &[f64]) -> Option<f64> {
    let mut best = f64::NAN;
    let mut has_valid = false;
    for &v in values {
        if v.is_nan() {
            continue;
        }
        if !has_valid {
            best = v;
            has_valid = true;
        } else if v > best {
            best = v;
        }
    }
    if has_valid {
        Some(best)
    } else {
        None
    }
}

/// Linearly (`interp_kind == 1`) or log-linearly (`interp_kind == 2`) interpolates one
/// strictly monotonic pressure profile onto `target_pressure` without extrapolation.
///
/// Returns status `ier`: `0` on success, `1` when `source_pressure` is invalid or non-monotonic,
/// `2` when `target_pressure` is not strictly increasing, `3` when log interpolation encounters
/// non-positive pressure, and `4` when a target pressure lies outside the source range.
pub fn interp_pressure_profile_no_extrap(
    source_pressure: &[f64],
    source_values: &[f64],
    target_pressure: &[f64],
    interp_kind: i32,
    target_values: &mut [f64],
) -> Result<i32, String> {
    if source_pressure.len() != source_values.len() {
        return Err("source_pressure and source_values must have the same length".to_string());
    }
    if target_values.len() != target_pressure.len() {
        return Err("target_values and target_pressure must have the same length".to_string());
    }
    let mut p_work = Vec::with_capacity(source_pressure.len());
    let mut v_work = Vec::with_capacity(source_values.len());
    Ok(interp_pressure_profile_no_extrap_with_scratch(
        source_pressure,
        source_values,
        target_pressure,
        interp_kind,
        target_values,
        &mut p_work,
        &mut v_work,
    ))
}

fn interp_pressure_profile_no_extrap_with_scratch(
    source_pressure: &[f64],
    source_values: &[f64],
    target_pressure: &[f64],
    interp_kind: i32,
    target_values: &mut [f64],
    pressure_work: &mut Vec<f64>,
    values_work: &mut Vec<f64>,
) -> i32 {
    let nin = source_pressure.len();
    let nout = target_pressure.len();
    target_values.fill(0.0);

    if nin < 2 {
        return 1;
    }

    pressure_work.clear();
    values_work.clear();
    if source_pressure[0] > source_pressure[nin - 1] {
        pressure_work.extend(source_pressure.iter().rev().copied());
        values_work.extend(source_values.iter().rev().copied());
    } else {
        pressure_work.extend_from_slice(source_pressure);
        values_work.extend_from_slice(source_values);
    }

    for idx in 0..nin - 1 {
        if pressure_work[idx] >= pressure_work[idx + 1] {
            return 1;
        }
    }

    if nout > 1 {
        for idx in 0..nout - 1 {
            if target_pressure[idx] >= target_pressure[idx + 1] {
                return 2;
            }
        }
    }

    if interp_kind == 2
        && (pressure_work.iter().any(|&p| p <= 0.0) || target_pressure.iter().any(|&p| p <= 0.0))
    {
        return 3;
    }

    let mut jdx = 0usize;
    for idx in 0..nout {
        let target_level = target_pressure[idx];
        if target_level < pressure_work[0] || target_level > pressure_work[nin - 1] {
            return 4;
        }
        while jdx < nin - 2 && target_level > pressure_work[jdx + 1] {
            jdx += 1;
        }
        if target_level == pressure_work[jdx] {
            target_values[idx] = values_work[jdx];
            continue;
        }
        if target_level == pressure_work[jdx + 1] {
            target_values[idx] = values_work[jdx + 1];
            continue;
        }

        let source_lo = pressure_work[jdx];
        let source_hi = pressure_work[jdx + 1];
        let value_lo = values_work[jdx];
        let value_hi = values_work[jdx + 1];
        if interp_kind == 1 {
            let delta_pressure = source_hi - source_lo;
            target_values[idx] =
                value_lo + ((value_hi - value_lo) / delta_pressure) * (target_level - source_lo);
        } else {
            let delta_pressure = source_hi.ln() - source_lo.ln();
            target_values[idx] = value_lo
                + ((value_hi - value_lo) / delta_pressure) * (target_level.ln() - source_lo.ln());
        }
    }

    0
}

/// Applies a centered running mean of width `window` while ignoring `NaN` samples.
pub fn apply_centered_running_mean(
    values: &[f64],
    window: i32,
    smoothed: &mut [f64],
) -> Result<(), String> {
    if smoothed.len() != values.len() {
        return Err("smoothed and values must have the same length".to_string());
    }
    apply_centered_running_mean_unchecked(values, window, smoothed);
    Ok(())
}

fn apply_centered_running_mean_unchecked(values: &[f64], window: i32, smoothed: &mut [f64]) {
    if window <= 1 {
        smoothed.copy_from_slice(values);
        return;
    }
    let n = values.len();
    if n == 0 {
        return;
    }
    let half_window = (window as usize) / 2;
    for (i, dst) in smoothed.iter_mut().enumerate() {
        let j_start = i.saturating_sub(half_window);
        let j_end = (i + half_window).min(n - 1);
        let mut value_sum = 0.0_f64;
        let mut count_valid = 0usize;
        for &v in &values[j_start..=j_end] {
            if v.is_nan() {
                continue;
            }
            value_sum += v;
            count_valid += 1;
        }
        *dst = if count_valid > 0 {
            value_sum / (count_valid as f64)
        } else {
            f64::NAN
        };
    }
}

/// Collapses a barotropic growth-rate spectrum to `(max_growth, ier)`.
///
/// Returns `ier = 0` on success, or `ier = 200` when no finite (non-`NaN`) sample exists.
pub fn finalize_barot_growth(growth: &[f64]) -> (f64, i32) {
    match max_non_nan(growth) {
        Some(v) => (v, 0),
        None => (f64::NAN, 200),
    }
}

/// Smooths a baroclinic growth-rate spectrum, locates the last turning point, and returns
/// the peak value up to that point together with status `ier` (`0`, `300`, or `301`).
pub fn finalize_baroc_growth(growth: &[f64], smooth_window: i32) -> (f64, i32) {
    let mut growth_used = vec![0.0_f64; growth.len()];
    finalize_baroc_growth_with_scratch(growth, smooth_window, &mut growth_used)
}

fn finalize_baroc_growth_with_scratch(
    growth: &[f64],
    smooth_window: i32,
    growth_used: &mut [f64],
) -> (f64, i32) {
    apply_centered_running_mean_unchecked(growth, smooth_window, growth_used);

    let mut last_turn: Option<usize> = None;
    for i in 0..growth_used.len().saturating_sub(1) {
        let g0 = growth_used[i];
        let g1 = growth_used[i + 1];
        if g0.is_nan() || g1.is_nan() {
            continue;
        }
        if g0 - g1 > 0.0 {
            last_turn = Some(i);
        }
    }

    let Some(lt) = last_turn else {
        return (f64::NAN, 300);
    };

    match max_non_nan(&growth_used[..=lt + 1]) {
        Some(v) => (v, 0),
        None => (f64::NAN, 301),
    }
}

/// Assembles and solves the tridiagonal generalized eigenproblem `A(k) psi = lambda B(k) psi`
/// at wavenumber `kval`, returning `Some(max_imag)` when `generalized_eig_max_imag` succeeds.
#[allow(clippy::too_many_arguments)]
#[inline]
fn solve_tridiag_mode_at_k(
    n_order: usize,
    u: &[f64],
    a_diag_linear: &[f64],
    a_lower_coeff: &[f64],
    a_upper_coeff: &[f64],
    b_diag_base: &[f64],
    b_lower_coeff: &[f64],
    b_upper_coeff: &[f64],
    kval: f64,
    qz: &mut QzScratch,
) -> Option<f64> {
    let nn = n_order * n_order;
    qz.ensure_order(n_order);
    let a = &mut qz.a[..nn];
    let b = &mut qz.b[..nn];
    a.fill(0.0);
    b.fill(0.0);

    let kval2 = kval * kval;
    let kval3 = kval2 * kval;

    for n in 0..n_order {
        let diag = n * n_order + n;
        a[diag] = kval * a_diag_linear[n] - kval3 * u[n];
        b[diag] = b_diag_base[n] - kval2;
    }
    for n in 0..n_order - 1 {
        let lower = n * n_order + (n + 1);
        let upper = (n + 1) * n_order + n;
        a[lower] = kval * a_lower_coeff[n];
        a[upper] = kval * a_upper_coeff[n];
        b[lower] = b_lower_coeff[n];
        b[upper] = b_upper_coeff[n];
    }

    let (max_imag, info) = generalized_eig_max_imag(
        n_order,
        a,
        b,
        &mut qz.alfr[..n_order],
        &mut qz.alfi[..n_order],
        &mut qz.beta[..n_order],
    )
    .ok()?;
    if info == 0 {
        Some(max_imag)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_wavenumber_spectrum(
    n_order: usize,
    u: &[f64],
    a_diag_linear: &[f64],
    a_lower_coeff: &[f64],
    a_upper_coeff: &[f64],
    b_diag_base: &[f64],
    b_lower_coeff: &[f64],
    b_upper_coeff: &[f64],
    wavenumber_factor: f64,
    growth: &mut [f64],
    qz_seq: Option<&mut QzScratch>,
) {
    let nw = growth.len();
    growth.fill(f64::NAN);

    let use_par = qz_seq.is_none()
        && nw >= 2
        && nw
            .saturating_mul(n_order)
            .saturating_mul(n_order)
            >= PAR_WORK_THRESHOLD;

    if use_par {
        growth.par_iter_mut().enumerate().for_each_init(
            || QzScratch::with_order(n_order),
            |qz, (k, slot)| {
                let kval = (k as f64) * wavenumber_factor;
                if let Some(g) = solve_tridiag_mode_at_k(
                    n_order,
                    u,
                    a_diag_linear,
                    a_lower_coeff,
                    a_upper_coeff,
                    b_diag_base,
                    b_lower_coeff,
                    b_upper_coeff,
                    kval,
                    qz,
                ) {
                    *slot = g;
                }
            },
        );
    } else {
        let mut owned_qz;
        let qz = match qz_seq {
            Some(s) => s,
            None => {
                owned_qz = QzScratch::with_order(n_order);
                &mut owned_qz
            }
        };
        for (k, slot) in growth.iter_mut().enumerate() {
            let kval = (k as f64) * wavenumber_factor;
            if let Some(g) = solve_tridiag_mode_at_k(
                n_order,
                u,
                a_diag_linear,
                a_lower_coeff,
                a_upper_coeff,
                b_diag_base,
                b_lower_coeff,
                b_upper_coeff,
                kval,
                qz,
            ) {
                *slot = g;
            }
        }
    }
}

/// Computes the Chemke-style barotropic growth rate for a latitude profile `(lat, u)`.
///
/// Returns `(max_growth, ier)` where `ier == 0` on success, `1` when `lat.len() < 3`,
/// and `200` when no finite growth-rate sample exists.
pub fn dbarot_growth_rate_1d(lat: &[f64], u: &[f64]) -> Result<(f64, i32), String> {
    if lat.len() != u.len() {
        return Err("lat and u must have the same length".to_string());
    }
    let nlat = lat.len();
    if nlat < 3 {
        return Ok((f64::NAN, 1));
    }

    let mut y = Vec::with_capacity(nlat);
    let mut beta_arr = Vec::with_capacity(nlat);
    for &phi in lat {
        let rad = DEG_TO_RAD * phi;
        y.push(rad * RADIUS);
        beta_arr.push(2.0 * OMEGA * rad.cos() / RADIUS);
    }

    let mut dy1 = Vec::with_capacity(nlat - 1);
    let mut dy = Vec::with_capacity(nlat - 1);
    for i in 0..nlat - 1 {
        dy1.push((y[i + 1] + y[i]) * 0.5);
        let mid_cos = (DEG_TO_RAD * ((lat[i + 1] + lat[i]) * 0.5)).cos();
        dy.push((y[i + 1] - y[i]) * mid_cos);
    }

    let mut dy2 = Vec::with_capacity(nlat - 2);
    for i in 0..nlat - 2 {
        dy2.push(dy1[i + 1] - dy1[i]);
    }

    let y1 = dy[0];
    let y2 = dy[nlat - 2];

    let mut a_diag_linear = vec![0.0_f64; nlat];
    let mut a_lower_coeff = vec![0.0_f64; nlat - 1];
    let mut a_upper_coeff = vec![0.0_f64; nlat - 1];
    let mut b_diag_base = vec![0.0_f64; nlat];
    let mut b_lower_coeff = vec![0.0_f64; nlat - 1];
    let mut b_upper_coeff = vec![0.0_f64; nlat - 1];

    a_diag_linear[0] = beta_arr[0]
        + u[0] / y1 * (-1.0 / y1 - 1.0 / dy[0])
        - (1.0 / y1) * (((-u[0]) / y1) - ((u[0] - u[1]) / dy[0]));
    b_diag_base[0] = (1.0 / y1) * (-1.0 / y1 - 1.0 / dy[0]);
    a_upper_coeff[0] = u[0] / (y1 * dy[0]);
    b_upper_coeff[0] = 1.0 / (y1 * dy[0]);

    for n in 1..nlat - 1 {
        a_lower_coeff[n - 1] = u[n] / (dy2[n - 1] * dy[n - 1]);
        a_upper_coeff[n] = u[n] / (dy2[n - 1] * dy[n]);
        a_diag_linear[n] = beta_arr[n]
            + u[n] / dy2[n - 1] * (-1.0 / dy[n - 1] - 1.0 / dy[n])
            - (1.0 / dy2[n - 1])
                * (((u[n - 1] - u[n]) / dy[n - 1]) - ((u[n] - u[n + 1]) / dy[n]));
        b_lower_coeff[n - 1] = 1.0 / (dy2[n - 1] * dy[n - 1]);
        b_upper_coeff[n] = 1.0 / (dy2[n - 1] * dy[n]);
        b_diag_base[n] = (1.0 / dy2[n - 1]) * (-1.0 / dy[n - 1] - 1.0 / dy[n]);
    }

    let last = nlat - 1;
    a_lower_coeff[last - 1] = u[last] / (y2 * dy[last - 1]);
    b_lower_coeff[last - 1] = 1.0 / (y2 * dy[last - 1]);
    a_diag_linear[last] = beta_arr[last]
        + u[last] / y2 * (-1.0 / dy[last - 1] - 1.0 / y2)
        - (1.0 / y2) * (((u[last - 1] - u[last]) / dy[last - 1]) - u[last] / y2);
    b_diag_base[last] = (1.0 / y2) * (-1.0 / dy[last - 1] - 1.0 / y2);

    let mut growth = [f64::NAN; NWAVENUMBERS];
    solve_wavenumber_spectrum(
        nlat,
        u,
        &a_diag_linear,
        &a_lower_coeff,
        &a_upper_coeff,
        &b_diag_base,
        &b_lower_coeff,
        &b_upper_coeff,
        WAVENUMBER_STEP,
        &mut growth,
        None,
    );

    Ok(finalize_barot_growth(&growth))
}

#[allow(clippy::too_many_arguments)]
fn dbaroc_growth_rate_1d_impl(
    u: &[f64],
    theta: &[f64],
    pressure: &[f64],
    temperature: &[f64],
    f_cor: f64,
    beta: f64,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: f64,
    scratch: &mut Baroc1dScratch,
    allow_k_par: bool,
) -> (f64, i32) {
    let nlev = u.len();
    if nlev < 3 {
        return (f64::NAN, 1);
    }
    if smooth_window < 1 {
        return (f64::NAN, 2);
    }
    if wavenumber_count < 2 {
        return (f64::NAN, 3);
    }
    if wavenumber_mode != 1 && wavenumber_mode != 2 {
        return (f64::NAN, 4);
    }
    if wavenumber_mode == 2 && zonal_length <= 0.0 {
        return (f64::NAN, 5);
    }

    let nw = wavenumber_count as usize;
    let off = nlev - 1;
    scratch.dz1.resize(off, 0.0);
    scratch.dz2.resize(nlev, 0.0);
    scratch.rho.resize(nlev, 0.0);
    scratch.nz.resize(off, 0.0);
    scratch.a_diag_linear.resize(nlev, 0.0);
    scratch.a_lower_coeff.resize(off, 0.0);
    scratch.a_upper_coeff.resize(off, 0.0);
    scratch.b_diag_base.resize(nlev, 0.0);
    scratch.b_lower_coeff.resize(off, 0.0);
    scratch.b_upper_coeff.resize(off, 0.0);
    scratch.growth.resize(nw, f64::NAN);
    scratch.growth_smoothed.resize(nw, 0.0);

    for i in 0..off {
        scratch.dz1[i] = (pressure[i + 1] + pressure[i]) * 0.5;
    }
    scratch.dz2[0] = pressure[1] - pressure[0];
    for i in 1..off {
        scratch.dz2[i] = scratch.dz1[i] - scratch.dz1[i - 1];
    }
    scratch.dz2[off] = pressure[off] - pressure[off - 1];

    let f2 = f_cor * f_cor;
    for i in 0..nlev {
        scratch.rho[i] = pressure[i] / (GAS_CONSTANT_DRY * temperature[i]);
    }
    for i in 0..off {
        scratch.nz[i] =
            -((theta[i + 1] - theta[i]) * (1.0 / (scratch.rho[i] * theta[i])));
    }

    let dz2 = &scratch.dz2;
    let nz = &scratch.nz;

    scratch.a_diag_linear[0] = beta
        + u[0] * f2 / dz2[0] * (-1.0 / nz[0])
        - f2 / dz2[0] * ((u[1] - u[0]) / nz[0]);
    scratch.b_diag_base[0] = f2 / dz2[0] * (-1.0 / nz[0]);
    scratch.a_upper_coeff[0] = u[0] * f2 / (dz2[0] * nz[0]);
    scratch.b_upper_coeff[0] = f2 / (dz2[0] * nz[0]);

    for n in 1..off {
        scratch.a_lower_coeff[n - 1] = u[n] * f2 / (dz2[n] * nz[n - 1]);
        scratch.a_upper_coeff[n] = u[n] * f2 / (dz2[n] * nz[n]);
        scratch.a_diag_linear[n] = beta
            + u[n] * f2 / dz2[n] * (-1.0 / nz[n - 1] - 1.0 / nz[n])
            - f2 / dz2[n] * (((u[n - 1] - u[n]) / nz[n - 1]) - ((u[n] - u[n + 1]) / nz[n]));
        scratch.b_lower_coeff[n - 1] = f2 / (dz2[n] * nz[n - 1]);
        scratch.b_upper_coeff[n] = f2 / (dz2[n] * nz[n]);
        scratch.b_diag_base[n] = f2 / dz2[n] * (-1.0 / nz[n - 1] - 1.0 / nz[n]);
    }

    scratch.a_lower_coeff[off - 1] = u[off] * f2 / (dz2[off] * nz[off - 1]);
    scratch.b_lower_coeff[off - 1] = f2 / (dz2[off] * nz[off - 1]);
    scratch.a_diag_linear[off] = beta
        + u[off] * f2 / dz2[off] * (-1.0 / nz[off - 1])
        - f2 / dz2[off] * ((u[off - 1] - u[off]) / nz[off - 1]);
    scratch.b_diag_base[off] = f2 / dz2[off] * (-1.0 / nz[off - 1]);

    let wavenumber_factor = if wavenumber_mode == 1 {
        WAVENUMBER_STEP
    } else {
        2.0 * PI / zonal_length
    };

    solve_wavenumber_spectrum(
        nlev,
        u,
        &scratch.a_diag_linear,
        &scratch.a_lower_coeff,
        &scratch.a_upper_coeff,
        &scratch.b_diag_base,
        &scratch.b_lower_coeff,
        &scratch.b_upper_coeff,
        wavenumber_factor,
        &mut scratch.growth[..nw],
        if allow_k_par {
            None
        } else {
            Some(&mut scratch.qz)
        },
    );

    finalize_baroc_growth_with_scratch(
        &scratch.growth[..nw],
        smooth_window,
        &mut scratch.growth_smoothed[..nw],
    )
}

/// Computes the Chemke-style baroclinic growth rate for a single vertical profile.
///
/// Returns `(max_growth, ier)` matching `growth_rate_kernels.f90::dbaroc_growth_rate_1d`:
/// `0` on success, `1..=5` on invalid input parameters, `300` when no turning point is found,
/// and `301` when no valid sample remains after smoothing.
#[allow(clippy::too_many_arguments)]
pub fn dbaroc_growth_rate_1d(
    u: &[f64],
    theta: &[f64],
    pressure: &[f64],
    temperature: &[f64],
    f_cor: f64,
    beta: f64,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: f64,
) -> Result<(f64, i32), String> {
    let nlev = u.len();
    if theta.len() != nlev || pressure.len() != nlev || temperature.len() != nlev {
        return Err("all 1D inputs must have the same length".to_string());
    }
    let nw = usize::try_from(wavenumber_count).unwrap_or(0);
    let mut scratch = Baroc1dScratch::with_capacities(nlev, nw);
    Ok(dbaroc_growth_rate_1d_impl(
        u,
        theta,
        pressure,
        temperature,
        f_cor,
        beta,
        smooth_window,
        wavenumber_mode,
        wavenumber_count,
        zonal_length,
        &mut scratch,
        true,
    ))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn solve_one_profile(
    col: usize,
    u_input: &ProfileMatrixView<'_>,
    temperature_input: &ProfileMatrixView<'_>,
    source_pressure: &[f64],
    target_pressure: &ProfileMatrixView<'_>,
    f_cor: f64,
    beta: f64,
    interp_kind: i32,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: f64,
    scratch: &mut BarocProfileScratch,
    allow_k_par: bool,
) -> (f64, i32) {
    let nlev_in = u_input.nlev;
    let nlev_out = target_pressure.nlev;

    let u_src: &[f64] = if u_input.is_f_order {
        let off = col * nlev_in;
        &u_input.data[off..off + nlev_in]
    } else {
        u_input.copy_column_into(col, &mut scratch.u_in_col);
        &scratch.u_in_col
    };

    let t_src: &[f64] = if temperature_input.is_f_order {
        let off = col * nlev_in;
        &temperature_input.data[off..off + nlev_in]
    } else {
        temperature_input.copy_column_into(col, &mut scratch.t_in_col);
        &scratch.t_in_col
    };

    let p_target: &[f64] = if target_pressure.is_f_order {
        let off = col * nlev_out;
        &target_pressure.data[off..off + nlev_out]
    } else {
        target_pressure.copy_column_into(col, &mut scratch.p_target_col);
        &scratch.p_target_col
    };

    scratch.u_solver.resize(nlev_out, 0.0);
    let interp_u = interp_pressure_profile_no_extrap_with_scratch(
        source_pressure,
        u_src,
        p_target,
        interp_kind,
        &mut scratch.u_solver,
        &mut scratch.pressure_work,
        &mut scratch.values_work,
    );
    if interp_u != 0 {
        return (f64::NAN, 100);
    }

    scratch.temperature_solver.resize(nlev_out, 0.0);
    let interp_t = interp_pressure_profile_no_extrap_with_scratch(
        source_pressure,
        t_src,
        p_target,
        interp_kind,
        &mut scratch.temperature_solver,
        &mut scratch.pressure_work,
        &mut scratch.values_work,
    );
    if interp_t != 0 {
        return (f64::NAN, 100);
    }

    scratch.theta_solver.resize(nlev_out, 0.0);
    for idx in 0..nlev_out {
        scratch.theta_solver[idx] = scratch.temperature_solver[idx]
            * (REFERENCE_PRESSURE_PA / p_target[idx]).powf(KAPPA);
    }

    dbaroc_growth_rate_1d_impl(
        &scratch.u_solver,
        &scratch.theta_solver,
        p_target,
        &scratch.temperature_solver,
        f_cor,
        beta,
        smooth_window,
        wavenumber_mode,
        wavenumber_count,
        zonal_length,
        &mut scratch.baroc_1d,
        allow_k_par,
    )
}

#[allow(clippy::too_many_arguments)]
fn dbaroc_growth_rate_profiles_impl<G: OutSlot<f64>, I: OutSlot<i32>>(
    u_input: ProfileMatrixView<'_>,
    temperature_input: ProfileMatrixView<'_>,
    source_pressure: &[f64],
    target_pressure: ProfileMatrixView<'_>,
    f_cor: &[f64],
    beta: &[f64],
    interp_kind: i32,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: &[f64],
    growth: &mut [G],
    ier: &mut [I],
) -> Result<(), String> {
    u_input.validate("u_input")?;
    temperature_input.validate("temperature_input")?;
    target_pressure.validate("target_pressure")?;

    let nlev_in = u_input.nlev;
    let nprofile = u_input.nprofile;
    let nlev_out = target_pressure.nlev;

    if temperature_input.nlev != nlev_in || temperature_input.nprofile != nprofile {
        return Err("temperature_input shape must match u_input".to_string());
    }
    if target_pressure.nprofile != nprofile {
        return Err("target_pressure profile dimension must match u_input".to_string());
    }
    if source_pressure.len() != nlev_in {
        return Err("source_pressure length must match nlev_in".to_string());
    }
    if f_cor.len() != nprofile || beta.len() != nprofile || zonal_length.len() != nprofile {
        return Err("f_cor, beta, and zonal_length lengths must match nprofile".to_string());
    }
    if growth.len() != nprofile || ier.len() != nprofile {
        return Err("growth and ier output lengths must match nprofile".to_string());
    }

    if nprofile == 0 {
        return Ok(());
    }

    let nw = usize::try_from(wavenumber_count).unwrap_or(0);
    let work_per_profile = nw
        .max(1)
        .saturating_mul(nlev_out.max(1))
        .saturating_mul(nlev_out.max(1));
    let total_work = nprofile.saturating_mul(work_per_profile);

    if nprofile >= 4 && total_work >= PAR_WORK_THRESHOLD {
        growth
            .par_iter_mut()
            .zip(ier.par_iter_mut())
            .enumerate()
            .for_each_init(
                || BarocProfileScratch::with_capacities(nlev_in, nlev_out, nw),
                |scratch, (col, (g_slot, i_slot))| {
                    let (g, code) = solve_one_profile(
                        col,
                        &u_input,
                        &temperature_input,
                        source_pressure,
                        &target_pressure,
                        f_cor[col],
                        beta[col],
                        interp_kind,
                        smooth_window,
                        wavenumber_mode,
                        wavenumber_count,
                        zonal_length[col],
                        scratch,
                        false,
                    );
                    g_slot.put(g);
                    i_slot.put(code);
                },
            );
    } else {
        let mut scratch = BarocProfileScratch::with_capacities(nlev_in, nlev_out, nw);
        let allow_k_par = work_per_profile >= PAR_WORK_THRESHOLD;
        for col in 0..nprofile {
            let (g, code) = solve_one_profile(
                col,
                &u_input,
                &temperature_input,
                source_pressure,
                &target_pressure,
                f_cor[col],
                beta[col],
                interp_kind,
                smooth_window,
                wavenumber_mode,
                wavenumber_count,
                zonal_length[col],
                &mut scratch,
                allow_k_par,
            );
            growth[col].put(g);
            ier[col].put(code);
        }
    }

    Ok(())
}

/// Computes Chemke-style baroclinic growth rates for multiple independent atmospheric
/// profiles using Fortran column-major `(nlev, nprofile)` flat input buffers.
#[allow(clippy::too_many_arguments)]
pub fn dbaroc_growth_rate_profiles(
    u_input: &[f64],
    temperature_input: &[f64],
    source_pressure: &[f64],
    target_pressure: &[f64],
    f_cor: &[f64],
    beta: &[f64],
    interp_kind: i32,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: &[f64],
    growth: &mut [f64],
    ier: &mut [i32],
    nlev_in: usize,
    nprofile: usize,
    nlev_out: usize,
) -> Result<(), String> {
    dbaroc_growth_rate_profiles_impl(
        ProfileMatrixView::from_f_order(u_input, nlev_in, nprofile),
        ProfileMatrixView::from_f_order(temperature_input, nlev_in, nprofile),
        source_pressure,
        ProfileMatrixView::from_f_order(target_pressure, nlev_out, nprofile),
        f_cor,
        beta,
        interp_kind,
        smooth_window,
        wavenumber_mode,
        wavenumber_count,
        zonal_length,
        growth,
        ier,
    )
}

/// Computes batched baroclinic growth rates directly into uninitialized output buffers
/// with support for both Fortran-order and C-order 2D `(nlev, nprofile)` inputs.
///
/// When `Ok(())` is returned, every element of `growth` and `ier` has been initialized.
#[allow(clippy::too_many_arguments)]
pub fn dbaroc_growth_rate_profiles_layout_uninit(
    u_input: ProfileMatrixView<'_>,
    temperature_input: ProfileMatrixView<'_>,
    source_pressure: &[f64],
    target_pressure: ProfileMatrixView<'_>,
    f_cor: &[f64],
    beta: &[f64],
    interp_kind: i32,
    smooth_window: i32,
    wavenumber_mode: i32,
    wavenumber_count: i32,
    zonal_length: &[f64],
    growth: &mut [MaybeUninit<f64>],
    ier: &mut [MaybeUninit<i32>],
) -> Result<(), String> {
    dbaroc_growth_rate_profiles_impl(
        u_input,
        temperature_input,
        source_pressure,
        target_pressure,
        f_cor,
        beta,
        interp_kind,
        smooth_window,
        wavenumber_mode,
        wavenumber_count,
        zonal_length,
        growth,
        ier,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_f_order(rows: &[Vec<f64>]) -> Vec<f64> {
        let nrows = rows.len();
        let ncols = rows[0].len();
        let mut out = vec![0.0; nrows * ncols];
        for r in 0..nrows {
            for c in 0..ncols {
                out[c * nrows + r] = rows[r][c];
            }
        }
        out
    }

    fn to_c_order(rows: &[Vec<f64>]) -> Vec<f64> {
        let nrows = rows.len();
        let ncols = rows[0].len();
        let mut out = vec![0.0; nrows * ncols];
        for r in 0..nrows {
            for c in 0..ncols {
                out[r * ncols + c] = rows[r][c];
            }
        }
        out
    }

    #[test]
    fn test_epslon_matches_ieee_f64_epsilon() {
        assert!((epslon(1.0) - f64::EPSILON).abs() == 0.0);
        assert!((epslon(-2.5) - 2.5 * f64::EPSILON).abs() == 0.0);
    }

    #[test]
    fn test_qz_real_and_complex_eigenvalues() {
        // 3x3 generalized eigenproblem with known eigenvalues:
        // lambda = 2 (real) and 1 +/- 3i (complex conjugate pair), B = diag(1, 2, 1)
        // A = [[2, 0, 0], [0, 2, 6], [0, -3, 1]] => B^-1 A = [[2, 0, 0], [0, 1, 3], [0, -3, 1]]
        let mut a = to_f_order(&[
            vec![2.0, 0.0, 0.0],
            vec![0.0, 2.0, 6.0],
            vec![0.0, -3.0, 1.0],
        ]);
        let mut b = to_f_order(&[
            vec![1.0, 0.0, 0.0],
            vec![0.0, 2.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ]);
        let mut alfr = [0.0; 3];
        let mut alfi = [0.0; 3];
        let mut beta = [0.0; 3];

        let (max_imag, info) =
            generalized_eig_max_imag(3, &mut a, &mut b, &mut alfr, &mut alfi, &mut beta).unwrap();
        assert_eq!(info, 0);
        assert!((max_imag - 3.0).abs() < 1e-13, "max_imag={max_imag}");

        let mut eigs: Vec<(f64, f64)> = (0..3)
            .map(|i| (alfr[i] / beta[i], alfi[i] / beta[i]))
            .collect();
        eigs.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap());
        assert!((eigs[0].0 - 1.0).abs() < 1e-13 && (eigs[0].1 + 3.0).abs() < 1e-13);
        assert!((eigs[1].0 - 2.0).abs() < 1e-13 && eigs[1].1.abs() < 1e-13);
        assert!((eigs[2].0 - 1.0).abs() < 1e-13 && (eigs[2].1 - 3.0).abs() < 1e-13);
    }

    #[test]
    fn test_qz_singular_b_block() {
        let mut a = to_f_order(&[vec![3.0, 1.0], vec![0.0, 2.0]]);
        let mut b = to_f_order(&[vec![0.0, 0.0], vec![0.0, 1.0]]);
        let mut alfr = [0.0; 2];
        let mut alfi = [0.0; 2];
        let mut beta = [0.0; 2];
        let (max_imag, info) =
            generalized_eig_max_imag(2, &mut a, &mut b, &mut alfr, &mut alfi, &mut beta).unwrap();
        assert_eq!(info, 0);
        assert!(max_imag.abs() < 1e-14);
    }

    #[test]
    fn test_interp_pressure_profile_ier_codes() {
        let mut out = vec![0.0; 2];
        // ier=1: fewer than 2 levels
        assert_eq!(
            interp_pressure_profile_no_extrap(&[1000.0], &[1.0], &[1000.0, 900.0], 1, &mut out)
                .unwrap(),
            1
        );
        // ier=1: non-monotonic source
        assert_eq!(
            interp_pressure_profile_no_extrap(
                &[1000.0, 800.0, 900.0],
                &[1.0, 2.0, 3.0],
                &[850.0, 950.0],
                1,
                &mut out
            )
            .unwrap(),
            1
        );
        // ier=2: target not strictly increasing
        assert_eq!(
            interp_pressure_profile_no_extrap(
                &[1000.0, 500.0],
                &[10.0, 20.0],
                &[800.0, 700.0],
                1,
                &mut out
            )
            .unwrap(),
            2
        );
        // ier=3: non-positive pressure for log interp
        assert_eq!(
            interp_pressure_profile_no_extrap(
                &[0.0, 500.0],
                &[10.0, 20.0],
                &[100.0, 400.0],
                2,
                &mut out
            )
            .unwrap(),
            3
        );
        // ier=4: out of range (extrapolation disallowed)
        assert_eq!(
            interp_pressure_profile_no_extrap(
                &[1000.0, 500.0],
                &[10.0, 20.0],
                &[400.0, 800.0],
                1,
                &mut out
            )
            .unwrap(),
            4
        );
        // ier=0: descending source reversed automatically
        assert_eq!(
            interp_pressure_profile_no_extrap(
                &[1000.0, 500.0],
                &[10.0, 20.0],
                &[500.0, 750.0],
                1,
                &mut out
            )
            .unwrap(),
            0
        );
        assert!((out[0] - 20.0).abs() < 1e-13);
        assert!((out[1] - 15.0).abs() < 1e-13);
    }

    #[test]
    fn test_dbarot_growth_rate_1d_and_errors() {
        let (g_short, ier_short) = dbarot_growth_rate_1d(&[30.0, 45.0], &[10.0, 15.0]).unwrap();
        assert_eq!(ier_short, 1);
        assert!(g_short.is_nan());

        // Constant flow -> nearly neutral (growth ~ 0)
        let lat: Vec<f64> = (-60..=60).step_by(5).map(|v| v as f64).collect();
        let u_const = vec![15.0; lat.len()];
        let (g_const, ier_const) = dbarot_growth_rate_1d(&lat, &u_const).unwrap();
        assert_eq!(ier_const, 0);
        assert!(g_const.abs() < 1e-12, "g_const={g_const}");

        // Sharp barotropic jet -> unstable positive growth rate
        let u_jet: Vec<f64> = lat
            .iter()
            .map(|&phi| 30.0 * (-((phi - 45.0) / 8.0).powi(2)).exp())
            .collect();
        let (g_jet, ier_jet) = dbarot_growth_rate_1d(&lat, &u_jet).unwrap();
        assert_eq!(ier_jet, 0);
        assert!(g_jet > 1e-7 && g_jet.is_finite(), "g_jet={g_jet}");
    }

    #[test]
    fn test_dbaroc_growth_rate_1d_ier_codes_and_modes() {
        let p = [20000.0, 40000.0, 60000.0, 80000.0, 100000.0];
        let t = [220.0, 235.0, 255.0, 272.0, 288.0];
        let u = [8.0, 14.0, 24.0, 32.0, 38.0];
        let theta: Vec<f64> = t
            .iter()
            .zip(p.iter())
            .map(|(&ti, &pi)| ti * (REFERENCE_PRESSURE_PA / pi).powf(KAPPA))
            .collect();
        let lat_rad = 45.0 * DEG_TO_RAD;
        let f_cor = 2.0 * OMEGA * lat_rad.sin();
        let beta = 2.0 * OMEGA * lat_rad.cos() / RADIUS;

        // Error codes 1..=5
        assert_eq!(
            dbaroc_growth_rate_1d(&u[..2], &theta[..2], &p[..2], &t[..2], f_cor, beta, 1, 1, 200, 1.0)
                .unwrap()
                .1,
            1
        );
        assert_eq!(
            dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 0, 1, 200, 1.0)
                .unwrap()
                .1,
            2
        );
        assert_eq!(
            dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 1, 1, 1, 1.0)
                .unwrap()
                .1,
            3
        );
        assert_eq!(
            dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 1, 3, 200, 1.0)
                .unwrap()
                .1,
            4
        );
        assert_eq!(
            dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 1, 2, 200, 0.0)
                .unwrap()
                .1,
            5
        );

        // High-res mode with and without smoothing
        let (g1, ier1) =
            dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 1, 1, 200, 1.0).unwrap();
        assert_eq!(ier1, 0);
        assert!(g1 > 0.0 && g1.is_finite());

        let (g_smooth, ier_smooth) =
            dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 5, 1, 200, 1.0).unwrap();
        assert_eq!(ier_smooth, 0);
        assert!(g_smooth > 0.0 && g_smooth <= g1 + 1e-15);

        // Low-res mode
        let zonal_len = 2.0 * PI * RADIUS * lat_rad.cos();
        let (g_low, ier_low) =
            dbaroc_growth_rate_1d(&u, &theta, &p, &t, f_cor, beta, 1, 2, 80, zonal_len).unwrap();
        assert_eq!(ier_low, 0);
        assert!(g_low > 0.0 && g_low.is_finite());

        // Equator with no turning point -> ier = 300
        let (_, ier_300) =
            dbaroc_growth_rate_1d(&u, &theta, &p, &t, 0.0, 2.0 * OMEGA / RADIUS, 1, 1, 200, 1.0)
                .unwrap();
        assert_eq!(ier_300, 300);
    }

    #[test]
    fn test_dbaroc_growth_rate_profiles_f_and_c_order_and_parallel() {
        let source_p = [20000.0, 40000.0, 60000.0, 80000.0, 100000.0];
        let nlev_in = source_p.len();
        let nlev_out = 5;
        let nprofile = 8; // >= 4 so parallel profile path runs when work >= threshold

        let mut u_rows = vec![vec![0.0; nprofile]; nlev_in];
        let mut t_rows = vec![vec![0.0; nprofile]; nlev_in];
        let mut p_tgt_rows = vec![vec![0.0; nprofile]; nlev_out];
        let mut f_cor = vec![0.0; nprofile];
        let mut beta = vec![0.0; nprofile];
        let mut zonal_len = vec![1.0; nprofile];

        for col in 0..nprofile {
            let lat = 35.0 + 3.0 * (col as f64);
            let rad = lat * DEG_TO_RAD;
            f_cor[col] = 2.0 * OMEGA * rad.sin();
            beta[col] = 2.0 * OMEGA * rad.cos() / RADIUS;
            zonal_len[col] = 2.0 * PI * RADIUS * rad.cos();

            let p_top = if col == 3 { 10000.0 } else { 20000.0 + 1000.0 * (col as f64) };
            for k in 0..nlev_in {
                u_rows[k][col] = 8.0 + 7.5 * (k as f64) + 0.5 * (col as f64);
                t_rows[k][col] = 220.0 + 17.0 * (k as f64);
            }
            for k in 0..nlev_out {
                p_tgt_rows[k][col] =
                    p_top + (100000.0 - p_top) * (k as f64) / ((nlev_out - 1) as f64);
            }
        }

        let u_f = to_f_order(&u_rows);
        let t_f = to_f_order(&t_rows);
        let p_f = to_f_order(&p_tgt_rows);

        let mut growth_f = vec![0.0; nprofile];
        let mut ier_f = vec![0; nprofile];
        dbaroc_growth_rate_profiles(
            &u_f,
            &t_f,
            &source_p,
            &p_f,
            &f_cor,
            &beta,
            2,
            1,
            1,
            200,
            &zonal_len,
            &mut growth_f,
            &mut ier_f,
            nlev_in,
            nprofile,
            nlev_out,
        )
        .unwrap();

        // Profile 3 has p_top=10000 < 20000 => ier = 100 (interpolation out of range)
        assert_eq!(ier_f[3], 100);
        assert!(growth_f[3].is_nan());
        for col in 0..nprofile {
            if col != 3 {
                assert_eq!(ier_f[col], 0, "col={col}");
                assert!(growth_f[col] > 0.0 && growth_f[col].is_finite());
            }
        }

        // Verify C-order zero-copy layout produces identical results
        let u_c = to_c_order(&u_rows);
        let t_c = to_c_order(&t_rows);
        let p_c = to_c_order(&p_tgt_rows);
        let mut growth_c: Vec<MaybeUninit<f64>> = vec![MaybeUninit::uninit(); nprofile];
        let mut ier_c: Vec<MaybeUninit<i32>> = vec![MaybeUninit::uninit(); nprofile];

        dbaroc_growth_rate_profiles_layout_uninit(
            ProfileMatrixView {
                data: &u_c,
                nlev: nlev_in,
                nprofile,
                is_f_order: false,
            },
            ProfileMatrixView {
                data: &t_c,
                nlev: nlev_in,
                nprofile,
                is_f_order: false,
            },
            &source_p,
            ProfileMatrixView {
                data: &p_c,
                nlev: nlev_out,
                nprofile,
                is_f_order: false,
            },
            &f_cor,
            &beta,
            2,
            1,
            1,
            200,
            &zonal_len,
            &mut growth_c,
            &mut ier_c,
        )
        .unwrap();

        for col in 0..nprofile {
            let gc = unsafe { growth_c[col].assume_init() };
            let ic = unsafe { ier_c[col].assume_init() };
            assert_eq!(ic, ier_f[col]);
            if ic == 0 {
                assert!((gc - growth_f[col]).abs() <= 1e-15);
            } else {
                assert!(gc.is_nan());
            }
        }
    }

    #[test]
    fn test_finalize_helpers_edge_cases() {
        let (g, ier) = finalize_barot_growth(&[f64::NAN, f64::NAN]);
        assert_eq!(ier, 200);
        assert!(g.is_nan());

        // Monotonic increasing => no turning point => ier = 300
        let (g, ier) = finalize_baroc_growth(&[1.0, 2.0, 3.0], 1);
        assert_eq!(ier, 300);
        assert!(g.is_nan());

        let mut smoothed = [0.0; 3];
        apply_centered_running_mean(&[1.0, f64::NAN, 3.0], 3, &mut smoothed).unwrap();
        assert!((smoothed[0] - 1.0).abs() < 1e-14);
        assert!((smoothed[1] - 2.0).abs() < 1e-14);
        assert!((smoothed[2] - 3.0).abs() < 1e-14);
    }
}
