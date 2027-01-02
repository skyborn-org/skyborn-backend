//! Fast standard-eigenvalue solver (`B(k)^-1 A(k)` -> balance -> Hessenberg -> Francis QR)
//! for well-conditioned tridiagonal generalized eigenproblems, with automatic QZ fallback.

use skyborn_core::alloc::try_vec_filled;

use super::alloc_error_msg;
use super::qz::generalized_eig_max_imag;

#[inline(always)]
fn fortran_sign(a: f64, b: f64) -> f64 {
    if b < 0.0 {
        -a.abs()
    } else {
        a.abs()
    }
}

/// Reusable workspace for the fast tridiagonal-to-Hessenberg-QR path + QZ fallback.
///
/// Packs all `f64` arrays into a single contiguous allocation (`work`) to avoid
/// multi-`Vec` allocation overhead per worker thread.
#[derive(Clone, Debug, Default)]
pub(crate) struct FastEigScratch {
    pub(super) n: usize,
    // Layout in `work`:
    //   [0 .. nn)           : c (n x n col-major)
    //   [nn .. nn + 9*n)    : dl, d, du, du2, inv_d, col_work, ort, vec_work, wi (each len n)
    work: Vec<f64>,
    ipiv: Vec<u8>,
    // QZ fallback buffers (lazily allocated only when B(k) is ill-conditioned/singular)
    qz_work: Vec<f64>,
}

impl FastEigScratch {
    pub(super) fn with_order(n: usize) -> Self {
        let len = n * n + 9 * n;
        Self {
            n,
            work: vec![0.0; len],
            ipiv: vec![0; n],
            qz_work: Vec::new(),
        }
    }

    pub(super) fn try_with_order(n: usize) -> Result<Self, String> {
        let nn = n
            .checked_mul(n)
            .ok_or_else(|| alloc_error_msg("FastEigScratch::work", usize::MAX))?;
        let nine_n = n
            .checked_mul(9)
            .ok_or_else(|| alloc_error_msg("FastEigScratch::work", usize::MAX))?;
        let len = nn
            .checked_add(nine_n)
            .ok_or_else(|| alloc_error_msg("FastEigScratch::work", usize::MAX))?;
        Ok(Self {
            n,
            work: try_vec_filled(0.0, len)
                .map_err(|_| alloc_error_msg("FastEigScratch::work", len))?,
            ipiv: try_vec_filled(0, n).map_err(|_| alloc_error_msg("FastEigScratch::ipiv", n))?,
            qz_work: Vec::new(),
        })
    }

    #[inline]
    pub(super) fn ensure_order(&mut self, n: usize) {
        self.n = n;
        let len = n * n + 9 * n;
        if self.work.len() < len {
            self.work.resize(len, 0.0);
        }
        if self.ipiv.len() < n {
            self.ipiv.resize(n, 0);
        }
    }

    #[inline]
    fn ensure_qz(&mut self, n: usize) {
        let len = 2 * n * n + 3 * n;
        if self.qz_work.len() < len {
            self.qz_work.resize(len, 0.0);
        }
    }
}

/// Factor tridiagonal matrix `B(k)` via LU with partial pivoting and solve `B(k) C = A_tilde(k)`.
///
/// Returns `true` if `B(k)` is well-conditioned (`min_pivot >= 1e-4 * b_norm`),
/// leaving `C` in `work[0..n*n]` (column-major, leading dimension `n`).
/// Returns `false` if `B(k)` is singular or too ill-conditioned, signalling QZ fallback.
#[allow(clippy::too_many_arguments)]
#[inline]
fn assemble_b_inv_a(
    n: usize,
    u: &[f64],
    a_diag_linear: &[f64],
    a_lower_coeff: &[f64],
    a_upper_coeff: &[f64],
    b_diag_base: &[f64],
    b_lower_coeff: &[f64],
    b_upper_coeff: &[f64],
    kval2: f64,
    work: &mut [f64],
    ipiv: &mut [u8],
) -> bool {
    let nn = n * n;
    debug_assert!(work.len() >= nn + 9 * n);
    debug_assert!(ipiv.len() >= n);

    let (c, rest) = work.split_at_mut(nn);
    let (dl, rest) = rest.split_at_mut(n);
    let (d, rest) = rest.split_at_mut(n);
    let (du, rest) = rest.split_at_mut(n);
    let (du2, rest) = rest.split_at_mut(n);
    let (inv_d, rest) = rest.split_at_mut(n);
    let (y, _) = rest.split_at_mut(n);

    let mut b_norm = 0.0_f64;
    for i in 0..n {
        let di = b_diag_base[i] - kval2;
        if !di.is_finite() {
            return false;
        }
        d[i] = di;
        b_norm = b_norm.max(di.abs());
        du2[i] = 0.0;
    }
    for i in 0..n - 1 {
        let l = b_lower_coeff[i];
        let r = b_upper_coeff[i];
        if !l.is_finite() || !r.is_finite() {
            return false;
        }
        dl[i] = l;
        du[i] = r;
        b_norm = b_norm.max(l.abs()).max(r.abs());
    }
    du[n - 1] = 0.0;
    dl[n - 1] = 0.0;

    if b_norm == 0.0 {
        return false;
    }

    let min_allowed_pivot = 1.0e-4 * b_norm;
    let mut min_pivot = f64::INFINITY;

    for i in 0..n - 1 {
        if d[i].abs() >= dl[i].abs() {
            let piv = d[i];
            min_pivot = min_pivot.min(piv.abs());
            if piv.abs() < min_allowed_pivot {
                return false;
            }
            let inv_piv = 1.0 / piv;
            inv_d[i] = inv_piv;
            let mult = dl[i] * inv_piv;
            dl[i] = mult;
            d[i + 1] -= mult * du[i];
            if i + 2 < n {
                du[i + 1] -= mult * du2[i];
            }
            ipiv[i] = 0;
        } else {
            let piv = dl[i];
            min_pivot = min_pivot.min(piv.abs());
            if piv.abs() < min_allowed_pivot {
                return false;
            }
            let inv_piv = 1.0 / piv;
            inv_d[i] = inv_piv;
            let mult = d[i] * inv_piv;
            let du_old = du[i];
            let du2_old = du2[i];
            let d1_old = d[i + 1];
            let du1_old = if i + 2 < n { du[i + 1] } else { 0.0 };

            d[i] = piv;
            dl[i] = mult;
            du[i] = d1_old;
            du2[i] = du1_old;
            d[i + 1] = du_old - mult * d1_old;
            if i + 2 < n {
                du[i + 1] = du2_old - mult * du1_old;
            }
            ipiv[i] = 1;
        }
    }
    let last_piv = d[n - 1];
    min_pivot = min_pivot.min(last_piv.abs());
    if min_pivot < min_allowed_pivot {
        return false;
    }
    inv_d[n - 1] = 1.0 / last_piv;

    // Solve B(k) C[:, j] = A_tilde[:, j] for each column j = 0..n
    for j in 0..n {
        let start = j.saturating_sub(2);
        for slot in &mut y[start..n] {
            *slot = 0.0;
        }
        if j > 0 {
            y[j - 1] = a_upper_coeff[j - 1];
        }
        y[j] = a_diag_linear[j] - kval2 * u[j];
        if j + 1 < n {
            y[j + 1] = a_lower_coeff[j];
        }

        // Forward substitution L y = P rhs
        for i in start..n - 1 {
            if ipiv[i] != 0 {
                y.swap(i, i + 1);
            }
            y[i + 1] -= dl[i] * y[i];
        }

        // Backward substitution U x = y directly into column j of C using precomputed inv_d
        let col = &mut c[j * n..(j + 1) * n];
        let mut x_next = y[n - 1] * inv_d[n - 1];
        col[n - 1] = x_next;
        if n >= 2 {
            let mut x_next2 = x_next;
            x_next = (y[n - 2] - du[n - 2] * x_next2) * inv_d[n - 2];
            col[n - 2] = x_next;
            for i in (0..n - 2).rev() {
                let xi = (y[i] - du[i] * x_next - du2[i] * x_next2) * inv_d[i];
                col[i] = xi;
                x_next2 = x_next;
                x_next = xi;
            }
        }
    }

    true
}

/// EISPACK `balanc` (diagonal similarity scaling with radix 2) on `0..n` in-place.
#[inline]
fn balance_matrix(n: usize, a: &mut [f64]) {
    const RADIX: f64 = 2.0;
    const B2: f64 = RADIX * RADIX;
    assert!(a.len() >= n * n);

    let ap = a.as_mut_ptr();
    let mut converged = false;
    while !converged {
        converged = true;
        for i in 0..n {
            let mut c_norm = 0.0_f64;
            let mut r_norm = 0.0_f64;
            let col_off = i * n;
            // SAFETY: `a.len() >= n * n` and `i, j < n`.
            unsafe {
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    c_norm += (*ap.add(col_off + j)).abs();
                    r_norm += (*ap.add(j * n + i)).abs();
                }
            }
            if c_norm == 0.0 || r_norm == 0.0 {
                continue;
            }
            let mut g = r_norm / RADIX;
            let mut f = 1.0_f64;
            let s = c_norm + r_norm;
            while c_norm < g {
                f *= RADIX;
                c_norm *= B2;
            }
            g = r_norm * RADIX;
            while c_norm >= g {
                f /= RADIX;
                c_norm /= B2;
            }
            if (c_norm + r_norm) / f < 0.95 * s {
                converged = false;
                let g_inv = 1.0 / f;
                // SAFETY: `a.len() >= n * n` and `i, j < n`.
                unsafe {
                    for j in 0..n {
                        *ap.add(j * n + i) *= g_inv;
                    }
                    for j in 0..n {
                        *ap.add(col_off + j) *= f;
                    }
                }
            }
        }
    }
}

/// Orthogonal Householder reduction to upper Hessenberg form (EISPACK `orthes`, 0-based `0..n`).
#[inline]
fn orthes(n: usize, a: &mut [f64], ort: &mut [f64], vec_work: &mut [f64]) {
    if n <= 2 {
        return;
    }
    assert!(a.len() >= n * n && ort.len() >= n && vec_work.len() >= n);

    for m in 1..n - 1 {
        let col_prev = &a[(m - 1) * n..m * n];
        let mut scale = 0.0_f64;
        for &v in &col_prev[m..n] {
            scale += v.abs();
        }
        if scale == 0.0 {
            continue;
        }

        let inv_scale = 1.0 / scale;
        let mut h_norm = 0.0_f64;
        for i in m..n {
            let u = col_prev[i] * inv_scale;
            ort[i] = u;
            h_norm += u * u;
        }

        let g = -fortran_sign(h_norm.sqrt(), ort[m]);
        let h_hh = h_norm - ort[m] * g;
        ort[m] -= g;
        let inv_hh = 1.0 / h_hh;

        // Left update: A[m..n, j] -= (ort[m..n]^T * A[m..n, j] / h_hh) * ort[m..n]
        for j in m..n {
            let col_j = &mut a[j * n..(j + 1) * n];
            let mut dot = 0.0_f64;
            for i in m..n {
                dot += ort[i] * col_j[i];
            }
            let f = dot * inv_hh;
            for i in m..n {
                col_j[i] -= f * ort[i];
            }
        }

        // Right update: A[0..n, m..n] -= (A[0..n, m..n] * ort[m..n] / h_hh) * ort[m..n]^T
        vec_work[..n].fill(0.0);
        for j in m..n {
            let oj = ort[j];
            let col_j = &a[j * n..(j + 1) * n];
            for (vw, &v) in vec_work[..n].iter_mut().zip(col_j[..n].iter()) {
                *vw += oj * v;
            }
        }
        for vw in &mut vec_work[..n] {
            *vw *= inv_hh;
        }
        for j in m..n {
            let oj = ort[j];
            let col_j = &mut a[j * n..(j + 1) * n];
            for (v, &vw) in col_j[..n].iter_mut().zip(vec_work[..n].iter()) {
                *v -= oj * vw;
            }
        }

        let col_prev_mut = &mut a[(m - 1) * n..m * n];
        col_prev_mut[m] = scale * g;
        col_prev_mut[m + 1..n].fill(0.0);
    }
}

/// Francis double-shift QR algorithm for eigenvalues of a real upper Hessenberg matrix
/// (EISPACK `hqr`, eigenvalues only). Returns `Some(max_imag)` on convergence, `None` on failure.
fn hqr_max_imag(n: usize, h: &mut [f64], wi: &mut [f64]) -> Option<f64> {
    if n == 0 {
        return None;
    }
    assert!(h.len() >= n * n && wi.len() >= n);

    let mut norm = 0.0_f64;
    for j in 0..n {
        let col_j = &h[j * n..(j + 1) * n];
        let row_lim = (j + 2).min(n);
        for &v in &col_j[..row_lim] {
            norm += v.abs();
        }
    }
    if norm == 0.0 {
        return Some(0.0);
    }

    let hp = h.as_mut_ptr();
    let mut en = n - 1;
    let mut total_its = 0usize;
    let max_total_its = 30 * n;

    // SAFETY: `h.len() >= n * n`; all indices below satisfy `0 <= row, col <= en < n`.
    unsafe {
        'outer: loop {
            let mut its = 0usize;
            loop {
                let mut l = en;
                while l > 0 {
                    let mut s = (*hp.add((l - 1) * n + (l - 1))).abs() + (*hp.add(l * n + l)).abs();
                    if s == 0.0 {
                        s = norm;
                    }
                    if (*hp.add((l - 1) * n + l)).abs() <= f64::EPSILON * s {
                        break;
                    }
                    l -= 1;
                }

                let mut x = *hp.add(en * n + en);
                if l == en {
                    wi[en] = 0.0;
                    if en == 0 {
                        break 'outer;
                    }
                    en -= 1;
                    continue 'outer;
                }

                let mut y = *hp.add((en - 1) * n + (en - 1));
                let mut w = *hp.add((en - 1) * n + en) * *hp.add(en * n + (en - 1));
                if l == en - 1 {
                    let p = 0.5 * (y - x);
                    let q = p * p + w;
                    if q >= 0.0 {
                        wi[en - 1] = 0.0;
                        wi[en] = 0.0;
                    } else {
                        let z = (-q).sqrt();
                        wi[en - 1] = z;
                        wi[en] = -z;
                    }
                    if en < 2 {
                        break 'outer;
                    }
                    en -= 2;
                    continue 'outer;
                }

                if total_its >= max_total_its || its >= 30 {
                    return None;
                }

                if its == 10 || its == 20 {
                    for i in 0..=en {
                        *hp.add(i * n + i) -= x;
                    }
                    let s = (*hp.add((en - 1) * n + en)).abs()
                        + (*hp.add((en - 2) * n + (en - 1))).abs();
                    x = 0.75 * s;
                    y = x;
                    w = -0.4375 * s * s;
                }
                its += 1;
                total_its += 1;

                let mut m = en - 2;
                let mut p;
                let mut q;
                let mut r;
                loop {
                    let z = *hp.add(m * n + m);
                    let rx = x - z;
                    let sy = y - z;
                    let sub = *hp.add(m * n + (m + 1));
                    if sub == 0.0 {
                        return None;
                    }
                    p = (rx * sy - w) / sub + *hp.add((m + 1) * n + m);
                    q = *hp.add((m + 1) * n + (m + 1)) - z - rx - sy;
                    r = *hp.add((m + 1) * n + (m + 2));
                    let s = p.abs() + q.abs() + r.abs();
                    if s == 0.0 {
                        return None;
                    }
                    let inv_s = 1.0 / s;
                    p *= inv_s;
                    q *= inv_s;
                    r *= inv_s;
                    if m == l {
                        break;
                    }
                    let tst1 = p.abs()
                        * ((*hp.add((m - 1) * n + (m - 1))).abs()
                            + z.abs()
                            + (*hp.add((m + 1) * n + (m + 1))).abs());
                    if (*hp.add((m - 1) * n + m)).abs() * (q.abs() + r.abs()) <= f64::EPSILON * tst1
                    {
                        break;
                    }
                    m -= 1;
                }

                for i in m + 2..=en {
                    *hp.add((i - 2) * n + i) = 0.0;
                    if i != m + 2 {
                        *hp.add((i - 3) * n + i) = 0.0;
                    }
                }

                for k in m..en {
                    let notlas = k != en - 1;
                    if k != m {
                        let km1_off = (k - 1) * n;
                        p = *hp.add(km1_off + k);
                        q = *hp.add(km1_off + k + 1);
                        r = if notlas {
                            *hp.add(km1_off + k + 2)
                        } else {
                            0.0
                        };
                        x = p.abs() + q.abs() + r.abs();
                        if x == 0.0 {
                            continue;
                        }
                        let inv_x = 1.0 / x;
                        p *= inv_x;
                        q *= inv_x;
                        r *= inv_x;
                    }

                    let s = fortran_sign((p * p + q * q + r * r).sqrt(), p);
                    if s != 0.0 {
                        if k != m {
                            *hp.add((k - 1) * n + k) = -s * x;
                        } else if l != m {
                            *hp.add((k - 1) * n + k) = -*hp.add((k - 1) * n + k);
                        }
                        p += s;
                        let inv_s = 1.0 / s;
                        let inv_p = 1.0 / p;
                        x = p * inv_s;
                        y = q * inv_s;
                        let z = r * inv_s;
                        let q_s = q * inv_p;
                        let r_s = r * inv_p;

                        if notlas {
                            for j in k..=en {
                                let col_off = j * n;
                                let hk = *hp.add(col_off + k);
                                let hk1 = *hp.add(col_off + k + 1);
                                let hk2 = *hp.add(col_off + k + 2);
                                let p_row = hk + q_s * hk1 + r_s * hk2;
                                *hp.add(col_off + k) = hk - p_row * x;
                                *hp.add(col_off + k + 1) = hk1 - p_row * y;
                                *hp.add(col_off + k + 2) = hk2 - p_row * z;
                            }
                            let row_end = en.min(k + 3);
                            let c0 = k * n;
                            let c1 = (k + 1) * n;
                            let c2 = (k + 2) * n;
                            for i in l..=row_end {
                                let v0 = *hp.add(c0 + i);
                                let v1 = *hp.add(c1 + i);
                                let v2 = *hp.add(c2 + i);
                                let p_col = x * v0 + y * v1 + z * v2;
                                *hp.add(c0 + i) = v0 - p_col;
                                *hp.add(c1 + i) = v1 - p_col * q_s;
                                *hp.add(c2 + i) = v2 - p_col * r_s;
                            }
                        } else {
                            for j in k..=en {
                                let col_off = j * n;
                                let hk = *hp.add(col_off + k);
                                let hk1 = *hp.add(col_off + k + 1);
                                let p_row = hk + q_s * hk1;
                                *hp.add(col_off + k) = hk - p_row * x;
                                *hp.add(col_off + k + 1) = hk1 - p_row * y;
                            }
                            let c0 = k * n;
                            let c1 = (k + 1) * n;
                            for i in l..=en {
                                let v0 = *hp.add(c0 + i);
                                let v1 = *hp.add(c1 + i);
                                let p_col = x * v0 + y * v1;
                                *hp.add(c0 + i) = v0 - p_col;
                                *hp.add(c1 + i) = v1 - p_col * q_s;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut max_imag = wi[0];
    for &v in &wi[1..n] {
        max_imag = max_imag.max(v);
    }
    if max_imag.is_finite() {
        Some(max_imag)
    } else {
        None
    }
}

/// Fast solver for tridiagonal generalized eigenproblem `A(k) psi = lambda B(k) psi`.
///
/// Uses `B(k)^-1 A(k)` + `balanc` + `orthes` + `hqr` whenever `B(k)` is well-conditioned
/// and `kval > 0`, falling back seamlessly to EISPACK QZ when `B(k)` is singular or
/// ill-conditioned or if `hqr` fails to converge.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn solve_tridiag_mode_fast(
    n_order: usize,
    u: &[f64],
    a_diag_linear: &[f64],
    a_lower_coeff: &[f64],
    a_upper_coeff: &[f64],
    b_diag_base: &[f64],
    b_lower_coeff: &[f64],
    b_upper_coeff: &[f64],
    kval: f64,
    scratch: &mut FastEigScratch,
) -> Option<f64> {
    scratch.ensure_order(n_order);

    if kval != 0.0 {
        let kval2 = kval * kval;
        if assemble_b_inv_a(
            n_order,
            u,
            a_diag_linear,
            a_lower_coeff,
            a_upper_coeff,
            b_diag_base,
            b_lower_coeff,
            b_upper_coeff,
            kval2,
            &mut scratch.work,
            &mut scratch.ipiv,
        ) {
            let nn = n_order * n_order;
            let (c, rest) = scratch.work.split_at_mut(nn);
            let (_, rest) = rest.split_at_mut(6 * n_order);
            let (ort, rest) = rest.split_at_mut(n_order);
            let (vec_work, rest) = rest.split_at_mut(n_order);
            let wi = &mut rest[..n_order];

            balance_matrix(n_order, c);
            orthes(n_order, c, ort, vec_work);
            if let Some(max_imag_over_k) = hqr_max_imag(n_order, c, wi) {
                return Some(kval.abs() * max_imag_over_k);
            }
        }
    }

    // QZ fallback (used at k == 0 or when B(k) is singular/ill-conditioned)
    scratch.ensure_qz(n_order);
    let nn = n_order * n_order;
    let (a, rest) = scratch.qz_work.split_at_mut(nn);
    let (b, rest) = rest.split_at_mut(nn);
    let (alfr, rest) = rest.split_at_mut(n_order);
    let (alfi, rest) = rest.split_at_mut(n_order);
    let beta = &mut rest[..n_order];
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

    let (max_imag, info) = generalized_eig_max_imag(n_order, a, b, alfr, alfi, beta).ok()?;
    if info == 0 {
        Some(max_imag)
    } else {
        None
    }
}
