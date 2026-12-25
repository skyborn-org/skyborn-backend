//! Pure-Rust EISPACK QZ generalized-eigenvalue routines (`epslon`, `qzhes`, `qzit`, `qzval`).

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
unsafe fn apply_row_2_ptr(
    mp: *mut f64,
    nm: usize,
    r1: usize,
    r2: usize,
    col_start: usize,
    col_end: usize,
    v1: f64,
    v2: f64,
    u2: f64,
) {
    let o1 = r1 - 1;
    let o2 = r2 - 1;
    // SAFETY: Caller guarantees `r1, r2` and `col_start..=col_end` are 1-based in-bounds for `mp` with stride `nm`.
    unsafe {
        for j in col_start..=col_end {
            let base = (j - 1) * nm;
            let p1 = mp.add(base + o1);
            let p2 = mp.add(base + o2);
            let x1 = *p1;
            let x2 = *p2;
            let t = x1 + u2 * x2;
            *p1 = x1 + t * v1;
            *p2 = x2 + t * v2;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_row_2_pair(
    ap: *mut f64,
    bp: *mut f64,
    nm: usize,
    r1: usize,
    r2: usize,
    col_start: usize,
    col_end: usize,
    v1: f64,
    v2: f64,
    u2: f64,
) {
    let o1 = r1 - 1;
    let o2 = r2 - 1;
    // SAFETY: Caller guarantees `r1, r2` and `col_start..=col_end` are 1-based in-bounds for `ap, bp` with stride `nm`.
    unsafe {
        for j in col_start..=col_end {
            let base = (j - 1) * nm;
            let a1 = ap.add(base + o1);
            let a2 = ap.add(base + o2);
            let ta = *a1 + u2 * *a2;
            *a1 += ta * v1;
            *a2 += ta * v2;

            let b1 = bp.add(base + o1);
            let b2 = bp.add(base + o2);
            let tb = *b1 + u2 * *b2;
            *b1 += tb * v1;
            *b2 += tb * v2;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_col_2_ptr(
    mp: *mut f64,
    nm: usize,
    c1: usize,
    c2: usize,
    row_start: usize,
    row_end: usize,
    v1: f64,
    v2: f64,
    u2: f64,
) {
    let off1 = (c1 - 1) * nm;
    let off2 = (c2 - 1) * nm;
    // SAFETY: Caller guarantees `c1, c2` and `row_start..=row_end` are 1-based in-bounds for `mp` with stride `nm`.
    unsafe {
        for i in (row_start - 1)..row_end {
            let p1 = mp.add(off1 + i);
            let p2 = mp.add(off2 + i);
            let x1 = *p1;
            let x2 = *p2;
            let t = x1 + u2 * x2;
            *p1 = x1 + t * v1;
            *p2 = x2 + t * v2;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_col_2_pair(
    ap: *mut f64,
    bp: *mut f64,
    nm: usize,
    c1: usize,
    c2: usize,
    row_start: usize,
    row_end: usize,
    v1: f64,
    v2: f64,
    u2: f64,
) {
    let off1 = (c1 - 1) * nm;
    let off2 = (c2 - 1) * nm;
    // SAFETY: Caller guarantees `c1, c2` and `row_start..=row_end` are 1-based in-bounds for `ap, bp` with stride `nm`.
    unsafe {
        for i in (row_start - 1)..row_end {
            let a1 = ap.add(off1 + i);
            let a2 = ap.add(off2 + i);
            let ta = *a1 + u2 * *a2;
            *a1 += ta * v1;
            *a2 += ta * v2;

            let b1 = bp.add(off1 + i);
            let b2 = bp.add(off2 + i);
            let tb = *b1 + u2 * *b2;
            *b1 += tb * v1;
            *b2 += tb * v2;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_row_3_pair(
    ap: *mut f64,
    bp: *mut f64,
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
    let o1 = r1 - 1;
    let o2 = r2 - 1;
    let o3 = r3 - 1;
    // SAFETY: Caller guarantees `r1, r2, r3` and `col_start..=col_end` are 1-based in-bounds for `ap, bp` with stride `nm`.
    unsafe {
        for j in col_start..=col_end {
            let base = (j - 1) * nm;
            let a1 = ap.add(base + o1);
            let a2 = ap.add(base + o2);
            let a3 = ap.add(base + o3);
            let ta = *a1 + u2 * *a2 + u3 * *a3;
            *a1 += ta * v1;
            *a2 += ta * v2;
            *a3 += ta * v3;

            let b1 = bp.add(base + o1);
            let b2 = bp.add(base + o2);
            let b3 = bp.add(base + o3);
            let tb = *b1 + u2 * *b2 + u3 * *b3;
            *b1 += tb * v1;
            *b2 += tb * v2;
            *b3 += tb * v3;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_col_3_pair(
    ap: *mut f64,
    bp: *mut f64,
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
    let off1 = (c1 - 1) * nm;
    let off2 = (c2 - 1) * nm;
    let off3 = (c3 - 1) * nm;
    // SAFETY: Caller guarantees `c1, c2, c3` and `row_start..=row_end` are 1-based in-bounds for `ap, bp` with stride `nm`.
    unsafe {
        for i in (row_start - 1)..row_end {
            let a1 = ap.add(off1 + i);
            let a2 = ap.add(off2 + i);
            let a3 = ap.add(off3 + i);
            let ta = *a1 + u2 * *a2 + u3 * *a3;
            *a1 += ta * v1;
            *a2 += ta * v2;
            *a3 += ta * v3;

            let b1 = bp.add(off1 + i);
            let b2 = bp.add(off2 + i);
            let b3 = bp.add(off3 + i);
            let tb = *b1 + u2 * *b2 + u3 * *b3;
            *b1 += tb * v1;
            *b2 += tb * v2;
            *b3 += tb * v3;
        }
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
    let ap = a.as_mut_ptr();
    let bp = b.as_mut_ptr();
    // SAFETY: `nm >= n` and `a.len(), b.len() >= nm * n`; all 1-based indices lie in `1..=n`.
    unsafe {
        for k in 1..=nm2 {
            let nk1 = nm1 - k;
            for lb in 1..=nk1 {
                let l = n - lb;
                let l1 = l + 1;

                let Some((v1, v2, u2)) =
                    householder2(*ap.add(col_idx(nm, l, k)), *ap.add(col_idx(nm, l1, k)))
                else {
                    continue;
                };
                apply_row_2_ptr(ap, nm, l, l1, k, n, v1, v2, u2);
                *ap.add(col_idx(nm, l1, k)) = 0.0;
                apply_row_2_ptr(bp, nm, l, l1, l, n, v1, v2, u2);

                let Some((v1, v2, u2)) =
                    householder2(*bp.add(col_idx(nm, l1, l1)), *bp.add(col_idx(nm, l1, l)))
                else {
                    continue;
                };
                apply_col_2_ptr(bp, nm, l1, l, 1, l1, v1, v2, u2);
                *bp.add(col_idx(nm, l1, l)) = 0.0;
                apply_col_2_ptr(ap, nm, l1, l, 1, n, v1, v2, u2);
            }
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
    let ep = if eps1 > 0.0 { eps1 } else { f64::EPSILON };
    let epsa = ep * anorm;
    let epsb = ep * bnorm;
    let ap = a.as_mut_ptr();
    let bp = b.as_mut_ptr();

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
                        // SAFETY: `nm >= n`, `a.len(), b.len() >= nm * n`, `1 <= l, l1, enorn <= n`.
                        unsafe {
                            apply_row_2_pair(ap, bp, nm, l, l1, l, enorn, v1, v2, u2);
                        }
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
                        a1 = ((a33 - a11) * (a44 - a11) - a34 * a43 + a43 * b34 * a11) / a21 + a12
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
                    // SAFETY: `nm >= n`, `a.len(), b.len() >= nm * n`, all indices in `1..=n`.
                    unsafe {
                        apply_row_2_pair(ap, bp, nm, k, k1, km1, enorn, v1, v2, u2);
                    }
                    if k != l {
                        a[col_idx(nm, k1, km1)] = 0.0;
                    }

                    // Label 240
                    if let Some((v1, v2, u2)) =
                        householder2(b[col_idx(nm, k1, k1)], b[col_idx(nm, k1, k)])
                    {
                        // SAFETY: `nm >= n`, `a.len(), b.len() >= nm * n`, all indices in `1..=n`.
                        unsafe {
                            apply_col_2_pair(ap, bp, nm, k1, k, lor1, ll, v1, v2, u2);
                        }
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
                    // SAFETY: `nm >= n`, `a.len(), b.len() >= nm * n`, all indices in `1..=n`.
                    unsafe {
                        apply_row_3_pair(ap, bp, nm, k, k1, k2, km1, enorn, v1, v2, v3, u2, u3);
                    }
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
                        // SAFETY: `nm >= n`, `a.len(), b.len() >= nm * n`, all indices in `1..=n`.
                        unsafe {
                            apply_col_3_pair(ap, bp, nm, k2, k1, k, lor1, ll, v1, v2, v3, u2, u3);
                        }
                        b[col_idx(nm, k2, k)] = 0.0;
                        b[col_idx(nm, k2, k1)] = 0.0;
                    }

                    // Label 240
                    if let Some((v1, v2, u2)) =
                        householder2(b[col_idx(nm, k1, k1)], b[col_idx(nm, k1, k)])
                    {
                        // SAFETY: `nm >= n`, `a.len(), b.len() >= nm * n`, all indices in `1..=n`.
                        unsafe {
                            apply_col_2_pair(ap, bp, nm, k1, k, lor1, ll, v1, v2, u2);
                        }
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
                // SAFETY: `nm >= n`, `a.len(), b.len() >= nm * n`, `1 <= na, en <= n`.
                unsafe {
                    apply_col_2_pair(
                        a.as_mut_ptr(),
                        b.as_mut_ptr(),
                        nm,
                        en,
                        na,
                        1,
                        en,
                        v1,
                        v2,
                        u2,
                    );
                }
            }

            let q_pair = match real_q {
                RealQ::Skip => None,
                RealQ::FromA => Some((a[col_idx(nm, na, na)], a[col_idx(nm, en, na)])),
                RealQ::FromB => Some((b[col_idx(nm, na, na)], b[col_idx(nm, en, na)])),
            };
            if let Some((q1, q2)) = q_pair {
                if let Some((v1, v2, u2)) = householder2(q1, q2) {
                    // SAFETY: `nm >= n`, `a.len(), b.len() >= nm * n`, `1 <= na, en <= n`.
                    unsafe {
                        apply_row_2_pair(
                            a.as_mut_ptr(),
                            b.as_mut_ptr(),
                            nm,
                            na,
                            en,
                            na,
                            n,
                            v1,
                            v2,
                            u2,
                        );
                    }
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
                (cz * b11 + szr * b12, szi * b12, szr * b22, szi * b22)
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
