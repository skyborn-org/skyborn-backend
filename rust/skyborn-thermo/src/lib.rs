//! Pure-Rust thermodynamic and convective atmospheric kernels.

pub mod cape;
pub mod dcape;
pub mod gpi;
pub mod srh;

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
    pub(crate) fn slice_len(self) -> usize {
        match self {
            Self::Fortran(s) | Self::COrder(s) => s.len(),
        }
    }
}

pub(crate) mod common {
    use crate::GridInput3D;
    use skyborn_core::fast_math::{
        fast_exp_f64_hp, fast_exp_f64_hp_x8, fast_ln_f64_hp, fast_pow_f64_hp,
    };

    pub(crate) const EPS: f64 = 0.622;
    pub(crate) const RD: f64 = 287.05;
    pub(crate) const CP: f64 = 1004.0;
    pub(crate) const LV: f64 = 2.5e6;
    pub(crate) const KAPPA: f64 = RD / CP;
    pub(crate) const INV_KAPPA: f64 = CP / RD;
    pub(crate) const C_DEN: f64 = LV * LV * EPS / RD;
    pub(crate) const TK_OFFSET: f64 = 273.15;
    pub(crate) const INLINE_LEVELS: usize = 64;

    /// Output memory layout for 2D/3D grid outputs.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum OutputOrder {
        Fortran,
        COrder,
    }

    #[derive(Clone, Copy)]
    pub(crate) struct SyncPtr(pub(crate) *mut f64);
    // SAFETY: Callers partition output indices disjointly across parallel tasks.
    unsafe impl Send for SyncPtr {}
    // SAFETY: Same disjoint-index invariant as `Send`.
    unsafe impl Sync for SyncPtr {}

    impl SyncPtr {
        /// # Safety
        /// Caller guarantees `idx` is in bounds and disjoint across concurrent threads.
        #[inline(always)]
        pub(crate) unsafe fn write_at(self, idx: usize, val: f64) {
            // SAFETY: Caller guarantees `idx` is in bounds and disjoint across threads.
            unsafe {
                *self.0.add(idx) = val;
            }
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) struct SyncPtrI32(pub(crate) *mut i32);
    // SAFETY: Callers partition output indices disjointly across parallel tasks.
    unsafe impl Send for SyncPtrI32 {}
    // SAFETY: Same disjoint-index invariant as `Send`.
    unsafe impl Sync for SyncPtrI32 {}

    impl SyncPtrI32 {
        /// # Safety
        /// Caller guarantees `idx` is in bounds and disjoint across concurrent threads.
        #[inline(always)]
        pub(crate) unsafe fn write_at(self, idx: usize, val: i32) {
            // SAFETY: Caller guarantees `idx` is in bounds and disjoint across threads.
            unsafe {
                *self.0.add(idx) = val;
            }
        }
    }

    /// Borrowed pressure grid source, including zero-copy 1D broadcast vertical profiles.
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum PressureGrid<'a> {
        Fortran(&'a [f64]),
        COrder(&'a [f64]),
        Shared1D(&'a [f64]),
    }

    impl<'a> From<GridInput3D<'a>> for PressureGrid<'a> {
        #[inline]
        fn from(g: GridInput3D<'a>) -> Self {
            match g {
                GridInput3D::Fortran(s) => Self::Fortran(s),
                GridInput3D::COrder(s) => Self::COrder(s),
            }
        }
    }

    impl<'a> PressureGrid<'a> {
        #[inline]
        pub(crate) fn validate_len(self, expected: usize, nlev: usize) -> bool {
            match self {
                Self::Fortran(s) | Self::COrder(s) => s.len() == expected,
                Self::Shared1D(s) => s.len() == nlev,
            }
        }
    }

    /// Inline stack buffer for up to `INLINE_LEVELS` (64) levels with heap fallback.
    #[allow(clippy::large_enum_variant)]
    pub(crate) enum LevelBuf64 {
        Inline([f64; INLINE_LEVELS], usize),
        Heap(Vec<f64>),
    }

    impl LevelBuf64 {
        #[inline]
        pub(crate) fn zeroed(len: usize) -> Self {
            if len <= INLINE_LEVELS {
                Self::Inline([0.0; INLINE_LEVELS], len)
            } else {
                Self::Heap(vec![0.0; len])
            }
        }

        #[inline(always)]
        pub(crate) fn as_slice(&self) -> &[f64] {
            match self {
                Self::Inline(arr, len) => &arr[..*len],
                Self::Heap(v) => v.as_slice(),
            }
        }

        #[inline(always)]
        pub(crate) fn as_mut_slice(&mut self) -> &mut [f64] {
            match self {
                Self::Inline(arr, len) => &mut arr[..*len],
                Self::Heap(v) => v.as_mut_slice(),
            }
        }
    }

    #[allow(clippy::large_enum_variant)]
    pub(crate) enum LevelBufUsize {
        Inline([usize; INLINE_LEVELS], usize),
        Heap(Vec<usize>),
    }

    impl LevelBufUsize {
        #[inline]
        pub(crate) fn zeroed(len: usize) -> Self {
            if len <= INLINE_LEVELS {
                Self::Inline([0; INLINE_LEVELS], len)
            } else {
                Self::Heap(vec![0; len])
            }
        }

        #[inline(always)]
        pub(crate) fn as_slice(&self) -> &[usize] {
            match self {
                Self::Inline(arr, len) => &arr[..*len],
                Self::Heap(v) => v.as_slice(),
            }
        }

        #[inline(always)]
        pub(crate) fn as_mut_slice(&mut self) -> &mut [usize] {
            match self {
                Self::Inline(arr, len) => &mut arr[..*len],
                Self::Heap(v) => v.as_mut_slice(),
            }
        }
    }

    /// Precomputed pressure-level invariants hoisted once across an entire uniform-pressure grid.
    pub(crate) struct SharedPressurePlan {
        pub(crate) nlev: usize,
        pub(crate) is_reversed: bool,
        pub(crate) p_hpa: LevelBuf64,
        pub(crate) p_pa: LevelBuf64,
        pub(crate) ln_p: LevelBuf64,
        pub(crate) p_pow_kappa: LevelBuf64,
        pub(crate) nsteps: LevelBufUsize,
        pub(crate) rk4_h: LevelBuf64,
    }

    /// Detect if a 3D pressure field is finite, strictly monotonic, and identical across all columns.
    pub(crate) fn detect_shared_pressure(
        nlev: usize,
        ncols: usize,
        p: PressureGrid<'_>,
    ) -> Option<SharedPressurePlan> {
        if nlev < 2 || ncols == 0 {
            return None;
        }

        let mut p0_buf = LevelBuf64::zeroed(nlev);
        let p0 = p0_buf.as_mut_slice();
        match p {
            PressureGrid::Shared1D(s) => {
                p0.copy_from_slice(s);
            }
            PressureGrid::Fortran(s) => {
                p0.copy_from_slice(&s[..nlev]);
            }
            PressureGrid::COrder(s) => {
                for k in 0..nlev {
                    p0[k] = s[k * ncols];
                }
            }
        }

        if !p0.iter().all(|&v| v.is_finite() && v > 0.0) {
            return None;
        }
        let decreasing = p0.windows(2).all(|w| w[1] < w[0]);
        let increasing = !decreasing && p0.windows(2).all(|w| w[1] > w[0]);
        if !decreasing && !increasing {
            return None;
        }

        match p {
            PressureGrid::Shared1D(_) => {}
            PressureGrid::Fortran(s) => {
                if ncols > 1 && s[nlev..2 * nlev] != *p0 {
                    return None;
                }
                let mid = (ncols / 2) * nlev;
                if ncols > 2 && s[mid..mid + nlev] != *p0 {
                    return None;
                }
                if !s.chunks_exact(nlev).all(|col| col == p0) {
                    return None;
                }
            }
            PressureGrid::COrder(s) => {
                if ncols > 1 {
                    for (k, &v0) in p0.iter().enumerate() {
                        if s[k * ncols + 1] != v0 {
                            return None;
                        }
                    }
                }
                if ncols > 2 {
                    let mid = ncols / 2;
                    for (k, &v0) in p0.iter().enumerate() {
                        if s[k * ncols + mid] != v0 {
                            return None;
                        }
                    }
                }
                for (k, &target) in p0.iter().enumerate() {
                    let row = &s[k * ncols..(k + 1) * ncols];
                    if !row.iter().all(|&v| v == target) {
                        return None;
                    }
                }
            }
        }

        let is_reversed = increasing;
        let mut p_hpa = LevelBuf64::zeroed(nlev);
        let mut p_pa = LevelBuf64::zeroed(nlev);
        let mut ln_p = LevelBuf64::zeroed(nlev);
        let mut p_pow_kappa = LevelBuf64::zeroed(nlev);
        let mut nsteps = LevelBufUsize::zeroed(nlev);
        let mut rk4_h = LevelBuf64::zeroed(nlev);

        {
            let ph = p_hpa.as_mut_slice();
            let ppa = p_pa.as_mut_slice();
            let lnp = ln_p.as_mut_slice();
            let pk = p_pow_kappa.as_mut_slice();
            for k in 0..nlev {
                let val = if is_reversed { p0[nlev - 1 - k] } else { p0[k] };
                ph[k] = val;
                ppa[k] = val * 100.0;
                lnp[k] = val.ln();
                pk[k] = val.powf(KAPPA);
            }
            let ns = nsteps.as_mut_slice();
            let rh = rk4_h.as_mut_slice();
            for k in 1..nlev {
                let dp = ppa[k] - ppa[k - 1];
                let steps = (dp.abs() / 200.0) as usize + 1;
                ns[k] = steps;
                rh[k] = dp / (steps as f64);
            }
        }

        Some(SharedPressurePlan {
            nlev,
            is_reversed,
            p_hpa,
            p_pa,
            ln_p,
            p_pow_kappa,
            nsteps,
            rk4_h,
        })
    }

    #[inline]
    pub(crate) fn adaptive_chunk_cols(ncols: usize) -> usize {
        let threads = skyborn_core::parallel::current_num_threads();
        let target = (ncols / (threads * 4)).clamp(64, 512);
        // Align to 8-lane SIMD batch size so interior chunks have zero tail.
        (target + 7) & !7
    }

    #[inline(always)]
    pub(crate) fn sat_vapor_pressure_hpa(tc: f64) -> f64 {
        6.112 * fast_exp_f64_hp(17.67 * tc / (tc + 243.5))
    }

    #[inline(always)]
    pub(crate) fn sat_vapor_pressure_pa_from_tk(tk: f64) -> f64 {
        let tc = tk - TK_OFFSET;
        611.2 * fast_exp_f64_hp(17.67 * tc / (tc + 243.5))
    }

    #[inline(always)]
    pub(crate) fn mixing_ratio_from_e_pa(p_pa: f64, e_pa: f64) -> f64 {
        let e = e_pa.max(1.0e-8).min(0.99 * p_pa);
        EPS * e / (p_pa - e)
    }

    #[inline(always)]
    pub(crate) fn virtual_temp_k(tk: f64, mixing_ratio: f64) -> f64 {
        tk * (mixing_ratio + EPS) / (EPS * (1.0 + mixing_ratio))
    }

    #[inline(always)]
    pub(crate) fn dt_dp_moist(p_pa: f64, t_k: f64) -> f64 {
        let tc = t_k - TK_OFFSET;
        let es = 611.2 * fast_exp_f64_hp(17.67 * tc / (tc + 243.5));
        let e = es.max(1.0e-8).min(0.99 * p_pa);
        let dp_e = p_pa - e;
        let eps_e = EPS * e;
        let t2 = t_k * t_k;
        ((RD * t_k * dp_e + LV * eps_e) * t2) / ((CP * t2 * dp_e + C_DEN * eps_e) * p_pa)
    }

    #[inline(always)]
    fn dt_dp_moist_x8(p_pa: f64, t: [f64; 8]) -> [f64; 8] {
        let mut arg = [0.0_f64; 8];
        for l in 0..8 {
            let tc = t[l] - TK_OFFSET;
            arg[l] = 17.67 * tc / (tc + 243.5);
        }
        let exp_v = fast_exp_f64_hp_x8(arg);
        let p_cap = 0.99 * p_pa;
        let mut out = [0.0_f64; 8];
        for l in 0..8 {
            let es = 611.2 * exp_v[l];
            let e = es.max(1.0e-8).min(p_cap);
            let dp_e = p_pa - e;
            let eps_e = EPS * e;
            let t2 = t[l] * t[l];
            out[l] =
                ((RD * t[l] * dp_e + LV * eps_e) * t2) / ((CP * t2 * dp_e + C_DEN * eps_e) * p_pa);
        }
        out
    }

    #[inline(always)]
    fn dt_dp_moist_x8_vec_p(p_pa: [f64; 8], t: [f64; 8]) -> [f64; 8] {
        let mut arg = [0.0_f64; 8];
        for l in 0..8 {
            let tc = t[l] - TK_OFFSET;
            arg[l] = 17.67 * tc / (tc + 243.5);
        }
        let exp_v = fast_exp_f64_hp_x8(arg);
        let mut out = [0.0_f64; 8];
        for l in 0..8 {
            let es = 611.2 * exp_v[l];
            let e = es.max(1.0e-8).min(0.99 * p_pa[l]);
            let dp_e = p_pa[l] - e;
            let eps_e = EPS * e;
            let t2 = t[l] * t[l];
            out[l] = ((RD * t[l] * dp_e + LV * eps_e) * t2)
                / ((CP * t2 * dp_e + C_DEN * eps_e) * p_pa[l]);
        }
        out
    }

    #[inline]
    pub(crate) fn rk4_integrate_moist_t_x8_var(
        p_start_pa: [f64; 8],
        t_start: [f64; 8],
        p_target_pa: [f64; 8],
    ) -> [f64; 8] {
        let mut nstep = [0usize; 8];
        let mut h = [0.0_f64; 8];
        let mut max_steps = 0usize;
        let mut p = p_start_pa;
        let mut t = t_start;

        for l in 0..8 {
            let dp_total = p_target_pa[l] - p_start_pa[l];
            if !dp_total.is_finite() {
                t[l] = f64::NAN;
                p[l] = 50_000.0;
            } else if dp_total.abs() >= 1.0e-9 {
                let ns = (dp_total.abs() / 200.0) as usize + 1;
                nstep[l] = ns;
                h[l] = dp_total / (ns as f64);
                if ns > max_steps {
                    max_steps = ns;
                }
            }
        }

        for step in 0..max_steps {
            let mut h_act = [0.0_f64; 8];
            let mut h_half = [0.0_f64; 8];
            let mut p_mid = [0.0_f64; 8];
            let mut p_next = [0.0_f64; 8];
            for l in 0..8 {
                let ha = if step < nstep[l] { h[l] } else { 0.0 };
                h_act[l] = ha;
                h_half[l] = 0.5 * ha;
                p_mid[l] = p[l] + h_half[l];
                p_next[l] = p[l] + ha;
            }
            let k1 = dt_dp_moist_x8_vec_p(p, t);
            let mut tmp = [0.0; 8];
            for l in 0..8 {
                tmp[l] = h_half[l].mul_add(k1[l], t[l]);
            }
            let k2 = dt_dp_moist_x8_vec_p(p_mid, tmp);
            for l in 0..8 {
                tmp[l] = h_half[l].mul_add(k2[l], t[l]);
            }
            let k3 = dt_dp_moist_x8_vec_p(p_mid, tmp);
            for l in 0..8 {
                tmp[l] = h_act[l].mul_add(k3[l], t[l]);
            }
            let k4 = dt_dp_moist_x8_vec_p(p_next, tmp);
            for l in 0..8 {
                t[l] += (h_act[l] / 6.0) * (k1[l] + k4[l] + 2.0 * (k2[l] + k3[l]));
            }
            p.copy_from_slice(&p_next);
        }
        t
    }

    #[inline]
    pub(crate) fn rk4_integrate_moist_t(p_start_pa: f64, t_start_k: f64, p_target_pa: f64) -> f64 {
        let dp_total = p_target_pa - p_start_pa;
        if !dp_total.is_finite() {
            return f64::NAN;
        }
        if dp_total.abs() < 1.0e-9 {
            return t_start_k;
        }

        let nstep = (dp_total.abs() / 200.0) as usize + 1;
        let h = dp_total / (nstep as f64);
        rk4_integrate_moist_t_steps(p_start_pa, t_start_k, nstep, h)
    }

    #[inline]
    pub(crate) fn rk4_integrate_moist_t_steps(
        p_start_pa: f64,
        t_start_k: f64,
        nstep: usize,
        h: f64,
    ) -> f64 {
        let h_half = 0.5 * h;
        let h_sixth = h / 6.0;
        let mut p = p_start_pa;
        let mut t = t_start_k;
        for _ in 0..nstep {
            let p_mid = p + h_half;
            let k1 = dt_dp_moist(p, t);
            let k2 = dt_dp_moist(p_mid, h_half.mul_add(k1, t));
            let k3 = dt_dp_moist(p_mid, h_half.mul_add(k2, t));
            let k4 = dt_dp_moist(p + h, h.mul_add(k3, t));
            t += h_sixth * (k1 + k4 + 2.0 * (k2 + k3));
            p += h;
        }
        t
    }

    #[inline]
    pub(crate) fn rk4_integrate_moist_t_x8_steps(
        p_start_pa: f64,
        t_start: [f64; 8],
        nstep: usize,
        h: f64,
    ) -> [f64; 8] {
        let h_half = 0.5 * h;
        let h_sixth = h / 6.0;
        let mut p = p_start_pa;
        let mut t = t_start;
        for _ in 0..nstep {
            let p_mid = p + h_half;
            let k1 = dt_dp_moist_x8(p, t);
            let mut tmp = [0.0; 8];
            for l in 0..8 {
                tmp[l] = h_half.mul_add(k1[l], t[l]);
            }
            let k2 = dt_dp_moist_x8(p_mid, tmp);
            for l in 0..8 {
                tmp[l] = h_half.mul_add(k2[l], t[l]);
            }
            let k3 = dt_dp_moist_x8(p_mid, tmp);
            for l in 0..8 {
                tmp[l] = h.mul_add(k3[l], t[l]);
            }
            let k4 = dt_dp_moist_x8(p + h, tmp);
            for l in 0..8 {
                t[l] += h_sixth * (k1[l] + k4[l] + 2.0 * (k2[l] + k3[l]));
            }
            p += h;
        }
        t
    }

    #[inline]
    pub(crate) fn lcl_bolton(p_hpa: f64, tc: f64, tdc: f64) -> (f64, f64) {
        let t = tc + TK_OFFSET;
        let td = (tdc + TK_OFFSET).max(173.15);
        let tlcl_k = 56.0 + 1.0 / (1.0 / (td - 56.0) + fast_ln_f64_hp(t / td) / 800.0);
        let plcl_hpa = p_hpa * fast_pow_f64_hp(tlcl_k / t, INV_KAPPA);
        (plcl_hpa, tlcl_k)
    }

    #[inline]
    pub(crate) fn thetae_bolton_like_metpy(p_hpa: f64, tc: f64, tdc: f64) -> f64 {
        let t = tc + TK_OFFSET;
        let td = (tdc + TK_OFFSET).max(173.15);
        let p_pa = p_hpa * 100.0;
        let e_pa = sat_vapor_pressure_hpa(tdc) * 100.0;
        let r = mixing_ratio_from_e_pa(p_pa, e_pa);
        let t_l = 56.0 + 1.0 / (1.0 / (td - 56.0) + fast_ln_f64_hp(t / td) / 800.0);
        let log_arg = (-KAPPA) * fast_ln_f64_hp((p_pa - e_pa) * 1.0e-5)
            + (0.28 * r) * fast_ln_f64_hp(t / t_l)
            + r * (1.0 + 0.448 * r) * (3036.0 / t_l - 1.78);
        t * fast_exp_f64_hp(log_arg)
    }

    #[inline]
    pub(crate) fn clean_and_sort_slices(
        p_in: &[f64],
        t_in: &[f64],
        td_in: &[f64],
        p_out: &mut [f64],
        t_out: &mut [f64],
        td_out: &mut [f64],
    ) -> usize {
        let mut m = 0usize;
        for ((&pv, &tv), &tdv) in p_in.iter().zip(t_in.iter()).zip(td_in.iter()) {
            if pv.is_finite() && tv.is_finite() && tdv.is_finite() {
                p_out[m] = pv;
                t_out[m] = tv;
                td_out[m] = tdv;
                m += 1;
            }
        }
        if m > 1 && p_out[0] < p_out[m - 1] {
            p_out[..m].reverse();
            t_out[..m].reverse();
            td_out[..m].reverse();
        }
        m
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn clean_and_sort_grid_col(
        nlev: usize,
        col_c: usize,
        col_f: usize,
        ncols: usize,
        p: PressureGrid<'_>,
        temperature: GridInput3D<'_>,
        dewpoint: GridInput3D<'_>,
        p_out: &mut [f64],
        t_out: &mut [f64],
        td_out: &mut [f64],
    ) -> usize {
        if let (PressureGrid::Fortran(ps), GridInput3D::Fortran(ts), GridInput3D::Fortran(tds)) =
            (p, temperature, dewpoint)
        {
            let start = col_f * nlev;
            let end = start + nlev;
            return clean_and_sort_slices(
                &ps[start..end],
                &ts[start..end],
                &tds[start..end],
                p_out,
                t_out,
                td_out,
            );
        }

        let f_base = col_f * nlev;
        let mut m = 0usize;
        for k in 0..nlev {
            let pv = match p {
                PressureGrid::Shared1D(s) => s[k],
                PressureGrid::Fortran(s) => s[f_base + k],
                PressureGrid::COrder(s) => s[k * ncols + col_c],
            };
            let tv = match temperature {
                GridInput3D::Fortran(s) => s[f_base + k],
                GridInput3D::COrder(s) => s[k * ncols + col_c],
            };
            let tdv = match dewpoint {
                GridInput3D::Fortran(s) => s[f_base + k],
                GridInput3D::COrder(s) => s[k * ncols + col_c],
            };
            if pv.is_finite() && tv.is_finite() && tdv.is_finite() {
                p_out[m] = pv;
                t_out[m] = tv;
                td_out[m] = tdv;
                m += 1;
            }
        }
        if m > 1 && p_out[0] < p_out[m - 1] {
            p_out[..m].reverse();
            t_out[..m].reverse();
            td_out[..m].reverse();
        }
        m
    }

    #[inline]
    pub(crate) fn grid_col_indices(col_f: usize, nlat: usize, nlon: usize) -> usize {
        let i = col_f / nlat;
        let j = col_f - i * nlat;
        j * nlon + i
    }

    #[inline]
    pub(crate) fn c_to_f_col(col_c: usize, nlat: usize, nlon: usize) -> usize {
        let j = col_c / nlon;
        let i = col_c - j * nlon;
        i * nlat + j
    }

    #[inline]
    pub(crate) fn validate_3d_shapes(
        nlev: usize,
        nlat: usize,
        nlon: usize,
        p: PressureGrid<'_>,
        t: GridInput3D<'_>,
        td: GridInput3D<'_>,
    ) -> Result<usize, String> {
        let expected = nlev
            .checked_mul(nlat)
            .and_then(|v| v.checked_mul(nlon))
            .ok_or_else(|| "grid dimensions overflow".to_string())?;
        if !p.validate_len(expected, nlev)
            || t.slice_len() != expected
            || td.slice_len() != expected
        {
            return Err("pressure, temperature, and dewpoint must share a shape".to_string());
        }
        Ok(nlat * nlon)
    }
}
