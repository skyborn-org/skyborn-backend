//! True spherical-metric conservative solver and reusable [`SphericalGridFillPlan`]
//! for regular (with or without poles) and full Gaussian latitude-longitude grids.

use crate::parallel::{par_try_for_each_index, par_try_for_each_init, DisjointChunksMut};

use crate::convergence::{
    compute_field_scale, compute_gap_radius_2d, optimal_sor_omega, resolve_max_iter,
    resolve_tolerance, ResolvedTolerance, YoungEstimator,
};
use crate::{
    cartesian_to_uv, compute_spherical_ring_metrics, compute_zonal_background_regular,
    global_valid_mean, initialize_ring_values, uv_to_cartesian, FillMethod, GridFillFloat,
    GridFillInfo, GridFillOptions, InitMode, MaxIterSpec, SphericalRingMetrics, ToleranceSpec,
    PAR_WORK_THRESHOLD,
};

/// Legacy options controlling spherical-metric Poisson/Laplace grid filling on regular,
/// Gaussian, and reduced Gaussian grids.
#[derive(Clone, Copy, Debug)]
pub struct SphericalOptions {
    /// Relaxation parameter (`0 < omega < 2`). `None` selects dynamic `omega*(D_max)` or PCG.
    pub omega: Option<f64>,
    /// Absolute convergence tolerance.
    pub tolerance: f64,
    /// Fixed maximum iteration count.
    pub itermax: u32,
    /// Initial guess strategy for masked cells.
    pub init_mode: InitMode,
}

impl Default for SphericalOptions {
    fn default() -> Self {
        Self {
            omega: None,
            tolerance: 1e-5,
            itermax: 1000,
            init_mode: InitMode::ZonalMean,
        }
    }
}

impl SphericalOptions {
    /// Convert legacy [`SphericalOptions`] into [`GridFillOptions`].
    pub fn to_grid_fill_options(&self) -> GridFillOptions {
        GridFillOptions {
            method: FillMethod::Harmonic,
            init_mode: self.init_mode,
            tol: ToleranceSpec::Absolute(self.tolerance),
            max_iter: MaxIterSpec::Fixed(self.itermax),
            omega: self.omega,
        }
    }
}

#[derive(Clone, Copy)]
struct SorNode {
    idx: usize,
    row: usize,
    n_idx: usize,
    s_idx: usize,
    w_idx: usize,
    e_idx: usize,
}

const FLAG_IS_POLE: u8 = 1 << 0;
const FLAG_NORTH_IS_POLE: u8 = 1 << 1;
const FLAG_SOUTH_IS_POLE: u8 = 1 << 2;
const FLAG_FIRST_COL: u8 = 1 << 3;
const FLAG_LAST_COL: u8 = 1 << 4;

#[derive(Clone, Copy)]
struct StencilCell {
    idx: u32,
    row: u32,
    n_idx: u32,
    s_idx: u32,
    w_idx: u32,
    e_idx: u32,
    flags: u8,
}

impl StencilCell {
    #[inline(always)]
    fn idx(self) -> usize {
        self.idx as usize
    }

    #[inline(always)]
    fn row(self) -> usize {
        self.row as usize
    }

    #[inline(always)]
    fn n_idx(self) -> usize {
        self.n_idx as usize
    }

    #[inline(always)]
    fn s_idx(self) -> usize {
        self.s_idx as usize
    }

    #[inline(always)]
    fn w_idx(self) -> usize {
        self.w_idx as usize
    }

    #[inline(always)]
    fn e_idx(self) -> usize {
        self.e_idx as usize
    }

    #[inline(always)]
    fn is_pole(self) -> bool {
        (self.flags & FLAG_IS_POLE) != 0
    }

    #[inline(always)]
    fn north_is_pole(self) -> bool {
        (self.flags & FLAG_NORTH_IS_POLE) != 0
    }

    #[inline(always)]
    fn south_is_pole(self) -> bool {
        (self.flags & FLAG_SOUTH_IS_POLE) != 0
    }

    #[inline(always)]
    fn is_first_col(self) -> bool {
        (self.flags & FLAG_FIRST_COL) != 0
    }

    #[inline(always)]
    fn is_last_col(self) -> bool {
        (self.flags & FLAG_LAST_COL) != 0
    }
}

struct SphericalWorkerWorkspace {
    work: Vec<f64>,
    u_bg: Vec<f64>,
    seg_s: Vec<usize>,
    seg_s_val: Vec<f64>,
    seg_e: Vec<usize>,
    seg_e_val: Vec<f64>,
    diag_m: Vec<f64>,
    b_scr: Vec<f64>,
    r_m: Vec<f64>,
    z_m: Vec<f64>,
    p_m: Vec<f64>,
    ap_m: Vec<f64>,
    p_grid: Vec<f64>,
    k_buf: Vec<f64>,
    y_buf: Vec<f64>,
    ky_buf: Vec<f64>,
    ssor_buf: Vec<f64>,
}

impl SphericalWorkerWorkspace {
    fn new(plan: &SphericalGridFillPlan, opts: &GridFillOptions) -> Self {
        let is_screened = matches!(opts.method, FillMethod::Screened { .. });
        let u_bg = if is_screened {
            vec![0.0_f64; plan.nlat]
        } else {
            Vec::new()
        };

        if plan.uses_sor(opts) {
            return Self {
                work: vec![0.0_f64; plan.plane],
                u_bg,
                seg_s: Vec::new(),
                seg_s_val: Vec::new(),
                seg_e: Vec::new(),
                seg_e_val: Vec::new(),
                diag_m: Vec::new(),
                b_scr: Vec::new(),
                r_m: Vec::new(),
                z_m: Vec::new(),
                p_m: Vec::new(),
                ap_m: Vec::new(),
                p_grid: Vec::new(),
                k_buf: Vec::new(),
                y_buf: Vec::new(),
                ky_buf: Vec::new(),
                ssor_buf: Vec::new(),
            };
        }

        let nm = plan.n_missing;
        let mut diag_m = vec![0.0_f64; nm];
        match opts.method {
            FillMethod::Harmonic => {
                for (m_id, cell) in plan.missing_stencils.iter().enumerate() {
                    diag_m[m_id] = plan.metrics.diag_harm[cell.row()].max(1e-30);
                }
            }
            FillMethod::Screened { length_scale_rad } => {
                let inv_l2 = 1.0 / (length_scale_rad * length_scale_rad);
                for (m_id, cell) in plan.missing_stencils.iter().enumerate() {
                    let j = cell.row();
                    let s_j = plan.metrics.area[j] * inv_l2;
                    diag_m[m_id] = (plan.metrics.diag_harm[j] + s_j).max(1e-30);
                }
            }
            FillMethod::Biharmonic => {
                diag_m.copy_from_slice(&plan.diag_bih);
            }
            FillMethod::Blend {
                alpha,
                length_scale_rad,
            } => {
                let w_h = 1.0 - alpha;
                let w_b = alpha * length_scale_rad * length_scale_rad;
                for (m_id, cell) in plan.missing_stencils.iter().enumerate() {
                    diag_m[m_id] = (w_h * plan.metrics.diag_harm[cell.row()]
                        + w_b * plan.diag_bih[m_id])
                        .max(1e-30);
                }
            }
        }

        let needs_bih_bufs = matches!(
            opts.method,
            FillMethod::Biharmonic | FillMethod::Blend { .. }
        );
        let needs_ssor_buf = matches!(
            opts.method,
            FillMethod::Harmonic | FillMethod::Screened { .. }
        );

        Self {
            work: vec![0.0_f64; plan.plane],
            u_bg,
            seg_s: Vec::new(),
            seg_s_val: Vec::new(),
            seg_e: Vec::new(),
            seg_e_val: Vec::new(),
            diag_m,
            b_scr: if is_screened {
                vec![0.0_f64; nm]
            } else {
                Vec::new()
            },
            r_m: vec![0.0_f64; nm],
            z_m: vec![0.0_f64; nm],
            p_m: vec![0.0_f64; nm],
            ap_m: vec![0.0_f64; nm],
            p_grid: vec![0.0_f64; plan.plane],
            k_buf: vec![0.0_f64; plan.plane],
            y_buf: if needs_bih_bufs {
                vec![0.0_f64; plan.plane]
            } else {
                Vec::new()
            },
            ky_buf: if needs_bih_bufs {
                vec![0.0_f64; plan.plane]
            } else {
                Vec::new()
            },
            ssor_buf: if needs_ssor_buf {
                vec![0.0_f64; plan.plane]
            } else {
                Vec::new()
            },
        }
    }
}

/// Reusable precomputed solver plan for a fixed spherical regular/Gaussian grid geometry and mask.
///
/// Precomputes conservative finite-volume ring metrics, symmetric stiffness conductances,
/// `O(N)` multi-source BFS gap radius `D_max`, dynamic relaxation factor `omega*`,
/// Red-Black SOR node schedules, and the 1-ring boundary collar for matrix-free variational
/// biharmonic (`L^T A L`) / blended solves.
pub struct SphericalGridFillPlan {
    nlat: usize,
    nlon: usize,
    plane: usize,
    colat_rad: Vec<f64>,
    mask: Vec<i32>,
    metrics: SphericalRingMetrics,
    gap_radius: u32,
    n_missing: usize,
    has_north_pole: bool,
    has_south_pole: bool,
    has_high_anisotropy: bool,
    // Ordered list of all masked cell linear indices (row-major).
    missing_cells: Vec<usize>,
    // Precomputed flat stencil entries for masked cells (row-major).
    missing_stencils: Vec<StencilCell>,
    // Masked cells + 1-ring valid boundary collar (for matrix-free K A^-1 K).
    active_stencils: Vec<StencilCell>,
    // Non-pole Red / Black / Odd-seam nodes for RB-SOR.
    red_nodes: Vec<SorNode>,
    black_nodes: Vec<SorNode>,
    seam_nodes: Vec<SorNode>,
    // Polar rows that contain at least one masked cell.
    pole_rows: Vec<usize>,
    // Precomputed exact diagonal of `L^T A L = K A^-1 K` on `missing_cells`.
    diag_bih: Vec<f64>,
}

impl SphericalGridFillPlan {
    /// Build a reusable spherical grid-fill plan for `(nlat, nlon)` colatitudes and `mask`.
    ///
    /// - `colat_rad`: strictly monotonic colatitudes in `[0, pi]` (N2S or S2N).
    /// - `mask`: length `nlat * nlon`, non-zero indicates masked/missing cells.
    pub fn new(nlat: usize, nlon: usize, colat_rad: &[f64], mask: &[i32]) -> Result<Self, String> {
        if nlat < 3 || nlon < 3 {
            return Err(format!(
                "Regular/Gaussian spherical gridfill requires nlat >= 3 and nlon >= 3, got ({nlat}, {nlon})"
            ));
        }
        let plane = nlat * nlon;
        if u32::try_from(plane).is_err() {
            return Err(format!("grid plane size {plane} exceeds u32::MAX"));
        }
        if colat_rad.len() != nlat {
            return Err(format!(
                "colat_rad length {} does not match nlat {nlat}",
                colat_rad.len()
            ));
        }
        if mask.len() < plane {
            return Err(format!(
                "mask length {} is shorter than nlat * nlon ({plane})",
                mask.len()
            ));
        }
        let pl = vec![nlon; nlat];
        let metrics = compute_spherical_ring_metrics(colat_rad, &pl)?;
        let norm_mask: Vec<i32> = mask[..plane].iter().map(|&m| i32::from(m != 0)).collect();
        let gap_radius = compute_gap_radius_2d(&norm_mask, nlat, nlon, true);

        let has_north_pole = metrics.is_pole[0];
        let has_south_pole = metrics.is_pole[nlat - 1];

        let make_stencil = |j: usize, i: usize| -> StencilCell {
            let row_off = j * nlon;
            let idx = row_off + i;
            let n_idx = if j > 0 { (j - 1) * nlon + i } else { idx };
            let s_idx = if j + 1 < nlat {
                (j + 1) * nlon + i
            } else {
                idx
            };
            let w_idx = row_off + if i == 0 { nlon - 1 } else { i - 1 };
            let e_idx = row_off + if i + 1 == nlon { 0 } else { i + 1 };
            let mut flags = 0_u8;
            if metrics.is_pole[j] {
                flags |= FLAG_IS_POLE;
            }
            if j > 0 && metrics.is_pole[j - 1] {
                flags |= FLAG_NORTH_IS_POLE;
            }
            if j + 1 < nlat && metrics.is_pole[j + 1] {
                flags |= FLAG_SOUTH_IS_POLE;
            }
            if i == 0 {
                flags |= FLAG_FIRST_COL;
            }
            if i + 1 == nlon {
                flags |= FLAG_LAST_COL;
            }
            StencilCell {
                idx: idx as u32,
                row: j as u32,
                n_idx: n_idx as u32,
                s_idx: s_idx as u32,
                w_idx: w_idx as u32,
                e_idx: e_idx as u32,
                flags,
            }
        };

        let mut missing_cells = Vec::new();
        let mut missing_stencils = Vec::new();
        let mut red_nodes = Vec::new();
        let mut black_nodes = Vec::new();
        let mut seam_nodes = Vec::new();
        let mut pole_rows = Vec::new();
        let odd_nlon = nlon % 2 == 1;

        for (j, &is_pole) in metrics.is_pole.iter().enumerate() {
            let row_off = j * nlon;
            let mut row_has_missing = false;
            for i in 0..nlon {
                let idx = row_off + i;
                if norm_mask[idx] == 0 {
                    continue;
                }
                row_has_missing = true;
                let stencil = make_stencil(j, i);
                missing_cells.push(idx);
                missing_stencils.push(stencil);

                if !is_pole {
                    let node = SorNode {
                        idx,
                        row: j,
                        n_idx: stencil.n_idx(),
                        s_idx: stencil.s_idx(),
                        w_idx: stencil.w_idx(),
                        e_idx: stencil.e_idx(),
                    };
                    if odd_nlon && i == nlon - 1 {
                        seam_nodes.push(node);
                    } else if (j + i) % 2 == 0 {
                        red_nodes.push(node);
                    } else {
                        black_nodes.push(node);
                    }
                }
            }
            if is_pole && row_has_missing {
                pole_rows.push(j);
            }
        }

        let n_missing = missing_cells.len();
        let has_high_anisotropy = missing_stencils.iter().any(|cell| {
            let j = cell.row();
            if cell.is_pole() {
                return true;
            }
            let c_merid = metrics.cn[j] + metrics.cs[j];
            c_merid <= 0.0 || (metrics.cew[j] / c_merid) > 12.0
        });

        // Build `active_stencils = M union B_1` (cells needed for `y = A^-1 K u` so `K y` on `M` is exact).
        let mut is_active = vec![false; plane];
        for cell in &missing_stencils {
            let j = cell.row();
            is_active[cell.idx()] = true;
            if cell.is_pole() {
                let adj = if j == 0 { 1 } else { nlat - 2 };
                let adj_off = adj * nlon;
                is_active[adj_off..adj_off + nlon].fill(true);
                continue;
            }
            if j > 0 {
                if cell.north_is_pole() {
                    is_active[..nlon].fill(true);
                } else {
                    is_active[cell.n_idx()] = true;
                }
            }
            if j + 1 < nlat {
                if cell.south_is_pole() {
                    let poff = (nlat - 1) * nlon;
                    is_active[poff..poff + nlon].fill(true);
                } else {
                    is_active[cell.s_idx()] = true;
                }
            }
            is_active[cell.w_idx()] = true;
            is_active[cell.e_idx()] = true;
        }
        // If any cell on row 1 (or nlat-2) is active and adjacent row is a pole, ensure pole row is active.
        if has_north_pole && (0..nlon).any(|k| is_active[nlon + k]) {
            is_active[..nlon].fill(true);
        }
        if has_south_pole && (0..nlon).any(|k| is_active[(nlat - 2) * nlon + k]) {
            let poff = (nlat - 1) * nlon;
            is_active[poff..poff + nlon].fill(true);
        }

        let mut active_stencils = Vec::new();
        for j in 0..nlat {
            let row_off = j * nlon;
            for i in 0..nlon {
                if is_active[row_off + i] {
                    active_stencils.push(make_stencil(j, i));
                }
            }
        }

        // Exact diagonal of `L^T A L = K A^-1 K` on `missing_cells`.
        let mut diag_bih = vec![0.0_f64; n_missing];
        let inv_nlon = 1.0 / (nlon as f64);
        for (m_id, cell) in missing_stencils.iter().enumerate() {
            let j = cell.row();
            let mut d = 0.0_f64;
            if cell.is_pole() {
                let adj = if j == 0 { 1 } else { nlat - 2 };
                let g_pole = metrics.diag_harm[j];
                d += (g_pole * g_pole) / metrics.area[j];
                d += (g_pole * g_pole) * inv_nlon / metrics.area[adj];
            } else {
                let d_self = metrics.diag_harm[j];
                d += (d_self * d_self) / metrics.area[j];
                if j > 0 {
                    let gn = metrics.gn[j];
                    if cell.north_is_pole() {
                        d += (gn * gn) * inv_nlon / metrics.area[j - 1];
                    } else {
                        d += (gn * gn) / metrics.area[j - 1];
                    }
                }
                if j + 1 < nlat {
                    let gs = metrics.gs[j];
                    if cell.south_is_pole() {
                        d += (gs * gs) * inv_nlon / metrics.area[j + 1];
                    } else {
                        d += (gs * gs) / metrics.area[j + 1];
                    }
                }
                let gew = metrics.gew[j];
                d += 2.0 * (gew * gew) / metrics.area[j];
            }
            diag_bih[m_id] = d.max(1e-30);
        }

        Ok(Self {
            nlat,
            nlon,
            plane,
            colat_rad: colat_rad.to_vec(),
            mask: norm_mask,
            metrics,
            gap_radius,
            n_missing,
            has_north_pole,
            has_south_pole,
            has_high_anisotropy,
            missing_cells,
            missing_stencils,
            active_stencils,
            red_nodes,
            black_nodes,
            seam_nodes,
            pole_rows,
            diag_bih,
        })
    }

    /// Number of latitude rings.
    pub fn nlat(&self) -> usize {
        self.nlat
    }

    /// Number of longitude columns.
    pub fn nlon(&self) -> usize {
        self.nlon
    }

    /// Precomputed BFS gap radius `D_max` (`0` when no cells are masked).
    pub fn gap_radius(&self) -> u32 {
        self.gap_radius
    }

    /// Number of masked cells in this plan.
    pub fn n_missing(&self) -> usize {
        self.n_missing
    }

    /// Colatitudes in radians.
    pub fn colat_rad(&self) -> &[f64] {
        &self.colat_rad
    }

    /// Normalized 0/1 mask (`nlat * nlon`).
    pub fn mask(&self) -> &[i32] {
        &self.mask
    }

    fn validate_options(&self, opts: &GridFillOptions) -> Result<(), String> {
        opts.method.validate()?;
        if let Some(om) = opts.omega {
            if !om.is_finite() || om <= 0.0 || om >= 2.0 {
                return Err(format!(
                    "relaxation parameter omega must lie in (0, 2), got {om}"
                ));
            }
        }
        Ok(())
    }

    fn uses_sor(&self, opts: &GridFillOptions) -> bool {
        matches!(
            opts.method,
            FillMethod::Harmonic | FillMethod::Screened { .. }
        ) && (opts.omega.is_some() || (self.gap_radius <= 5 && !self.has_high_anisotropy))
    }

    fn fill_slice_with_workspace<T: GridFillFloat>(
        &self,
        g_slice: &mut [T],
        opts: &GridFillOptions,
        ws: &mut SphericalWorkerWorkspace,
    ) -> Result<GridFillInfo, String> {
        for (dst, &src) in ws.work.iter_mut().zip(g_slice[..self.plane].iter()) {
            *dst = src.to_f64();
        }
        let info = self.solve_work_slice(ws, opts)?;
        for &idx in &self.missing_cells {
            g_slice[idx] = T::from_f64(ws.work[idx]);
        }
        Ok(info)
    }

    /// Fill a single `(nlat, nlon)` grid slice in-place.
    pub fn fill_slice<T: GridFillFloat>(
        &self,
        grid: &mut [T],
        opts: &GridFillOptions,
    ) -> Result<GridFillInfo, String> {
        self.validate_options(opts)?;
        if grid.len() < self.plane {
            return Err("grid buffer shorter than nlat * nlon".to_string());
        }
        if self.n_missing == 0 {
            return Ok(GridFillInfo::empty());
        }
        let mut ws = SphericalWorkerWorkspace::new(self, opts);
        self.fill_slice_with_workspace(grid, opts, &mut ws)
    }

    /// Fill a C-order `(nt, nlat, nlon)` batch sharing this plan's mask in parallel.
    pub fn fill_batch<T: GridFillFloat>(
        &self,
        grids: &mut [T],
        nt: usize,
        opts: &GridFillOptions,
    ) -> Result<Vec<GridFillInfo>, String> {
        self.validate_options(opts)?;
        if grids.len() < nt * self.plane {
            return Err("grids buffer shorter than nt * nlat * nlon".to_string());
        }
        if nt == 0 {
            return Ok(Vec::new());
        }
        if self.n_missing == 0 {
            return Ok(vec![GridFillInfo::empty(); nt]);
        }

        let mut infos = vec![GridFillInfo::empty(); nt];

        if nt >= 2 && nt * self.plane >= PAR_WORK_THRESHOLD {
            let g_c = DisjointChunksMut::new(&mut grids[..nt * self.plane], self.plane);
            let i_c = DisjointChunksMut::new(&mut infos, 1);
            par_try_for_each_init(
                nt,
                || SphericalWorkerWorkspace::new(self, opts),
                |ws, k| -> Result<(), String> {
                    let g_slice = g_c.take(k);
                    let info_out = i_c.take_one(k);
                    *info_out = self.fill_slice_with_workspace(g_slice, opts, ws)?;
                    Ok(())
                },
            )?;
        } else {
            let mut ws = SphericalWorkerWorkspace::new(self, opts);
            for (g_slice, info_out) in grids[..nt * self.plane]
                .chunks_mut(self.plane)
                .zip(infos.iter_mut())
            {
                *info_out = self.fill_slice_with_workspace(g_slice, opts, &mut ws)?;
            }
        }

        Ok(infos)
    }

    /// Fill a C-order `(nt, nlat, nlon)` vector wind batch `(u, v)` using 3D Cartesian
    /// `(Vx, Vy, Vz)` embedding followed by tangent projection back onto `(e_lon, e_lat)`.
    pub fn fill_uv_batch<T: GridFillFloat>(
        &self,
        u: &mut [T],
        v: &mut [T],
        lon_rad: &[f64],
        nt: usize,
        opts: &GridFillOptions,
    ) -> Result<Vec<GridFillInfo>, String> {
        self.validate_options(opts)?;
        if lon_rad.len() != self.nlon {
            return Err(format!(
                "lon_rad length {} does not match nlon {}",
                lon_rad.len(),
                self.nlon
            ));
        }
        if u.len() < nt * self.plane || v.len() < nt * self.plane {
            return Err("u or v buffer shorter than nt * nlat * nlon".to_string());
        }
        if nt == 0 {
            return Ok(Vec::new());
        }
        if self.n_missing == 0 {
            return Ok(vec![GridFillInfo::empty(); nt]);
        }

        let mut sin_theta = Vec::with_capacity(self.nlat);
        let mut cos_theta = Vec::with_capacity(self.nlat);
        for &c in &self.colat_rad {
            sin_theta.push(c.sin());
            cos_theta.push(c.cos());
        }
        let mut sin_lon = Vec::with_capacity(self.nlon);
        let mut cos_lon = Vec::with_capacity(self.nlon);
        for &l in lon_rad {
            sin_lon.push(l.sin());
            cos_lon.push(l.cos());
        }

        // Pack all `3 * nt` Cartesian components `(Vx, Vy, Vz)` and fill in one parallel batch.
        let mut cart = vec![0.0_f64; 3 * nt * self.plane];
        for k in 0..nt {
            let u_k = &u[k * self.plane..(k + 1) * self.plane];
            let v_k = &v[k * self.plane..(k + 1) * self.plane];
            let base = 3 * k * self.plane;
            let (vx_slice, rest) = cart[base..base + 3 * self.plane].split_at_mut(self.plane);
            let (vy_slice, vz_slice) = rest.split_at_mut(self.plane);

            for j in 0..self.nlat {
                let st = sin_theta[j];
                let ct = cos_theta[j];
                let row_off = j * self.nlon;
                for i in 0..self.nlon {
                    let idx = row_off + i;
                    if self.mask[idx] == 0 {
                        let (vx, vy, vz) = uv_to_cartesian(
                            u_k[idx].to_f64(),
                            v_k[idx].to_f64(),
                            st,
                            ct,
                            sin_lon[i],
                            cos_lon[i],
                        );
                        vx_slice[idx] = vx;
                        vy_slice[idx] = vy;
                        vz_slice[idx] = vz;
                    }
                }
            }
        }

        let comp_infos = self.fill_batch(&mut cart, 3 * nt, opts)?;

        let mut infos = Vec::with_capacity(nt);
        for k in 0..nt {
            let u_k = &mut u[k * self.plane..(k + 1) * self.plane];
            let v_k = &mut v[k * self.plane..(k + 1) * self.plane];
            let base = 3 * k * self.plane;
            let vx_slice = &cart[base..base + self.plane];
            let vy_slice = &cart[base + self.plane..base + 2 * self.plane];
            let vz_slice = &cart[base + 2 * self.plane..base + 3 * self.plane];

            for &idx in &self.missing_cells {
                let j = idx / self.nlon;
                let i = idx % self.nlon;
                let (uu, vv) = cartesian_to_uv(
                    vx_slice[idx],
                    vy_slice[idx],
                    vz_slice[idx],
                    sin_theta[j],
                    cos_theta[j],
                    sin_lon[i],
                    cos_lon[i],
                );
                u_k[idx] = T::from_f64(uu);
                v_k[idx] = T::from_f64(vv);
            }

            let ix = comp_infos[3 * k];
            let iy = comp_infos[3 * k + 1];
            let iz = comp_infos[3 * k + 2];
            infos.push(GridFillInfo {
                converged: ix.converged && iy.converged && iz.converged,
                n_iter: ix.n_iter.max(iy.n_iter).max(iz.n_iter),
                rel_residual: ix.rel_residual.max(iy.rel_residual).max(iz.rel_residual),
                abs_residual: ix.abs_residual.max(iy.abs_residual).max(iz.abs_residual),
                est_error: ix.est_error.max(iy.est_error).max(iz.est_error),
                gap_radius: self.gap_radius,
                omega_used: ix.omega_used,
                n_missing: self.n_missing,
            });
        }

        Ok(infos)
    }

    fn initialize_work(&self, ws: &mut SphericalWorkerWorkspace, init_mode: InitMode) -> f64 {
        let global_mean = global_valid_mean(&ws.work, &self.mask);
        let fallback = match init_mode {
            InitMode::Constant(v) => v,
            InitMode::GlobalMean | InitMode::ZonalMean | InitMode::ZonalLinear => global_mean,
        };
        for j in 0..self.nlat {
            let s = j * self.nlon;
            let e = s + self.nlon;
            initialize_ring_values(
                &mut ws.work[s..e],
                &self.mask[s..e],
                init_mode,
                true,
                fallback,
                &mut ws.seg_s,
                &mut ws.seg_s_val,
                &mut ws.seg_e,
                &mut ws.seg_e_val,
            );
        }
        global_mean
    }

    fn solve_work_slice(
        &self,
        ws: &mut SphericalWorkerWorkspace,
        opts: &GridFillOptions,
    ) -> Result<GridFillInfo, String> {
        let (scale, n_valid) = compute_field_scale(&ws.work, &self.mask);
        let tol = resolve_tolerance(opts.tol, scale)?;
        let global_mean = self.initialize_work(ws, opts.init_mode);

        if n_valid == 0 {
            return Ok(GridFillInfo {
                converged: true,
                n_iter: 0,
                rel_residual: 0.0,
                abs_residual: 0.0,
                est_error: 0.0,
                gap_radius: self.gap_radius,
                omega_used: 1.0,
                n_missing: self.n_missing,
            });
        }

        let has_u_bg = matches!(opts.method, FillMethod::Screened { .. });
        if has_u_bg {
            compute_zonal_background_regular(
                &ws.work,
                &self.mask,
                self.nlat,
                self.nlon,
                global_mean,
                &mut ws.u_bg,
            );
        }

        if self.uses_sor(opts) {
            let inv_l2 = match opts.method {
                FillMethod::Screened { length_scale_rad } => {
                    1.0 / (length_scale_rad * length_scale_rad)
                }
                _ => 0.0,
            };
            let omega = opts
                .omega
                .unwrap_or_else(|| optimal_sor_omega(self.gap_radius));
            let max_iter =
                resolve_max_iter(opts.max_iter, opts.method, self.gap_radius, tol.rtol, false);
            let u_bg = if has_u_bg {
                Some(ws.u_bg.as_slice())
            } else {
                None
            };
            Ok(self.solve_rb_sor(&mut ws.work, omega, inv_l2, u_bg, scale, tol, max_iter))
        } else {
            let max_iter =
                resolve_max_iter(opts.max_iter, opts.method, self.gap_radius, tol.rtol, true);
            Ok(self.solve_pcg(ws, opts.method, scale, tol, max_iter))
        }
    }

    #[inline]
    fn row_mean(&self, grid: &[f64], row: usize) -> f64 {
        let off = row * self.nlon;
        let mut sum = 0.0_f64;
        for &v in &grid[off..off + self.nlon] {
            sum += v;
        }
        sum / (self.nlon as f64)
    }

    fn compute_harmonic_screened_residual(
        &self,
        work: &[f64],
        inv_l2: f64,
        u_bg: Option<&[f64]>,
    ) -> f64 {
        let mut max_res = 0.0_f64;
        let mut adj_n_mean = 0.0_f64;
        let mut adj_s_mean = 0.0_f64;
        if self.has_north_pole {
            adj_n_mean = self.row_mean(work, 1);
        }
        if self.has_south_pole {
            adj_s_mean = self.row_mean(work, self.nlat - 2);
        }

        for cell in &self.missing_stencils {
            let j = cell.row();
            let cur = work[cell.idx()];
            let s_j = if inv_l2 > 0.0 {
                self.metrics.area[j] * inv_l2
            } else {
                0.0
            };
            let bg_term = match u_bg {
                Some(bg) => s_j * bg[j],
                None => 0.0,
            };

            let r = if cell.is_pole() {
                let adj_mean = if j == 0 { adj_n_mean } else { adj_s_mean };
                let g_pole = self.metrics.diag_harm[j];
                let target = (g_pole * adj_mean + bg_term) / (g_pole + s_j);
                (target - cur).abs()
            } else {
                let n_val = if j > 0 { work[cell.n_idx()] } else { 0.0 };
                let s_val = if j + 1 < self.nlat {
                    work[cell.s_idx()]
                } else {
                    0.0
                };
                let w_val = work[cell.w_idx()];
                let e_val = work[cell.e_idx()];
                let d_tot = self.metrics.diag_harm[j] + s_j;
                let target = (self.metrics.gn[j] * n_val
                    + self.metrics.gs[j] * s_val
                    + self.metrics.gew[j] * (w_val + e_val)
                    + bg_term)
                    / d_tot;
                (target - cur).abs()
            };
            if r > max_res {
                max_res = r;
            }
        }
        max_res
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_rb_sor(
        &self,
        work: &mut [f64],
        omega: f64,
        inv_l2: f64,
        u_bg: Option<&[f64]>,
        scale: f64,
        tol: ResolvedTolerance,
        max_iter: u32,
    ) -> GridFillInfo {
        let mut young = YoungEstimator::new(omega, self.gap_radius);
        let tol_target = if tol.is_absolute {
            tol.atol
        } else {
            tol.rtol * scale
        };

        let mut iter = 0_u32;
        let mut converged = false;
        let mut est_error = f64::INFINITY;
        let mut abs_residual = f64::INFINITY;

        let sweep_nodes =
            |nodes: &[SorNode], work: &mut [f64], du_inf: &mut f64, du_sq: &mut f64| {
                for node in nodes {
                    let j = node.row;
                    let cur = work[node.idx];
                    let target = if inv_l2 > 0.0 {
                        let s_j = self.metrics.area[j] * inv_l2;
                        let bg_val = u_bg.map_or(0.0, |bg| bg[j]);
                        let num = self.metrics.gn[j] * work[node.n_idx]
                            + self.metrics.gs[j] * work[node.s_idx]
                            + self.metrics.gew[j] * (work[node.w_idx] + work[node.e_idx])
                            + s_j * bg_val;
                        num / (self.metrics.diag_harm[j] + s_j)
                    } else {
                        self.metrics.cn[j] * work[node.n_idx]
                            + self.metrics.cs[j] * work[node.s_idx]
                            + self.metrics.cew[j] * (work[node.w_idx] + work[node.e_idx])
                    };
                    let du = (target - cur) * omega;
                    work[node.idx] = cur + du;
                    let adu = du.abs();
                    if adu > *du_inf {
                        *du_inf = adu;
                    }
                    *du_sq += du * du;
                }
            };

        while iter < max_iter {
            iter += 1;
            let mut du_inf = 0.0_f64;
            let mut du_sq = 0.0_f64;

            sweep_nodes(&self.red_nodes, work, &mut du_inf, &mut du_sq);
            sweep_nodes(&self.black_nodes, work, &mut du_inf, &mut du_sq);
            if !self.seam_nodes.is_empty() {
                sweep_nodes(&self.seam_nodes, work, &mut du_inf, &mut du_sq);
            }

            for &pj in &self.pole_rows {
                let adj = if pj == 0 { 1 } else { self.nlat - 2 };
                let ring_mean = self.row_mean(work, adj);
                let target = if inv_l2 > 0.0 {
                    let s_j = self.metrics.area[pj] * inv_l2;
                    let bg_val = u_bg.map_or(0.0, |bg| bg[pj]);
                    let g_pole = self.metrics.diag_harm[pj];
                    (g_pole * ring_mean + s_j * bg_val) / (g_pole + s_j)
                } else {
                    ring_mean
                };
                let off = pj * self.nlon;
                for i in 0..self.nlon {
                    let idx = off + i;
                    if self.mask[idx] != 0 {
                        let cur = work[idx];
                        let du = (target - cur) * omega;
                        work[idx] = cur + du;
                        let adu = du.abs();
                        if adu > du_inf {
                            du_inf = adu;
                        }
                        du_sq += du * du;
                    }
                }
            }

            est_error = young.update(iter, du_inf, du_sq.sqrt());

            // Check true normalized PDE residual only when Young estimate looks close (or every 16 steps
            // if step delta is small) to avoid an extra pass during early iterations.
            if est_error <= tol_target || du_inf == 0.0 {
                abs_residual = self.compute_harmonic_screened_residual(work, inv_l2, u_bg);
                if abs_residual <= tol_target && est_error <= tol_target {
                    converged = true;
                    break;
                }
            }
        }

        if !converged {
            abs_residual = self.compute_harmonic_screened_residual(work, inv_l2, u_bg);
            if max_iter == 0 {
                est_error = abs_residual;
            }
        }

        GridFillInfo {
            converged,
            n_iter: iter,
            rel_residual: abs_residual / scale,
            abs_residual,
            est_error,
            gap_radius: self.gap_radius,
            omega_used: omega,
            n_missing: self.n_missing,
        }
    }

    /// Compute `(K u)` on a selected list of grid cells (using symmetric rank-1 pole coupling).
    fn apply_k_on_cells(&self, grid: &[f64], cells: &[StencilCell], out: &mut [f64]) {
        let p0_mean = if self.has_north_pole {
            self.row_mean(grid, 0)
        } else {
            0.0
        };
        let p1_mean = if self.has_north_pole {
            self.row_mean(grid, 1)
        } else {
            0.0
        };
        let ps_mean = if self.has_south_pole {
            self.row_mean(grid, self.nlat - 1)
        } else {
            0.0
        };
        let ps_adj_mean = if self.has_south_pole {
            self.row_mean(grid, self.nlat - 2)
        } else {
            0.0
        };

        for cell in cells {
            let j = cell.row();
            let idx = cell.idx();
            if cell.is_pole() {
                let adj_mean = if j == 0 { p1_mean } else { ps_adj_mean };
                out[idx] = self.metrics.diag_harm[j] * (grid[idx] - adj_mean);
                continue;
            }
            let n_val = if j > 0 {
                if cell.north_is_pole() {
                    p0_mean
                } else {
                    grid[cell.n_idx()]
                }
            } else {
                0.0
            };
            let s_val = if j + 1 < self.nlat {
                if cell.south_is_pole() {
                    ps_mean
                } else {
                    grid[cell.s_idx()]
                }
            } else {
                0.0
            };
            let w_val = grid[cell.w_idx()];
            let e_val = grid[cell.e_idx()];
            out[idx] = self.metrics.diag_harm[j] * grid[idx]
                - self.metrics.gn[j] * n_val
                - self.metrics.gs[j] * s_val
                - self.metrics.gew[j] * (w_val + e_val);
        }
    }

    fn solve_pcg(
        &self,
        ws: &mut SphericalWorkerWorkspace,
        method: FillMethod,
        scale: f64,
        tol: ResolvedTolerance,
        max_iter: u32,
    ) -> GridFillInfo {
        let nm = self.n_missing;
        let SphericalWorkerWorkspace {
            work,
            u_bg,
            diag_m,
            b_scr,
            r_m,
            z_m,
            p_m,
            ap_m,
            p_grid,
            k_buf,
            y_buf,
            ky_buf,
            ssor_buf,
            ..
        } = ws;

        let is_screened = matches!(method, FillMethod::Screened { .. });
        if let FillMethod::Screened { length_scale_rad } = method {
            let inv_l2 = 1.0 / (length_scale_rad * length_scale_rad);
            for (m_id, cell) in self.missing_stencils.iter().enumerate() {
                let j = cell.row();
                let s_j = self.metrics.area[j] * inv_l2;
                b_scr[m_id] = s_j * u_bg[j];
            }
        }

        let eval_op = |grid: &[f64],
                       out_m: &mut [f64],
                       k_buf: &mut [f64],
                       y_buf: &mut [f64],
                       ky_buf: &mut [f64]| {
            match method {
                FillMethod::Harmonic => {
                    self.apply_k_on_cells(grid, &self.missing_stencils, k_buf);
                    for (m_id, &idx) in self.missing_cells.iter().enumerate() {
                        out_m[m_id] = k_buf[idx];
                    }
                }
                FillMethod::Screened { length_scale_rad } => {
                    let inv_l2 = 1.0 / (length_scale_rad * length_scale_rad);
                    self.apply_k_on_cells(grid, &self.missing_stencils, k_buf);
                    for (m_id, cell) in self.missing_stencils.iter().enumerate() {
                        let idx = cell.idx();
                        out_m[m_id] =
                            k_buf[idx] + (self.metrics.area[cell.row()] * inv_l2) * grid[idx];
                    }
                }
                FillMethod::Biharmonic => {
                    self.apply_k_on_cells(grid, &self.active_stencils, k_buf);
                    for cell in &self.active_stencils {
                        let idx = cell.idx();
                        y_buf[idx] = k_buf[idx] / self.metrics.area[cell.row()];
                    }
                    self.apply_k_on_cells(y_buf, &self.missing_stencils, ky_buf);
                    for (m_id, &idx) in self.missing_cells.iter().enumerate() {
                        out_m[m_id] = ky_buf[idx];
                    }
                }
                FillMethod::Blend {
                    alpha,
                    length_scale_rad,
                } => {
                    let w_h = 1.0 - alpha;
                    let w_b = alpha * length_scale_rad * length_scale_rad;
                    self.apply_k_on_cells(grid, &self.active_stencils, k_buf);
                    for cell in &self.active_stencils {
                        let idx = cell.idx();
                        y_buf[idx] = k_buf[idx] / self.metrics.area[cell.row()];
                    }
                    self.apply_k_on_cells(y_buf, &self.missing_stencils, ky_buf);
                    for (m_id, &idx) in self.missing_cells.iter().enumerate() {
                        out_m[m_id] = w_h * k_buf[idx] + w_b * ky_buf[idx];
                    }
                }
            }
        };

        let compute_res = |work: &[f64],
                           r_m: &mut [f64],
                           k_buf: &mut [f64],
                           y_buf: &mut [f64],
                           ky_buf: &mut [f64]|
         -> f64 {
            eval_op(work, r_m, k_buf, y_buf, ky_buf);
            let mut abs_res = 0.0_f64;
            if is_screened {
                for m_id in 0..nm {
                    let r = b_scr[m_id] - r_m[m_id];
                    r_m[m_id] = r;
                    let nr = (r / diag_m[m_id]).abs();
                    if nr > abs_res {
                        abs_res = nr;
                    }
                }
            } else {
                for m_id in 0..nm {
                    let r = -r_m[m_id];
                    r_m[m_id] = r;
                    let nr = (r / diag_m[m_id]).abs();
                    if nr > abs_res {
                        abs_res = nr;
                    }
                }
            }
            abs_res
        };

        let use_ssor = matches!(method, FillMethod::Harmonic | FillMethod::Screened { .. });

        let apply_precond = |r_m: &[f64], z_m: &mut [f64], ssor_buf: &mut [f64]| {
            if !use_ssor {
                for m_id in 0..nm {
                    z_m[m_id] = r_m[m_id] / diag_m[m_id];
                }
                return;
            }
            // Symmetric Gauss-Seidel / SSOR (`omega_ssor = 1.2`) on `(K + S)_MM`.
            let om = 1.2_f64;
            let inv_nlon = 1.0 / (self.nlon as f64);
            let mut p0_mean = 0.0_f64;
            let mut ps_adj_mean = 0.0_f64;

            // Forward sweep (`m_id = 0..nm`, increasing row-major order).
            let mut last_row = usize::MAX;
            for (m_id, cell) in self.missing_stencils.iter().enumerate() {
                let j = cell.row();
                if j != last_row {
                    if self.has_north_pole && j == 1 {
                        let s: f64 = ssor_buf[..self.nlon].iter().sum();
                        p0_mean = s * inv_nlon;
                    }
                    if self.has_south_pole && j == self.nlat - 1 {
                        let off = (self.nlat - 2) * self.nlon;
                        let s: f64 = ssor_buf[off..off + self.nlon].iter().sum();
                        ps_adj_mean = s * inv_nlon;
                    }
                    last_row = j;
                }
                let mut lower_sum = 0.0_f64;
                if cell.is_pole() {
                    if j == self.nlat - 1 {
                        lower_sum += self.metrics.gn[j] * ps_adj_mean;
                    }
                } else {
                    if j > 0 {
                        if cell.north_is_pole() {
                            lower_sum += self.metrics.gn[j] * p0_mean;
                        } else {
                            lower_sum += self.metrics.gn[j] * ssor_buf[cell.n_idx()];
                        }
                    }
                    if !cell.is_first_col() {
                        lower_sum += self.metrics.gew[j] * ssor_buf[cell.w_idx()];
                    }
                    if cell.is_last_col() {
                        lower_sum += self.metrics.gew[j] * ssor_buf[cell.e_idx()];
                    }
                }
                let val = om * (r_m[m_id] + lower_sum) / diag_m[m_id];
                ssor_buf[cell.idx()] = val;
            }

            // Backward sweep (`m_id = nm-1..=0`, decreasing row-major order).
            let mut p1_mean = 0.0_f64;
            let mut ps_mean = 0.0_f64;
            let mut last_row_rev = usize::MAX;
            for (m_id, cell) in self.missing_stencils.iter().enumerate().rev() {
                let j = cell.row();
                if j != last_row_rev {
                    if self.has_south_pole && j == self.nlat - 2 {
                        let off = (self.nlat - 1) * self.nlon;
                        let mut s = 0.0_f64;
                        for k in 0..self.nlon {
                            s += ssor_buf[off + k];
                        }
                        ps_mean = s * inv_nlon;
                    }
                    if self.has_north_pole && j == 0 {
                        let mut s = 0.0_f64;
                        for k in 0..self.nlon {
                            s += ssor_buf[self.nlon + k];
                        }
                        p1_mean = s * inv_nlon;
                    }
                    last_row_rev = j;
                }
                let mut upper_sum = 0.0_f64;
                if cell.is_pole() {
                    if j == 0 {
                        upper_sum += self.metrics.gs[j] * p1_mean;
                    }
                } else {
                    if j + 1 < self.nlat {
                        if cell.south_is_pole() {
                            upper_sum += self.metrics.gs[j] * ps_mean;
                        } else {
                            upper_sum += self.metrics.gs[j] * ssor_buf[cell.s_idx()];
                        }
                    }
                    if !cell.is_last_col() {
                        upper_sum += self.metrics.gew[j] * ssor_buf[cell.e_idx()];
                    }
                    if cell.is_first_col() {
                        upper_sum += self.metrics.gew[j] * ssor_buf[cell.w_idx()];
                    }
                }
                let idx = cell.idx();
                let val = ssor_buf[idx] + om * upper_sum / diag_m[m_id];
                ssor_buf[idx] = val;
                z_m[m_id] = val;
            }
        };

        let tol_target = if tol.is_absolute {
            tol.atol
        } else {
            tol.rtol * scale
        };

        let mut abs_residual = compute_res(work, r_m, k_buf, y_buf, ky_buf);
        if max_iter == 0 {
            return GridFillInfo {
                converged: abs_residual <= tol_target,
                n_iter: 0,
                rel_residual: abs_residual / scale,
                abs_residual,
                est_error: abs_residual,
                gap_radius: self.gap_radius,
                omega_used: 1.0,
                n_missing: nm,
            };
        }
        if abs_residual == 0.0 || abs_residual <= tol_target {
            return GridFillInfo {
                converged: true,
                n_iter: 1,
                rel_residual: abs_residual / scale,
                abs_residual,
                est_error: abs_residual,
                gap_radius: self.gap_radius,
                omega_used: 1.0,
                n_missing: nm,
            };
        }

        apply_precond(r_m, z_m, ssor_buf);
        let mut rz = 0.0_f64;
        for m_id in 0..nm {
            let v = z_m[m_id];
            p_m[m_id] = v;
            p_grid[self.missing_cells[m_id]] = v;
            rz += r_m[m_id] * v;
        }

        let mut iter = 0_u32;
        let mut converged = false;
        let mut du_inf = abs_residual;

        while iter < max_iter {
            iter += 1;
            eval_op(p_grid, ap_m, k_buf, y_buf, ky_buf);

            let mut p_ap = 0.0_f64;
            for m_id in 0..nm {
                p_ap += p_m[m_id] * ap_m[m_id];
            }
            if !p_ap.is_finite() || p_ap <= 1e-300 * rz.abs().max(1.0) {
                abs_residual = compute_res(work, r_m, k_buf, y_buf, ky_buf);
                converged = abs_residual <= tol_target;
                break;
            }

            let alpha_cg = rz / p_ap;
            let mut max_p = 0.0_f64;
            let mut max_nr = 0.0_f64;
            for m_id in 0..nm {
                let pm = p_m[m_id];
                work[self.missing_cells[m_id]] += alpha_cg * pm;
                r_m[m_id] -= alpha_cg * ap_m[m_id];
                let apm = pm.abs();
                if apm > max_p {
                    max_p = apm;
                }
                let nr = (r_m[m_id] / diag_m[m_id]).abs();
                if nr > max_nr {
                    max_nr = nr;
                }
            }
            du_inf = alpha_cg.abs() * max_p;
            abs_residual = max_nr;

            let refreshed = if iter.is_multiple_of(50) || abs_residual <= tol_target {
                abs_residual = compute_res(work, r_m, k_buf, y_buf, ky_buf);
                true
            } else {
                false
            };

            if refreshed && abs_residual <= tol_target {
                converged = true;
                break;
            }

            apply_precond(r_m, z_m, ssor_buf);
            let mut rz_new = 0.0_f64;
            for m_id in 0..nm {
                rz_new += r_m[m_id] * z_m[m_id];
            }
            if !rz_new.is_finite() || rz_new <= 0.0 {
                if !refreshed {
                    abs_residual = compute_res(work, r_m, k_buf, y_buf, ky_buf);
                }
                converged = abs_residual <= tol_target;
                break;
            }
            let beta = rz_new / rz;
            rz = rz_new;
            for m_id in 0..nm {
                let pv = z_m[m_id] + beta * p_m[m_id];
                p_m[m_id] = pv;
                p_grid[self.missing_cells[m_id]] = pv;
            }
        }

        if !converged {
            abs_residual = compute_res(work, r_m, k_buf, y_buf, ky_buf);
            converged = abs_residual <= tol_target;
        }

        GridFillInfo {
            converged,
            n_iter: iter,
            rel_residual: abs_residual / scale,
            abs_residual,
            est_error: abs_residual.max(du_inf),
            gap_radius: self.gap_radius,
            omega_used: 1.0,
            n_missing: nm,
        }
    }
}

/// Legacy backward-compatible spherical Poisson SOR on `(nt, nlat, nlon)` regular or Gaussian grids.
pub fn spherical_poisson_fill_batch<T: GridFillFloat>(
    grids: &mut [T],
    masks: Option<&[i32]>,
    nt: usize,
    nlat: usize,
    nlon: usize,
    colat_rad: &[f64],
    opts: &SphericalOptions,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    let g_opts = opts.to_grid_fill_options();
    let infos = spherical_fill_batch(grids, masks, nt, nlat, nlon, colat_rad, &g_opts)?;
    let numiter = infos.iter().map(|i| i.n_iter).collect();
    let resmax = infos.iter().map(|i| i.abs_residual).collect();
    Ok((numiter, resmax))
}

fn build_mask_for_slice<T: GridFillFloat>(g_slice: &[T], plane: usize) -> Vec<i32> {
    g_slice[..plane]
        .iter()
        .map(|v| i32::from(!v.is_finite()))
        .collect()
}

/// Upgraded spherical-metric grid filling supporting `Harmonic`, `Screened`, `Biharmonic`,
/// `Blend`, dynamic BFS convergence, and automatic plan reuse across shared masks.
pub fn spherical_fill_batch<T: GridFillFloat>(
    grids: &mut [T],
    masks: Option<&[i32]>,
    nt: usize,
    nlat: usize,
    nlon: usize,
    colat_rad: &[f64],
    opts: &GridFillOptions,
) -> Result<Vec<GridFillInfo>, String> {
    opts.method.validate()?;
    if let Some(om) = opts.omega {
        if !om.is_finite() || om <= 0.0 || om >= 2.0 {
            return Err(format!(
                "relaxation parameter omega must lie in (0, 2), got {om}"
            ));
        }
    }
    if nlat < 3 || nlon < 3 {
        return Err(format!(
            "Regular/Gaussian spherical gridfill requires nlat >= 3 and nlon >= 3, got ({nlat}, {nlon})"
        ));
    }
    let plane = nlat * nlon;
    if grids.len() < nt * plane {
        return Err("grids buffer shorter than nt * nlat * nlon".to_string());
    }
    if nt == 0 {
        let pl = vec![nlon; nlat];
        let _ = compute_spherical_ring_metrics(colat_rad, &pl)?;
        return Ok(Vec::new());
    }

    if let Some(m) = masks {
        if m.len() == plane {
            let plan = SphericalGridFillPlan::new(nlat, nlon, colat_rad, m)?;
            return plan.fill_batch(grids, nt, opts);
        }
        if m.len() < nt * plane {
            return Err("masks buffer shorter than nt * nlat * nlon".to_string());
        }
        let first_m = &m[..plane];
        let all_shared = nt == 1 || (1..nt).all(|k| &m[k * plane..(k + 1) * plane] == first_m);
        if all_shared {
            let plan = SphericalGridFillPlan::new(nlat, nlon, colat_rad, first_m)?;
            return plan.fill_batch(grids, nt, opts);
        }

        // Per-slice varying masks.
        let _ = compute_spherical_ring_metrics(colat_rad, &vec![nlon; nlat])?;
        let mut infos = vec![GridFillInfo::empty(); nt];
        if nt >= 2 && nt * plane >= PAR_WORK_THRESHOLD {
            let g_c = DisjointChunksMut::new(&mut grids[..nt * plane], plane);
            let i_c = DisjointChunksMut::new(&mut infos, 1);
            par_try_for_each_index(nt, |k| {
                let plan = SphericalGridFillPlan::new(
                    nlat,
                    nlon,
                    colat_rad,
                    &m[k * plane..(k + 1) * plane],
                )?;
                *i_c.take_one(k) = plan.fill_slice(g_c.take(k), opts)?;
                Ok::<(), String>(())
            })?;
        } else {
            for (k, (g_slice, dst)) in grids[..nt * plane]
                .chunks_mut(plane)
                .zip(infos.iter_mut())
                .enumerate()
            {
                let plan = SphericalGridFillPlan::new(
                    nlat,
                    nlon,
                    colat_rad,
                    &m[k * plane..(k + 1) * plane],
                )?;
                *dst = plan.fill_slice(g_slice, opts)?;
            }
        }
        return Ok(infos);
    }

    // `masks == None`: derive mask from `!v.is_finite()` and detect shared NaN patterns.
    let first_m = build_mask_for_slice(&grids[..plane], plane);
    let mut all_shared = true;
    for k in 1..nt {
        let g_k = &grids[k * plane..(k + 1) * plane];
        for (idx, &v) in g_k.iter().enumerate() {
            if i32::from(!v.is_finite()) != first_m[idx] {
                all_shared = false;
                break;
            }
        }
        if !all_shared {
            break;
        }
    }
    if all_shared {
        let plan = SphericalGridFillPlan::new(nlat, nlon, colat_rad, &first_m)?;
        return plan.fill_batch(grids, nt, opts);
    }

    let mut infos = vec![GridFillInfo::empty(); nt];
    if nt >= 2 && nt * plane >= PAR_WORK_THRESHOLD {
        let g_c = DisjointChunksMut::new(&mut grids[..nt * plane], plane);
        let i_c = DisjointChunksMut::new(&mut infos, 1);
        par_try_for_each_index(nt, |k| {
            let g_slice = g_c.take(k);
            let m_k = build_mask_for_slice(g_slice, plane);
            let plan = SphericalGridFillPlan::new(nlat, nlon, colat_rad, &m_k)?;
            *i_c.take_one(k) = plan.fill_slice(g_slice, opts)?;
            Ok::<(), String>(())
        })?;
    } else {
        for (g_slice, dst) in grids[..nt * plane].chunks_mut(plane).zip(infos.iter_mut()) {
            let m_k = build_mask_for_slice(g_slice, plane);
            let plan = SphericalGridFillPlan::new(nlat, nlon, colat_rad, &m_k)?;
            *dst = plan.fill_slice(g_slice, opts)?;
        }
    }
    Ok(infos)
}

/// Upgraded 3D Cartesian vector wind `(u, v)` fill on spherical regular/Gaussian grids.
///
/// Automatically forms the union mask (`mask_u | mask_v` or `!u.is_finite() | !v.is_finite()`),
/// converts `(u, v)` to 3D Cartesian `(Vx, Vy, Vz)`, fills all three components using
/// [`SphericalGridFillPlan`], and projects back onto `(e_lon, e_lat)`.
#[allow(clippy::too_many_arguments)]
pub fn spherical_fill_uv_batch<T: GridFillFloat>(
    u: &mut [T],
    v: &mut [T],
    masks_u: Option<&[i32]>,
    masks_v: Option<&[i32]>,
    nt: usize,
    nlat: usize,
    nlon: usize,
    colat_rad: &[f64],
    lon_rad: &[f64],
    opts: &GridFillOptions,
) -> Result<Vec<GridFillInfo>, String> {
    opts.method.validate()?;
    if nlat < 3 || nlon < 3 {
        return Err(format!(
            "Regular/Gaussian spherical gridfill requires nlat >= 3 and nlon >= 3, got ({nlat}, {nlon})"
        ));
    }
    if lon_rad.len() != nlon {
        return Err(format!(
            "lon_rad length {} does not match nlon {nlon}",
            lon_rad.len()
        ));
    }
    let plane = nlat * nlon;
    if u.len() < nt * plane || v.len() < nt * plane {
        return Err("u or v buffer shorter than nt * nlat * nlon".to_string());
    }
    if nt == 0 {
        let _ = compute_spherical_ring_metrics(colat_rad, &vec![nlon; nlat])?;
        return Ok(Vec::new());
    }

    let validate_mask = |m_opt: Option<&[i32]>, name: &str| -> Result<(), String> {
        if let Some(m) = m_opt {
            if m.len() != plane && m.len() < nt * plane {
                return Err(format!("{name} buffer shorter than nt * nlat * nlon"));
            }
        }
        Ok(())
    };
    validate_mask(masks_u, "masks_u")?;
    validate_mask(masks_v, "masks_v")?;

    let union_slice_mask = |u_k: &[T], v_k: &[T], k: usize| -> Vec<i32> {
        let mu_k = masks_u.map(|m| {
            if m.len() == plane {
                m
            } else {
                &m[k * plane..(k + 1) * plane]
            }
        });
        let mv_k = masks_v.map(|m| {
            if m.len() == plane {
                m
            } else {
                &m[k * plane..(k + 1) * plane]
            }
        });
        let mut out = vec![0_i32; plane];
        for idx in 0..plane {
            let bu = match mu_k {
                Some(m) => m[idx] != 0,
                None => !u_k[idx].is_finite(),
            };
            let bv = match mv_k {
                Some(m) => m[idx] != 0,
                None => !v_k[idx].is_finite(),
            };
            out[idx] = i32::from(bu || bv);
        }
        out
    };

    let first_m = union_slice_mask(&u[..plane], &v[..plane], 0);
    let mut all_shared = true;
    for k in 1..nt {
        if union_slice_mask(
            &u[k * plane..(k + 1) * plane],
            &v[k * plane..(k + 1) * plane],
            k,
        ) != first_m
        {
            all_shared = false;
            break;
        }
    }
    if all_shared {
        let plan = SphericalGridFillPlan::new(nlat, nlon, colat_rad, &first_m)?;
        return plan.fill_uv_batch(u, v, lon_rad, nt, opts);
    }

    let mut infos = Vec::with_capacity(nt);
    for (k, (u_k, v_k)) in u[..nt * plane]
        .chunks_mut(plane)
        .zip(v[..nt * plane].chunks_mut(plane))
        .enumerate()
    {
        let m_k = union_slice_mask(u_k, v_k, k);
        let plan = SphericalGridFillPlan::new(nlat, nlon, colat_rad, &m_k)?;
        let res = plan.fill_uv_batch(u_k, v_k, lon_rad, 1, opts)?;
        infos.push(res[0]);
    }
    Ok(infos)
}
