//! Spherical-metric conservative solver and reusable [`ReducedGridFillPlan`]
//! on packed ECMWF-style reduced Gaussian grids (`pl[j]`, e.g. `O80`–`O1280`, `N320`).

use crate::parallel::{par_try_for_each_index, par_try_for_each_init, DisjointChunksMut};

use crate::convergence::{
    angular_pair_indices, compute_field_scale, compute_gap_radius_reduced, optimal_sor_omega,
    resolve_max_iter, resolve_tolerance, ResolvedTolerance, YoungEstimator,
};
use crate::spherical::SphericalOptions;
use crate::{
    cartesian_to_uv, compute_spherical_ring_metrics, compute_zonal_background_reduced,
    global_valid_mean, initialize_ring_values, uv_to_cartesian, FillMethod, GridFillFloat,
    GridFillInfo, GridFillOptions, InitMode, SphericalRingMetrics, PAR_WORK_THRESHOLD,
};

/// Precompiled neighbor indices & normalized spherical weights for one missing reduced-grid point.
#[derive(Clone, Copy)]
struct ReducedNode {
    idx: usize,
    row: usize,
    w_idx: usize,
    e_idx: usize,
    n0: usize,
    n1: usize,
    s0: usize,
    s1: usize,
    wew: f64,
    wn0: f64,
    wn1: f64,
    ws0: f64,
    ws1: f64,
}

/// Physical Laplacian stencil at one active cell `q in M union B_1`.
#[derive(Clone, Copy)]
struct ActiveLapStencil {
    idx: usize,
    area: f64,
    diag_c: f64,
    nbr_idx: [usize; 6],
    nbr_c: [f64; 6],
    n_nbr: usize,
}

struct ReducedWorkerWorkspace {
    work: Vec<f64>,
    u_bg: Vec<f64>,
    seg_s: Vec<usize>,
    seg_s_val: Vec<f64>,
    seg_e: Vec<usize>,
    seg_e_val: Vec<f64>,
    diag_m: Vec<f64>,
    b_scr: Vec<f64>,
    s_diag: Vec<f64>,
    aw_buf: Vec<f64>,
    ksym_tmp: Vec<f64>,
    p_grid: Vec<f64>,
    r_m: Vec<f64>,
    z_m: Vec<f64>,
    p_m: Vec<f64>,
    ap_m: Vec<f64>,
}

impl ReducedWorkerWorkspace {
    fn new(plan: &ReducedGridFillPlan, opts: &GridFillOptions) -> Self {
        let is_screened = matches!(opts.method, FillMethod::Screened { .. });
        let u_bg = if is_screened {
            vec![0.0_f64; plan.nlat]
        } else {
            Vec::new()
        };

        if plan.uses_sor(opts) {
            return Self {
                work: vec![0.0_f64; plan.npoints],
                u_bg,
                seg_s: Vec::new(),
                seg_s_val: Vec::new(),
                seg_e: Vec::new(),
                seg_e_val: Vec::new(),
                diag_m: Vec::new(),
                b_scr: Vec::new(),
                s_diag: Vec::new(),
                aw_buf: Vec::new(),
                ksym_tmp: Vec::new(),
                p_grid: Vec::new(),
                r_m: Vec::new(),
                z_m: Vec::new(),
                p_m: Vec::new(),
                ap_m: Vec::new(),
            };
        }

        let nm = plan.n_missing;
        let mut diag_m = vec![0.0_f64; nm];
        let mut s_diag = if is_screened {
            vec![0.0_f64; nm]
        } else {
            Vec::new()
        };

        match opts.method {
            FillMethod::Harmonic => {
                diag_m.copy_from_slice(&plan.ksym_diag);
            }
            FillMethod::Screened { length_scale_rad } => {
                let inv_l2 = 1.0 / (length_scale_rad * length_scale_rad);
                for m_id in 0..nm {
                    let row = plan.nodes[m_id].row;
                    let s_j = plan.area_full[row] * inv_l2;
                    s_diag[m_id] = s_j;
                    diag_m[m_id] = (plan.ksym_diag[m_id] + s_j).max(1e-30);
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
                for m_id in 0..nm {
                    diag_m[m_id] =
                        (w_h * plan.ksym_diag[m_id] + w_b * plan.diag_bih[m_id]).max(1e-30);
                }
            }
        }

        let needs_aw = matches!(
            opts.method,
            FillMethod::Biharmonic | FillMethod::Blend { .. }
        );
        let needs_ksym_tmp = matches!(opts.method, FillMethod::Blend { .. });

        Self {
            work: vec![0.0_f64; plan.npoints],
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
            s_diag,
            aw_buf: if needs_aw {
                vec![0.0_f64; plan.active_stencils.len()]
            } else {
                Vec::new()
            },
            ksym_tmp: if needs_ksym_tmp {
                vec![0.0_f64; nm]
            } else {
                Vec::new()
            },
            p_grid: vec![0.0_f64; plan.npoints],
            r_m: vec![0.0_f64; nm],
            z_m: vec![0.0_f64; nm],
            p_m: vec![0.0_f64; nm],
            ap_m: vec![0.0_f64; nm],
        }
    }
}

/// Reusable precomputed solver plan for a packed reduced Gaussian grid `(pl, colat_rad, mask)`.
///
/// Precomputes `ReducedNode` neighbor connectivity, BFS gap radius `D_max`, greedy multi-color
/// SOR schedule, symmetric M-matrix graph Laplacian `K_sym` (for `Harmonic`/`Screened` PCG and
/// `Blend`), and exact matrix-free variational `L^T A L` stencils (for `Biharmonic` and `Blend`).
pub struct ReducedGridFillPlan {
    nlat: usize,
    npoints: usize,
    pl: Vec<usize>,
    offsets: Vec<usize>,
    colat_rad: Vec<f64>,
    mask: Vec<i32>,
    metrics: SphericalRingMetrics,
    area_full: Vec<f64>,
    gap_radius: u32,
    n_missing: usize,
    missing_cells: Vec<usize>,
    cell_to_missing: Vec<usize>,
    nodes: Vec<ReducedNode>,
    // Greedy graph-colored buckets of `ReducedNode` (typically <= 4-6 buckets, conflict-free within each).
    color_buckets: Vec<Vec<ReducedNode>>,
    // Symmetric M-matrix CSR over `0..n_missing` for `K_sym`:
    // `ksym_diag[m]` = sum of all incident weights (to masked + valid neighbors).
    // `ksym_row_ptr`..`ksym_col` stores `(nbr_grid_idx, weight)` for every neighbor (masked or valid).
    ksym_diag: Vec<f64>,
    ksym_row_ptr: Vec<usize>,
    ksym_nbr_idx: Vec<usize>,
    ksym_nbr_w: Vec<f64>,
    // Active cells `M union B_1` for `L^T A L`.
    active_stencils: Vec<ActiveLapStencil>,
    diag_bih: Vec<f64>,
}

fn build_reduced_node(
    j: usize,
    i: usize,
    pl: &[usize],
    offsets: &[usize],
    metrics: &SphericalRingMetrics,
) -> ReducedNode {
    let nlat = pl.len();
    let row_nlon = pl[j];
    let off = offsets[j];
    let idx = off + i;

    if metrics.is_pole[j] {
        let adj_j = if j == 0 { 1 } else { nlat - 2 };
        let (n0, n1, alpha) = angular_pair_indices(i, row_nlon, pl[adj_j], offsets[adj_j]);
        return ReducedNode {
            idx,
            row: j,
            w_idx: idx,
            e_idx: idx,
            n0,
            n1,
            s0: idx,
            s1: idx,
            wew: 0.0,
            wn0: 1.0 - alpha,
            wn1: alpha,
            ws0: 0.0,
            ws1: 0.0,
        };
    }

    let w_i = if i == 0 { row_nlon - 1 } else { i - 1 };
    let e_i = if i + 1 == row_nlon { 0 } else { i + 1 };
    let (n0, n1, wn0, wn1) = if j > 0 {
        let (a0, a1, alpha) = angular_pair_indices(i, row_nlon, pl[j - 1], offsets[j - 1]);
        (a0, a1, metrics.cn[j] * (1.0 - alpha), metrics.cn[j] * alpha)
    } else {
        (idx, idx, 0.0, 0.0)
    };
    let (s0, s1, ws0, ws1) = if j + 1 < nlat {
        let (b0, b1, beta) = angular_pair_indices(i, row_nlon, pl[j + 1], offsets[j + 1]);
        (b0, b1, metrics.cs[j] * (1.0 - beta), metrics.cs[j] * beta)
    } else {
        (idx, idx, 0.0, 0.0)
    };

    ReducedNode {
        idx,
        row: j,
        w_idx: off + w_i,
        e_idx: off + e_i,
        n0,
        n1,
        s0,
        s1,
        wew: metrics.cew[j],
        wn0,
        wn1,
        ws0,
        ws1,
    }
}

impl ReducedGridFillPlan {
    /// Build a reusable solver plan for packed reduced Gaussian grid `(pl, colat_rad, mask)`.
    pub fn new(pl: &[usize], colat_rad: &[f64], mask: &[i32]) -> Result<Self, String> {
        let nlat = pl.len();
        if nlat < 3 {
            return Err("Reduced Gaussian gridfill requires nlat >= 3".to_string());
        }
        let metrics = compute_spherical_ring_metrics(colat_rad, pl)?;

        let mut offsets = Vec::with_capacity(nlat + 1);
        offsets.push(0usize);
        let mut npoints = 0usize;
        for &p in pl {
            npoints += p;
            offsets.push(npoints);
        }
        if mask.len() < npoints {
            return Err(format!(
                "mask length {} is shorter than sum(pl) ({npoints})",
                mask.len()
            ));
        }
        let norm_mask: Vec<i32> = mask[..npoints].iter().map(|&m| i32::from(m != 0)).collect();
        let gap_radius = compute_gap_radius_reduced(&norm_mask, pl);

        let mut area_full = Vec::with_capacity(nlat);
        let mut k_scale = Vec::with_capacity(nlat);
        for j in 0..nlat {
            let dlam = 2.0 * std::f64::consts::PI / (pl[j] as f64);
            area_full.push((metrics.area[j] * dlam).max(1e-18));
            k_scale.push(metrics.diag_harm[j] * dlam);
        }

        let n_missing = norm_mask.iter().filter(|&&m| m != 0).count();
        let mut missing_cells = Vec::with_capacity(n_missing);
        let mut cell_to_missing = vec![usize::MAX; npoints];
        let mut nodes = Vec::with_capacity(n_missing);
        for j in 0..nlat {
            let row_nlon = pl[j];
            let off = offsets[j];
            for i in 0..row_nlon {
                let idx = off + i;
                if norm_mask[idx] == 0 {
                    continue;
                }
                let m_id = missing_cells.len();
                missing_cells.push(idx);
                cell_to_missing[idx] = m_id;
                nodes.push(build_reduced_node(j, i, pl, &offsets, &metrics));
            }
        }

        // Build undirected adjacency among masked nodes for greedy graph coloring,
        // and build symmetric M-matrix `K_sym` weights for all masked nodes using flat buffers.
        let mut sor_edges: Vec<(usize, usize)> = Vec::with_capacity(n_missing.saturating_mul(6));
        let mut sym_raw: Vec<(usize, usize, f64)> =
            Vec::with_capacity(n_missing.saturating_mul(12));
        let mut ring_of = vec![0usize; npoints];
        for j in 0..nlat {
            ring_of[offsets[j]..offsets[j + 1]].fill(j);
        }

        let mut add_half_edge = |u_m: usize, v_idx: usize, w_uv: f64| {
            if w_uv <= 0.0 || v_idx == missing_cells[u_m] {
                return;
            }
            sym_raw.push((u_m, v_idx, 0.5 * w_uv));
            let v_m = cell_to_missing[v_idx];
            if v_m < n_missing {
                sor_edges.push((u_m, v_m));
                sym_raw.push((v_m, missing_cells[u_m], 0.5 * w_uv));
            }
        };

        for (u_m, node) in nodes.iter().enumerate() {
            let ks = k_scale[node.row];
            if node.wew > 0.0 {
                add_half_edge(u_m, node.w_idx, ks * node.wew);
                add_half_edge(u_m, node.e_idx, ks * node.wew);
            }
            if node.wn0 > 0.0 {
                add_half_edge(u_m, node.n0, ks * node.wn0);
            }
            if node.wn1 > 0.0 {
                add_half_edge(u_m, node.n1, ks * node.wn1);
            }
            if node.ws0 > 0.0 {
                add_half_edge(u_m, node.s0, ks * node.ws0);
            }
            if node.ws1 > 0.0 {
                add_half_edge(u_m, node.s1, ks * node.ws1);
            }
        }

        // Add reverse contributions from valid boundary cells `q in B_1` into `sym_raw` so
        // `K_sym` has identical symmetric weights `0.5 * (K_{pq} + K_{qp})` at `M-V` boundaries too.
        let mut is_active = vec![false; npoints];
        for &idx in &missing_cells {
            is_active[idx] = true;
        }
        for node in &nodes {
            for &nbr in &[node.w_idx, node.e_idx, node.n0, node.n1, node.s0, node.s1] {
                is_active[nbr] = true;
            }
        }
        // Scan only the boundary halo around `missing_cells` for valid cells `q` whose forward
        // stencil touches any `p in M`, invoking `build_reduced_node` at most once per candidate.
        if n_missing > 0 {
            let mut visited_halo = vec![false; npoints];
            let mut visit_valid_candidate = |j_q: usize, i_q: usize| {
                let q_idx = offsets[j_q] + i_q;
                if norm_mask[q_idx] != 0 || visited_halo[q_idx] {
                    return;
                }
                visited_halo[q_idx] = true;
                let q_node = build_reduced_node(j_q, i_q, pl, &offsets, &metrics);
                let ks_q = k_scale[j_q];
                let pairs = [
                    (q_node.w_idx, ks_q * q_node.wew),
                    (q_node.e_idx, ks_q * q_node.wew),
                    (q_node.n0, ks_q * q_node.wn0),
                    (q_node.n1, ks_q * q_node.wn1),
                    (q_node.s0, ks_q * q_node.ws0),
                    (q_node.s1, ks_q * q_node.ws1),
                ];
                for &(p_idx, w_qp) in &pairs {
                    if w_qp > 0.0 && p_idx != q_idx {
                        let p_m = cell_to_missing[p_idx];
                        if p_m < n_missing {
                            is_active[q_idx] = true;
                            sym_raw.push((p_m, q_idx, 0.5 * w_qp));
                        }
                    }
                }
            };

            for node in &nodes {
                let j = node.row;
                let n_cur = pl[j];
                let i = node.idx - offsets[j];
                if !metrics.is_pole[j] {
                    let w_i = if i == 0 { n_cur - 1 } else { i - 1 };
                    let e_i = if i + 1 == n_cur { 0 } else { i + 1 };
                    visit_valid_candidate(j, w_i);
                    visit_valid_candidate(j, e_i);
                }
                for j_adj in [j.checked_sub(1), (j + 1 < nlat).then_some(j + 1)]
                    .into_iter()
                    .flatten()
                {
                    let n_adj = pl[j_adj];
                    let delta = (n_adj.div_ceil(n_cur) + 1) as isize;
                    if (2 * delta + 1) as usize >= n_adj {
                        for k in 0..n_adj {
                            visit_valid_candidate(j_adj, k);
                        }
                    } else {
                        let k_center = ((i * n_adj) / n_cur) as isize;
                        for d in -delta..=delta {
                            let k = (k_center + d).rem_euclid(n_adj as isize) as usize;
                            visit_valid_candidate(j_adj, k);
                        }
                    }
                }
            }
        }

        // Two-pass counting sort to build flat CSR `(sor_row_ptr, sor_col)` for graph coloring.
        let mut sor_deg = vec![0usize; n_missing];
        for &(u, v) in &sor_edges {
            sor_deg[u] += 1;
            sor_deg[v] += 1;
        }
        let mut sor_row_ptr = Vec::with_capacity(n_missing + 1);
        sor_row_ptr.push(0usize);
        let mut sor_total = 0usize;
        for &d in &sor_deg {
            sor_total += d;
            sor_row_ptr.push(sor_total);
        }
        sor_deg.copy_from_slice(&sor_row_ptr[..n_missing]);
        let mut sor_col = vec![0usize; sor_total];
        for &(u, v) in &sor_edges {
            let pu = sor_deg[u];
            sor_col[pu] = v;
            sor_deg[u] = pu + 1;
            let pv = sor_deg[v];
            sor_col[pv] = u;
            sor_deg[v] = pv + 1;
        }
        drop(sor_edges);
        drop(sor_deg);

        // Greedy graph coloring over flat `(sor_row_ptr, sor_col)`.
        let mut colors = vec![usize::MAX; n_missing];
        let mut max_color = 0usize;
        let mut used = Vec::with_capacity(16);
        for u in 0..n_missing {
            used.clear();
            for &v in &sor_col[sor_row_ptr[u]..sor_row_ptr[u + 1]] {
                if colors[v] != usize::MAX {
                    used.push(colors[v]);
                }
            }
            let mut c = 0usize;
            while used.contains(&c) {
                c += 1;
            }
            colors[u] = c;
            if c > max_color {
                max_color = c;
            }
        }
        drop(sor_row_ptr);
        drop(sor_col);
        let n_colors = if n_missing == 0 { 0 } else { max_color + 1 };
        let mut color_counts = vec![0usize; n_colors];
        for &c in &colors {
            color_counts[c] += 1;
        }
        let mut color_buckets: Vec<Vec<ReducedNode>> = color_counts
            .iter()
            .map(|&cnt| Vec::with_capacity(cnt))
            .collect();
        for (u, &c) in colors.iter().enumerate() {
            color_buckets[c].push(nodes[u]);
        }

        // Two-pass counting sort to group `sym_raw` by row, then sort each row in place and
        // merge duplicate neighbor indices directly into `K_sym` CSR arrays.
        let mut sym_deg = vec![0usize; n_missing];
        for &(m_id, _, _) in &sym_raw {
            sym_deg[m_id] += 1;
        }
        let mut sym_row_ptr = Vec::with_capacity(n_missing + 1);
        sym_row_ptr.push(0usize);
        let mut sym_total = 0usize;
        for &d in &sym_deg {
            sym_total += d;
            sym_row_ptr.push(sym_total);
        }
        sym_deg.copy_from_slice(&sym_row_ptr[..n_missing]);
        let mut sym_flat = vec![(0usize, 0.0_f64); sym_total];
        for &(m_id, nbr_idx, w) in &sym_raw {
            let pos = sym_deg[m_id];
            sym_flat[pos] = (nbr_idx, w);
            sym_deg[m_id] = pos + 1;
        }
        drop(sym_raw);
        drop(sym_deg);

        let mut ksym_diag = vec![0.0_f64; n_missing];
        let mut ksym_row_ptr = Vec::with_capacity(n_missing + 1);
        let mut ksym_nbr_idx = Vec::with_capacity(sym_total);
        let mut ksym_nbr_w = Vec::with_capacity(sym_total);
        ksym_row_ptr.push(0usize);
        for m_id in 0..n_missing {
            let row = &mut sym_flat[sym_row_ptr[m_id]..sym_row_ptr[m_id + 1]];
            row.sort_unstable_by_key(|&(idx, _)| idx);
            let mut diag = 0.0_f64;
            let mut k = 0usize;
            while k < row.len() {
                let nbr_idx = row[k].0;
                let mut w_sum = row[k].1;
                k += 1;
                while k < row.len() && row[k].0 == nbr_idx {
                    w_sum += row[k].1;
                    k += 1;
                }
                diag += w_sum;
                ksym_nbr_idx.push(nbr_idx);
                ksym_nbr_w.push(w_sum);
            }
            ksym_diag[m_id] = diag.max(1e-30);
            ksym_row_ptr.push(ksym_nbr_idx.len());
        }

        // Build `active_stencils` for `L_red^T A L_red` and compute exact `diag_bih`.
        let n_active = is_active.iter().filter(|&&f| f).count();
        let mut active_stencils = Vec::with_capacity(n_active);
        let mut diag_bih = vec![0.0_f64; n_missing];
        for (q_idx, &flag) in is_active.iter().enumerate() {
            if !flag {
                continue;
            }
            let j = ring_of[q_idx];
            let i = q_idx - offsets[j];
            let q_node = build_reduced_node(j, i, pl, &offsets, &metrics);
            let d_phys = metrics.diag_harm[j] / metrics.area[j];
            let area_q = area_full[j];

            let mut nbr_idx = [0usize; 6];
            let mut nbr_c = [0.0_f64; 6];
            let mut n_nbr = 0usize;

            let raw = [
                (q_node.w_idx, d_phys * q_node.wew),
                (q_node.e_idx, d_phys * q_node.wew),
                (q_node.n0, d_phys * q_node.wn0),
                (q_node.n1, d_phys * q_node.wn1),
                (q_node.s0, d_phys * q_node.ws0),
                (q_node.s1, d_phys * q_node.ws1),
            ];
            for &(r_idx, c_qr) in &raw {
                if c_qr > 0.0 && r_idx != q_idx {
                    // Merge duplicate index if e.g. n0 == n1 or w == e.
                    let mut merged = false;
                    for k in 0..n_nbr {
                        if nbr_idx[k] == r_idx {
                            nbr_c[k] += c_qr;
                            merged = true;
                            break;
                        }
                    }
                    if !merged {
                        nbr_idx[n_nbr] = r_idx;
                        nbr_c[n_nbr] = c_qr;
                        n_nbr += 1;
                    }
                }
            }

            if cell_to_missing[q_idx] < n_missing {
                let m_q = cell_to_missing[q_idx];
                diag_bih[m_q] += area_q * d_phys * d_phys;
            }
            for k in 0..n_nbr {
                let r_m = cell_to_missing[nbr_idx[k]];
                if r_m < n_missing {
                    diag_bih[r_m] += area_q * nbr_c[k] * nbr_c[k];
                }
            }

            active_stencils.push(ActiveLapStencil {
                idx: q_idx,
                area: area_q,
                diag_c: d_phys,
                nbr_idx,
                nbr_c,
                n_nbr,
            });
        }
        for d in &mut diag_bih {
            *d = (*d).max(1e-30);
        }

        Ok(Self {
            nlat,
            npoints,
            pl: pl.to_vec(),
            offsets,
            colat_rad: colat_rad.to_vec(),
            mask: norm_mask,
            metrics,
            area_full,
            gap_radius,
            n_missing,
            missing_cells,
            cell_to_missing,
            nodes,
            color_buckets,
            ksym_diag,
            ksym_row_ptr,
            ksym_nbr_idx,
            ksym_nbr_w,
            active_stencils,
            diag_bih,
        })
    }

    /// Number of latitude rings.
    pub fn nlat(&self) -> usize {
        self.nlat
    }

    /// Total number of packed grid points `sum(pl)`.
    pub fn npoints(&self) -> usize {
        self.npoints
    }

    /// Longitudes per latitude ring (`pl`).
    pub fn pl(&self) -> &[usize] {
        &self.pl
    }

    /// Colatitudes in radians.
    pub fn colat_rad(&self) -> &[f64] {
        &self.colat_rad
    }

    /// Normalized 0/1 mask (`sum(pl)`).
    pub fn mask(&self) -> &[i32] {
        &self.mask
    }

    /// Precomputed BFS gap radius `D_max`.
    pub fn gap_radius(&self) -> u32 {
        self.gap_radius
    }

    /// Number of masked points in this plan.
    pub fn n_missing(&self) -> usize {
        self.n_missing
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
        ) && (opts.omega.is_some() || self.gap_radius <= 12)
    }

    fn fill_slice_with_workspace<T: GridFillFloat>(
        &self,
        g_slice: &mut [T],
        opts: &GridFillOptions,
        ws: &mut ReducedWorkerWorkspace,
    ) -> Result<GridFillInfo, String> {
        for (dst, &src) in ws.work.iter_mut().zip(g_slice[..self.npoints].iter()) {
            *dst = src.to_f64();
        }
        let info = self.solve_work_slice(ws, opts)?;
        for &idx in &self.missing_cells {
            g_slice[idx] = T::from_f64(ws.work[idx]);
        }
        Ok(info)
    }

    /// Fill a single packed `(sum(pl),)` reduced Gaussian slice in-place.
    pub fn fill_slice<T: GridFillFloat>(
        &self,
        grid: &mut [T],
        opts: &GridFillOptions,
    ) -> Result<GridFillInfo, String> {
        self.validate_options(opts)?;
        if grid.len() < self.npoints {
            return Err("grid buffer shorter than sum(pl)".to_string());
        }
        if self.n_missing == 0 {
            return Ok(GridFillInfo::empty());
        }
        let mut ws = ReducedWorkerWorkspace::new(self, opts);
        self.fill_slice_with_workspace(grid, opts, &mut ws)
    }

    /// Fill a C-order `(nt, sum(pl))` batch sharing this plan's mask in parallel.
    pub fn fill_batch<T: GridFillFloat>(
        &self,
        grids: &mut [T],
        nt: usize,
        opts: &GridFillOptions,
    ) -> Result<Vec<GridFillInfo>, String> {
        self.validate_options(opts)?;
        if grids.len() < nt * self.npoints {
            return Err("grids buffer shorter than nt * sum(pl)".to_string());
        }
        if nt == 0 {
            return Ok(Vec::new());
        }
        if self.n_missing == 0 {
            return Ok(vec![GridFillInfo::empty(); nt]);
        }

        let mut infos = vec![GridFillInfo::empty(); nt];
        if nt >= 2 && nt * self.npoints >= PAR_WORK_THRESHOLD {
            let g_c = DisjointChunksMut::new(&mut grids[..nt * self.npoints], self.npoints);
            let i_c = DisjointChunksMut::new(&mut infos, 1);
            par_try_for_each_init(
                nt,
                || ReducedWorkerWorkspace::new(self, opts),
                |ws, k| -> Result<(), String> {
                    let g_slice = g_c.take(k);
                    let dst = i_c.take_one(k);
                    *dst = self.fill_slice_with_workspace(g_slice, opts, ws)?;
                    Ok(())
                },
            )?;
        } else {
            let mut ws = ReducedWorkerWorkspace::new(self, opts);
            for (g_slice, dst) in grids[..nt * self.npoints]
                .chunks_mut(self.npoints)
                .zip(infos.iter_mut())
            {
                *dst = self.fill_slice_with_workspace(g_slice, opts, &mut ws)?;
            }
        }

        Ok(infos)
    }

    /// Fill a C-order `(nt, sum(pl))` vector wind batch `(u, v)` using 3D Cartesian
    /// `(Vx, Vy, Vz)` embedding followed by tangent projection back onto `(e_lon, e_lat)`.
    ///
    /// If `lon_rad` is `None`, longitudes are computed as `2 * pi * i / pl[j]` on each ring `j`.
    pub fn fill_uv_batch<T: GridFillFloat>(
        &self,
        u: &mut [T],
        v: &mut [T],
        lon_rad: Option<&[f64]>,
        nt: usize,
        opts: &GridFillOptions,
    ) -> Result<Vec<GridFillInfo>, String> {
        self.validate_options(opts)?;
        if let Some(lons) = lon_rad {
            if lons.len() != self.npoints {
                return Err(format!(
                    "lon_rad length {} does not match sum(pl) {}",
                    lons.len(),
                    self.npoints
                ));
            }
        }
        if u.len() < nt * self.npoints || v.len() < nt * self.npoints {
            return Err("u or v buffer shorter than nt * sum(pl)".to_string());
        }
        if nt == 0 {
            return Ok(Vec::new());
        }
        if self.n_missing == 0 {
            return Ok(vec![GridFillInfo::empty(); nt]);
        }

        let mut sin_theta_pt = Vec::with_capacity(self.npoints);
        let mut cos_theta_pt = Vec::with_capacity(self.npoints);
        let mut sin_lon_pt = Vec::with_capacity(self.npoints);
        let mut cos_lon_pt = Vec::with_capacity(self.npoints);

        for j in 0..self.nlat {
            let st = self.colat_rad[j].sin();
            let ct = self.colat_rad[j].cos();
            let p = self.pl[j];
            let off = self.offsets[j];
            for i in 0..p {
                let lam = match lon_rad {
                    Some(lons) => lons[off + i],
                    None => 2.0 * std::f64::consts::PI * (i as f64) / (p as f64),
                };
                sin_theta_pt.push(st);
                cos_theta_pt.push(ct);
                sin_lon_pt.push(lam.sin());
                cos_lon_pt.push(lam.cos());
            }
        }

        let mut cart = vec![0.0_f64; 3 * nt * self.npoints];
        for k in 0..nt {
            let u_k = &u[k * self.npoints..(k + 1) * self.npoints];
            let v_k = &v[k * self.npoints..(k + 1) * self.npoints];
            let base = 3 * k * self.npoints;
            let (vx_slice, rest) = cart[base..base + 3 * self.npoints].split_at_mut(self.npoints);
            let (vy_slice, vz_slice) = rest.split_at_mut(self.npoints);

            for idx in 0..self.npoints {
                if self.mask[idx] == 0 {
                    let (vx, vy, vz) = uv_to_cartesian(
                        u_k[idx].to_f64(),
                        v_k[idx].to_f64(),
                        sin_theta_pt[idx],
                        cos_theta_pt[idx],
                        sin_lon_pt[idx],
                        cos_lon_pt[idx],
                    );
                    vx_slice[idx] = vx;
                    vy_slice[idx] = vy;
                    vz_slice[idx] = vz;
                }
            }
        }

        let comp_infos = self.fill_batch(&mut cart, 3 * nt, opts)?;

        let mut infos = Vec::with_capacity(nt);
        for k in 0..nt {
            let u_k = &mut u[k * self.npoints..(k + 1) * self.npoints];
            let v_k = &mut v[k * self.npoints..(k + 1) * self.npoints];
            let base = 3 * k * self.npoints;
            let vx_slice = &cart[base..base + self.npoints];
            let vy_slice = &cart[base + self.npoints..base + 2 * self.npoints];
            let vz_slice = &cart[base + 2 * self.npoints..base + 3 * self.npoints];

            for &idx in &self.missing_cells {
                let (uu, vv) = cartesian_to_uv(
                    vx_slice[idx],
                    vy_slice[idx],
                    vz_slice[idx],
                    sin_theta_pt[idx],
                    cos_theta_pt[idx],
                    sin_lon_pt[idx],
                    cos_lon_pt[idx],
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

    fn initialize_work(&self, ws: &mut ReducedWorkerWorkspace, init_mode: InitMode) -> f64 {
        let global_mean = global_valid_mean(&ws.work, &self.mask);
        let fallback = match init_mode {
            InitMode::Constant(v) => v,
            InitMode::GlobalMean | InitMode::ZonalMean | InitMode::ZonalLinear => global_mean,
        };
        for j in 0..self.nlat {
            let s = self.offsets[j];
            let e = self.offsets[j + 1];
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
        ws: &mut ReducedWorkerWorkspace,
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
            compute_zonal_background_reduced(
                &ws.work,
                &self.mask,
                &self.offsets,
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
            Ok(self.solve_multicolor_sor(&mut ws.work, omega, inv_l2, u_bg, scale, tol, max_iter))
        } else {
            let max_iter =
                resolve_max_iter(opts.max_iter, opts.method, self.gap_radius, tol.rtol, true);
            Ok(self.solve_pcg(ws, opts.method, scale, tol, max_iter))
        }
    }

    #[inline]
    fn node_target(
        &self,
        node: &ReducedNode,
        work: &[f64],
        inv_l2: f64,
        u_bg: Option<&[f64]>,
    ) -> f64 {
        let base_target = node.wew * (work[node.w_idx] + work[node.e_idx])
            + node.wn0 * work[node.n0]
            + node.wn1 * work[node.n1]
            + node.ws0 * work[node.s0]
            + node.ws1 * work[node.s1];
        if inv_l2 <= 0.0 {
            return base_target;
        }
        let j = node.row;
        let d_h = self.metrics.diag_harm[j];
        let s_j = self.metrics.area[j] * inv_l2;
        let bg = u_bg.map_or(0.0, |b| b[j]);
        (d_h * base_target + s_j * bg) / (d_h + s_j)
    }

    fn compute_sor_residual(&self, work: &[f64], inv_l2: f64, u_bg: Option<&[f64]>) -> f64 {
        let mut max_res = 0.0_f64;
        for node in &self.nodes {
            let target = self.node_target(node, work, inv_l2, u_bg);
            let r = (target - work[node.idx]).abs();
            if r > max_res {
                max_res = r;
            }
        }
        max_res
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_multicolor_sor(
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

        while iter < max_iter {
            iter += 1;
            let mut du_inf = 0.0_f64;
            let mut du_sq = 0.0_f64;

            for bucket in &self.color_buckets {
                for node in bucket {
                    let target = self.node_target(node, work, inv_l2, u_bg);
                    let cur = work[node.idx];
                    let du = (target - cur) * omega;
                    work[node.idx] = cur + du;
                    let adu = du.abs();
                    if adu > du_inf {
                        du_inf = adu;
                    }
                    du_sq += du * du;
                }
            }

            est_error = young.update(iter, du_inf, du_sq.sqrt());
            if est_error <= tol_target || du_inf == 0.0 {
                abs_residual = self.compute_sor_residual(work, inv_l2, u_bg);
                if abs_residual <= tol_target && est_error <= tol_target {
                    converged = true;
                    break;
                }
            }
        }

        if !converged {
            abs_residual = self.compute_sor_residual(work, inv_l2, u_bg);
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

    fn apply_ksym(&self, grid: &[f64], out_m: &mut [f64]) {
        for m_id in 0..self.n_missing {
            let u_i = grid[self.missing_cells[m_id]];
            let mut acc = self.ksym_diag[m_id] * u_i;
            let s = self.ksym_row_ptr[m_id];
            let e = self.ksym_row_ptr[m_id + 1];
            for k in s..e {
                acc -= self.ksym_nbr_w[k] * grid[self.ksym_nbr_idx[k]];
            }
            out_m[m_id] = acc;
        }
    }

    fn apply_bih(&self, grid: &[f64], aw_buf: &mut [f64], out_m: &mut [f64]) {
        out_m.fill(0.0);
        for (a_idx, st) in self.active_stencils.iter().enumerate() {
            let mut lap = -st.diag_c * grid[st.idx];
            for k in 0..st.n_nbr {
                lap += st.nbr_c[k] * grid[st.nbr_idx[k]];
            }
            aw_buf[a_idx] = st.area * lap;
        }
        for (a_idx, st) in self.active_stencils.iter().enumerate() {
            let aw = aw_buf[a_idx];
            let m_q = self.cell_to_missing[st.idx];
            if m_q < self.n_missing {
                out_m[m_q] -= st.diag_c * aw;
            }
            for k in 0..st.n_nbr {
                let m_r = self.cell_to_missing[st.nbr_idx[k]];
                if m_r < self.n_missing {
                    out_m[m_r] += st.nbr_c[k] * aw;
                }
            }
        }
    }

    fn solve_pcg(
        &self,
        ws: &mut ReducedWorkerWorkspace,
        method: FillMethod,
        scale: f64,
        tol: ResolvedTolerance,
        max_iter: u32,
    ) -> GridFillInfo {
        let nm = self.n_missing;
        let ReducedWorkerWorkspace {
            work,
            u_bg,
            diag_m,
            b_scr,
            s_diag,
            aw_buf,
            ksym_tmp,
            p_grid,
            r_m,
            z_m,
            p_m,
            ap_m,
            ..
        } = ws;

        let is_screened = matches!(method, FillMethod::Screened { .. });
        if is_screened {
            for m_id in 0..nm {
                let row = self.nodes[m_id].row;
                b_scr[m_id] = s_diag[m_id] * u_bg[row];
            }
        }

        let eval_op = |grid: &[f64],
                       out_m: &mut [f64],
                       aw_buf: &mut [f64],
                       ksym_tmp: &mut [f64]| {
            match method {
                FillMethod::Harmonic => {
                    self.apply_ksym(grid, out_m);
                }
                FillMethod::Screened { .. } => {
                    self.apply_ksym(grid, out_m);
                    for m_id in 0..nm {
                        out_m[m_id] += s_diag[m_id] * grid[self.missing_cells[m_id]];
                    }
                }
                FillMethod::Biharmonic => {
                    self.apply_bih(grid, aw_buf, out_m);
                }
                FillMethod::Blend {
                    alpha,
                    length_scale_rad,
                } => {
                    let w_h = 1.0 - alpha;
                    let w_b = alpha * length_scale_rad * length_scale_rad;
                    self.apply_ksym(grid, ksym_tmp);
                    self.apply_bih(grid, aw_buf, out_m);
                    for m_id in 0..nm {
                        out_m[m_id] = w_h * ksym_tmp[m_id] + w_b * out_m[m_id];
                    }
                }
            }
        };

        let compute_res =
            |work: &[f64], r_m: &mut [f64], aw_buf: &mut [f64], ksym_tmp: &mut [f64]| -> f64 {
                eval_op(work, r_m, aw_buf, ksym_tmp);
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
        let apply_precond = |r_m: &[f64], z_m: &mut [f64]| {
            if !use_ssor {
                for m_id in 0..nm {
                    z_m[m_id] = r_m[m_id] / diag_m[m_id];
                }
                return;
            }
            let om = 1.2_f64;
            for m_id in 0..nm {
                let mut lower = 0.0_f64;
                let s = self.ksym_row_ptr[m_id];
                let e = self.ksym_row_ptr[m_id + 1];
                for k in s..e {
                    let nbr_m = self.cell_to_missing[self.ksym_nbr_idx[k]];
                    if nbr_m < m_id {
                        lower += self.ksym_nbr_w[k] * z_m[nbr_m];
                    }
                }
                z_m[m_id] = om * (r_m[m_id] + lower) / diag_m[m_id];
            }
            for m_id in (0..nm).rev() {
                let mut upper = 0.0_f64;
                let s = self.ksym_row_ptr[m_id];
                let e = self.ksym_row_ptr[m_id + 1];
                for k in s..e {
                    let nbr_m = self.cell_to_missing[self.ksym_nbr_idx[k]];
                    if nbr_m < nm && nbr_m > m_id {
                        upper += self.ksym_nbr_w[k] * z_m[nbr_m];
                    }
                }
                z_m[m_id] += om * upper / diag_m[m_id];
            }
        };

        let tol_target = if tol.is_absolute {
            tol.atol
        } else {
            tol.rtol * scale
        };

        let mut abs_residual = compute_res(work, r_m, aw_buf, ksym_tmp);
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

        apply_precond(r_m, z_m);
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
            eval_op(p_grid, ap_m, aw_buf, ksym_tmp);

            let mut p_ap = 0.0_f64;
            for m_id in 0..nm {
                p_ap += p_m[m_id] * ap_m[m_id];
            }
            if !p_ap.is_finite() || p_ap <= 1e-300 * rz.abs().max(1.0) {
                abs_residual = compute_res(work, r_m, aw_buf, ksym_tmp);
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
                abs_residual = compute_res(work, r_m, aw_buf, ksym_tmp);
                true
            } else {
                false
            };

            if refreshed && abs_residual <= tol_target {
                converged = true;
                break;
            }

            apply_precond(r_m, z_m);
            let mut rz_new = 0.0_f64;
            for m_id in 0..nm {
                rz_new += r_m[m_id] * z_m[m_id];
            }
            if !rz_new.is_finite() || rz_new <= 0.0 {
                if !refreshed {
                    abs_residual = compute_res(work, r_m, aw_buf, ksym_tmp);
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
            abs_residual = compute_res(work, r_m, aw_buf, ksym_tmp);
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

/// Legacy backward-compatible conservative spherical Poisson SOR on packed `(nt, sum(pl))` reduced Gaussian grids.
pub fn reduced_gaussian_poisson_fill_batch<T: GridFillFloat>(
    grids: &mut [T],
    masks: Option<&[i32]>,
    nt: usize,
    pl: &[usize],
    colat_rad: &[f64],
    opts: &SphericalOptions,
) -> Result<(Vec<u32>, Vec<f64>), String> {
    let g_opts = opts.to_grid_fill_options();
    let infos = reduced_gaussian_fill_batch(grids, masks, nt, pl, colat_rad, &g_opts)?;
    let numiter = infos.iter().map(|i| i.n_iter).collect();
    let resmax = infos.iter().map(|i| i.abs_residual).collect();
    Ok((numiter, resmax))
}

fn build_reduced_mask_for_slice<T: GridFillFloat>(g_slice: &[T], npoints: usize) -> Vec<i32> {
    g_slice[..npoints]
        .iter()
        .map(|v| i32::from(!v.is_finite()))
        .collect()
}

/// Upgraded reduced Gaussian grid filling supporting `Harmonic`, `Screened`, `Biharmonic`,
/// `Blend`, dynamic BFS convergence, and automatic plan reuse across shared masks.
pub fn reduced_gaussian_fill_batch<T: GridFillFloat>(
    grids: &mut [T],
    masks: Option<&[i32]>,
    nt: usize,
    pl: &[usize],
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
    let nlat = pl.len();
    if nlat < 3 {
        return Err("Reduced Gaussian gridfill requires nlat >= 3".to_string());
    }
    let _ = compute_spherical_ring_metrics(colat_rad, pl)?;
    let npoints: usize = pl.iter().sum();
    if grids.len() < nt * npoints {
        return Err("grids buffer shorter than nt * sum(pl)".to_string());
    }
    if nt == 0 {
        return Ok(Vec::new());
    }

    if let Some(m) = masks {
        if m.len() == npoints {
            let plan = ReducedGridFillPlan::new(pl, colat_rad, m)?;
            return plan.fill_batch(grids, nt, opts);
        }
        if m.len() < nt * npoints {
            return Err("masks buffer shorter than nt * sum(pl)".to_string());
        }
        let first_m = &m[..npoints];
        let all_shared = nt == 1 || (1..nt).all(|k| &m[k * npoints..(k + 1) * npoints] == first_m);
        if all_shared {
            let plan = ReducedGridFillPlan::new(pl, colat_rad, first_m)?;
            return plan.fill_batch(grids, nt, opts);
        }

        let mut infos = vec![GridFillInfo::empty(); nt];
        if nt >= 2 && nt * npoints >= PAR_WORK_THRESHOLD {
            let g_c = DisjointChunksMut::new(&mut grids[..nt * npoints], npoints);
            let i_c = DisjointChunksMut::new(&mut infos, 1);
            par_try_for_each_index(nt, |k| {
                let plan =
                    ReducedGridFillPlan::new(pl, colat_rad, &m[k * npoints..(k + 1) * npoints])?;
                *i_c.take_one(k) = plan.fill_slice(g_c.take(k), opts)?;
                Ok::<(), String>(())
            })?;
        } else {
            for (k, (g_slice, dst)) in grids[..nt * npoints]
                .chunks_mut(npoints)
                .zip(infos.iter_mut())
                .enumerate()
            {
                let plan =
                    ReducedGridFillPlan::new(pl, colat_rad, &m[k * npoints..(k + 1) * npoints])?;
                *dst = plan.fill_slice(g_slice, opts)?;
            }
        }
        return Ok(infos);
    }

    let first_m = build_reduced_mask_for_slice(&grids[..npoints], npoints);
    let mut all_shared = true;
    for k in 1..nt {
        let g_k = &grids[k * npoints..(k + 1) * npoints];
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
        let plan = ReducedGridFillPlan::new(pl, colat_rad, &first_m)?;
        return plan.fill_batch(grids, nt, opts);
    }

    let mut infos = vec![GridFillInfo::empty(); nt];
    if nt >= 2 && nt * npoints >= PAR_WORK_THRESHOLD {
        let g_c = DisjointChunksMut::new(&mut grids[..nt * npoints], npoints);
        let i_c = DisjointChunksMut::new(&mut infos, 1);
        par_try_for_each_index(nt, |k| {
            let g_slice = g_c.take(k);
            let m_k = build_reduced_mask_for_slice(g_slice, npoints);
            let plan = ReducedGridFillPlan::new(pl, colat_rad, &m_k)?;
            *i_c.take_one(k) = plan.fill_slice(g_slice, opts)?;
            Ok::<(), String>(())
        })?;
    } else {
        for (g_slice, dst) in grids[..nt * npoints]
            .chunks_mut(npoints)
            .zip(infos.iter_mut())
        {
            let m_k = build_reduced_mask_for_slice(g_slice, npoints);
            let plan = ReducedGridFillPlan::new(pl, colat_rad, &m_k)?;
            *dst = plan.fill_slice(g_slice, opts)?;
        }
    }
    Ok(infos)
}

/// Upgraded 3D Cartesian vector wind `(u, v)` fill on packed reduced Gaussian grids `(nt, sum(pl))`.
#[allow(clippy::too_many_arguments)]
pub fn reduced_gaussian_fill_uv_batch<T: GridFillFloat>(
    u: &mut [T],
    v: &mut [T],
    masks_u: Option<&[i32]>,
    masks_v: Option<&[i32]>,
    nt: usize,
    pl: &[usize],
    colat_rad: &[f64],
    lon_rad: Option<&[f64]>,
    opts: &GridFillOptions,
) -> Result<Vec<GridFillInfo>, String> {
    opts.method.validate()?;
    let nlat = pl.len();
    if nlat < 3 {
        return Err("Reduced Gaussian gridfill requires nlat >= 3".to_string());
    }
    let _ = compute_spherical_ring_metrics(colat_rad, pl)?;
    let npoints: usize = pl.iter().sum();
    if let Some(lons) = lon_rad {
        if lons.len() != npoints {
            return Err(format!(
                "lon_rad length {} does not match sum(pl) {npoints}",
                lons.len()
            ));
        }
    }
    if u.len() < nt * npoints || v.len() < nt * npoints {
        return Err("u or v buffer shorter than nt * sum(pl)".to_string());
    }
    if nt == 0 {
        return Ok(Vec::new());
    }

    let validate_mask = |m_opt: Option<&[i32]>, name: &str| -> Result<(), String> {
        if let Some(m) = m_opt {
            if m.len() != npoints && m.len() < nt * npoints {
                return Err(format!("{name} buffer shorter than nt * sum(pl)"));
            }
        }
        Ok(())
    };
    validate_mask(masks_u, "masks_u")?;
    validate_mask(masks_v, "masks_v")?;

    let union_slice_mask = |u_k: &[T], v_k: &[T], k: usize| -> Vec<i32> {
        let mu_k = masks_u.map(|m| {
            if m.len() == npoints {
                m
            } else {
                &m[k * npoints..(k + 1) * npoints]
            }
        });
        let mv_k = masks_v.map(|m| {
            if m.len() == npoints {
                m
            } else {
                &m[k * npoints..(k + 1) * npoints]
            }
        });
        let mut out = vec![0_i32; npoints];
        for idx in 0..npoints {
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

    let first_m = union_slice_mask(&u[..npoints], &v[..npoints], 0);
    let mut all_shared = true;
    for k in 1..nt {
        if union_slice_mask(
            &u[k * npoints..(k + 1) * npoints],
            &v[k * npoints..(k + 1) * npoints],
            k,
        ) != first_m
        {
            all_shared = false;
            break;
        }
    }
    if all_shared {
        let plan = ReducedGridFillPlan::new(pl, colat_rad, &first_m)?;
        return plan.fill_uv_batch(u, v, lon_rad, nt, opts);
    }

    let mut infos = vec![GridFillInfo::empty(); nt];
    if nt >= 2 && nt * npoints >= PAR_WORK_THRESHOLD {
        let u_c = DisjointChunksMut::new(&mut u[..nt * npoints], npoints);
        let v_c = DisjointChunksMut::new(&mut v[..nt * npoints], npoints);
        let i_c = DisjointChunksMut::new(&mut infos, 1);
        par_try_for_each_index(nt, |k| {
            let u_k = u_c.take(k);
            let v_k = v_c.take(k);
            let m_k = union_slice_mask(u_k, v_k, k);
            let plan = ReducedGridFillPlan::new(pl, colat_rad, &m_k)?;
            let res = plan.fill_uv_batch(u_k, v_k, lon_rad, 1, opts)?;
            *i_c.take_one(k) = res[0];
            Ok::<(), String>(())
        })?;
    } else {
        for (k, ((u_k, v_k), dst)) in u[..nt * npoints]
            .chunks_mut(npoints)
            .zip(v[..nt * npoints].chunks_mut(npoints))
            .zip(infos.iter_mut())
            .enumerate()
        {
            let m_k = union_slice_mask(u_k, v_k, k);
            let plan = ReducedGridFillPlan::new(pl, colat_rad, &m_k)?;
            let res = plan.fill_uv_batch(u_k, v_k, lon_rad, 1, opts)?;
            *dst = res[0];
        }
    }
    Ok(infos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::f64::consts::PI;

    /// Brute-force full-globe reference construction for `K_sym`, `diag_bih`, `active_stencils`,
    /// and `color_buckets` to verify exact equivalence with the flat-CSR + boundary-halo plan.
    fn reference_plan_structures(
        pl: &[usize],
        colat_rad: &[f64],
        mask: &[i32],
    ) -> (
        Vec<f64>,
        Vec<usize>,
        Vec<usize>,
        Vec<f64>,
        Vec<f64>,
        Vec<usize>,
        Vec<Vec<usize>>,
    ) {
        let nlat = pl.len();
        let metrics = compute_spherical_ring_metrics(colat_rad, pl).unwrap();
        let mut offsets = Vec::with_capacity(nlat + 1);
        offsets.push(0);
        let mut npoints = 0usize;
        for &p in pl {
            npoints += p;
            offsets.push(npoints);
        }
        let norm_mask: Vec<i32> = mask[..npoints].iter().map(|&m| i32::from(m != 0)).collect();
        let mut area_full = Vec::with_capacity(nlat);
        let mut k_scale = Vec::with_capacity(nlat);
        for j in 0..nlat {
            let dlam = 2.0 * PI / (pl[j] as f64);
            area_full.push((metrics.area[j] * dlam).max(1e-18));
            k_scale.push(metrics.diag_harm[j] * dlam);
        }

        let mut missing_cells = Vec::new();
        let mut cell_to_missing = vec![usize::MAX; npoints];
        let mut nodes = Vec::new();
        for j in 0..nlat {
            for i in 0..pl[j] {
                let idx = offsets[j] + i;
                if norm_mask[idx] != 0 {
                    cell_to_missing[idx] = missing_cells.len();
                    missing_cells.push(idx);
                    nodes.push(build_reduced_node(j, i, pl, &offsets, &metrics));
                }
            }
        }
        let n_missing = missing_cells.len();
        let mut sor_adj: Vec<Vec<usize>> = vec![Vec::new(); n_missing];
        let mut sym_edges: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n_missing];

        let mut add_half = |u_m: usize, v_idx: usize, w_uv: f64| {
            if w_uv <= 0.0 || v_idx == missing_cells[u_m] {
                return;
            }
            *sym_edges[u_m].entry(v_idx).or_insert(0.0) += 0.5 * w_uv;
            let v_m = cell_to_missing[v_idx];
            if v_m < n_missing {
                sor_adj[u_m].push(v_m);
                sor_adj[v_m].push(u_m);
                *sym_edges[v_m].entry(missing_cells[u_m]).or_insert(0.0) += 0.5 * w_uv;
            }
        };
        for (u_m, node) in nodes.iter().enumerate() {
            let ks = k_scale[node.row];
            if node.wew > 0.0 {
                add_half(u_m, node.w_idx, ks * node.wew);
                add_half(u_m, node.e_idx, ks * node.wew);
            }
            if node.wn0 > 0.0 {
                add_half(u_m, node.n0, ks * node.wn0);
            }
            if node.wn1 > 0.0 {
                add_half(u_m, node.n1, ks * node.wn1);
            }
            if node.ws0 > 0.0 {
                add_half(u_m, node.s0, ks * node.ws0);
            }
            if node.ws1 > 0.0 {
                add_half(u_m, node.s1, ks * node.ws1);
            }
        }

        let mut is_active = vec![false; npoints];
        for &idx in &missing_cells {
            is_active[idx] = true;
        }
        for node in &nodes {
            for &nbr in &[node.w_idx, node.e_idx, node.n0, node.n1, node.s0, node.s1] {
                is_active[nbr] = true;
            }
        }
        for j in 0..nlat {
            for i in 0..pl[j] {
                let q_idx = offsets[j] + i;
                if norm_mask[q_idx] != 0 {
                    continue;
                }
                let q_node = build_reduced_node(j, i, pl, &offsets, &metrics);
                let ks_q = k_scale[j];
                let pairs = [
                    (q_node.w_idx, ks_q * q_node.wew),
                    (q_node.e_idx, ks_q * q_node.wew),
                    (q_node.n0, ks_q * q_node.wn0),
                    (q_node.n1, ks_q * q_node.wn1),
                    (q_node.s0, ks_q * q_node.ws0),
                    (q_node.s1, ks_q * q_node.ws1),
                ];
                for &(p_idx, w_qp) in &pairs {
                    if w_qp > 0.0 && p_idx != q_idx {
                        let p_m = cell_to_missing[p_idx];
                        if p_m < n_missing {
                            is_active[q_idx] = true;
                            *sym_edges[p_m].entry(q_idx).or_insert(0.0) += 0.5 * w_qp;
                        }
                    }
                }
            }
        }

        let mut colors = vec![usize::MAX; n_missing];
        let mut max_color = 0usize;
        let mut used = Vec::new();
        for u in 0..n_missing {
            used.clear();
            for &v in &sor_adj[u] {
                if colors[v] != usize::MAX {
                    used.push(colors[v]);
                }
            }
            let mut c = 0usize;
            while used.contains(&c) {
                c += 1;
            }
            colors[u] = c;
            max_color = max_color.max(c);
        }
        let n_colors = if n_missing == 0 { 0 } else { max_color + 1 };
        let mut buckets = vec![Vec::new(); n_colors];
        for (u, &c) in colors.iter().enumerate() {
            buckets[c].push(nodes[u].idx);
        }

        let mut ksym_diag = vec![0.0_f64; n_missing];
        let mut ksym_row_ptr = Vec::with_capacity(n_missing + 1);
        let mut ksym_nbr_idx = Vec::new();
        let mut ksym_nbr_w = Vec::new();
        ksym_row_ptr.push(0);
        for m_id in 0..n_missing {
            let mut entries: Vec<(usize, f64)> =
                sym_edges[m_id].iter().map(|(&idx, &w)| (idx, w)).collect();
            entries.sort_unstable_by_key(|&(idx, _)| idx);
            let mut diag = 0.0;
            for (nbr_idx, w) in entries {
                diag += w;
                ksym_nbr_idx.push(nbr_idx);
                ksym_nbr_w.push(w);
            }
            ksym_diag[m_id] = diag.max(1e-30);
            ksym_row_ptr.push(ksym_nbr_idx.len());
        }

        let mut ring_of = vec![0usize; npoints];
        for j in 0..nlat {
            ring_of[offsets[j]..offsets[j + 1]].fill(j);
        }
        let mut active_indices = Vec::new();
        let mut diag_bih = vec![0.0_f64; n_missing];
        for (q_idx, &flag) in is_active.iter().enumerate() {
            if !flag {
                continue;
            }
            active_indices.push(q_idx);
            let j = ring_of[q_idx];
            let i = q_idx - offsets[j];
            let q_node = build_reduced_node(j, i, pl, &offsets, &metrics);
            let d_phys = metrics.diag_harm[j] / metrics.area[j];
            let area_q = area_full[j];
            let mut nbr_idx = [0usize; 6];
            let mut nbr_c = [0.0_f64; 6];
            let mut n_nbr = 0usize;
            let raw = [
                (q_node.w_idx, d_phys * q_node.wew),
                (q_node.e_idx, d_phys * q_node.wew),
                (q_node.n0, d_phys * q_node.wn0),
                (q_node.n1, d_phys * q_node.wn1),
                (q_node.s0, d_phys * q_node.ws0),
                (q_node.s1, d_phys * q_node.ws1),
            ];
            for &(r_idx, c_qr) in &raw {
                if c_qr > 0.0 && r_idx != q_idx {
                    let mut merged = false;
                    for k in 0..n_nbr {
                        if nbr_idx[k] == r_idx {
                            nbr_c[k] += c_qr;
                            merged = true;
                            break;
                        }
                    }
                    if !merged {
                        nbr_idx[n_nbr] = r_idx;
                        nbr_c[n_nbr] = c_qr;
                        n_nbr += 1;
                    }
                }
            }
            if cell_to_missing[q_idx] < n_missing {
                diag_bih[cell_to_missing[q_idx]] += area_q * d_phys * d_phys;
            }
            for k in 0..n_nbr {
                let r_m = cell_to_missing[nbr_idx[k]];
                if r_m < n_missing {
                    diag_bih[r_m] += area_q * nbr_c[k] * nbr_c[k];
                }
            }
        }
        for d in &mut diag_bih {
            *d = (*d).max(1e-30);
        }

        (
            ksym_diag,
            ksym_row_ptr,
            ksym_nbr_idx,
            ksym_nbr_w,
            diag_bih,
            active_indices,
            buckets,
        )
    }

    fn assert_plan_matches_reference(pl: &[usize], colat: &[f64], mask: &[i32]) {
        let plan = ReducedGridFillPlan::new(pl, colat, mask).unwrap();
        let (ref_diag, ref_ptr, ref_idx, ref_w, ref_bih, ref_active, ref_buckets) =
            reference_plan_structures(pl, colat, mask);

        assert_eq!(plan.ksym_row_ptr, ref_ptr);
        assert_eq!(plan.ksym_nbr_idx, ref_idx);
        assert_eq!(plan.ksym_diag.len(), ref_diag.len());
        for (a, b) in plan.ksym_diag.iter().zip(ref_diag.iter()) {
            let tol = 1e-13 * b.abs().max(1.0);
            assert!((a - b).abs() <= tol, "ksym_diag mismatch: {a} vs {b}");
        }
        assert_eq!(plan.ksym_nbr_w.len(), ref_w.len());
        for (a, b) in plan.ksym_nbr_w.iter().zip(ref_w.iter()) {
            let tol = 1e-13 * b.abs().max(1.0);
            assert!((a - b).abs() <= tol, "ksym_nbr_w mismatch: {a} vs {b}");
        }
        assert_eq!(plan.diag_bih.len(), ref_bih.len());
        for (a, b) in plan.diag_bih.iter().zip(ref_bih.iter()) {
            let tol = 1e-13 * b.abs().max(1.0);
            assert!((a - b).abs() <= tol, "diag_bih mismatch: {a} vs {b}");
        }
        let plan_active: Vec<usize> = plan.active_stencils.iter().map(|s| s.idx).collect();
        assert_eq!(plan_active, ref_active);
        let plan_buckets: Vec<Vec<usize>> = plan
            .color_buckets
            .iter()
            .map(|b| b.iter().map(|n| n.idx).collect())
            .collect();
        assert_eq!(plan_buckets, ref_buckets);
    }

    #[test]
    fn csr_and_halo_match_brute_force_reference_across_edge_cases() {
        // 1. Grid with explicit pole rings (colat = 0 and PI) and sharp coarse-to-fine jumps.
        let pl_pole = vec![4, 16, 48, 64, 48, 16, 4];
        let nlat_pole = pl_pole.len();
        let colat_pole: Vec<f64> = (0..nlat_pole)
            .map(|j| PI * (j as f64) / ((nlat_pole - 1) as f64))
            .collect();
        let npts_pole: usize = pl_pole.iter().sum();

        // Mask touching poles, ring 1, coarse-to-fine transitions, and wrap-around longitude 0.
        let mut mask_pole = vec![0_i32; npts_pole];
        for (idx, m) in mask_pole.iter_mut().enumerate() {
            if idx % 5 == 0 || idx < 8 || idx >= npts_pole - 8 {
                *m = 1;
            }
        }
        assert_plan_matches_reference(&pl_pole, &colat_pole, &mask_pole);

        // Zero missing cells.
        let mask_empty = vec![0_i32; npts_pole];
        assert_plan_matches_reference(&pl_pole, &colat_pole, &mask_empty);

        // Fully masked grid.
        let mask_full = vec![1_i32; npts_pole];
        assert_plan_matches_reference(&pl_pole, &colat_pole, &mask_full);

        // 2. Non-pole reduced Gaussian grid with scattered and contiguous masks.
        let nlat = 24usize;
        let colat: Vec<f64> = (0..nlat)
            .map(|j| PI * (j as f64 + 0.5) / (nlat as f64))
            .collect();
        let pl: Vec<usize> = colat
            .iter()
            .map(|&th| ((72.0 * th.sin()).round() as usize).clamp(8, 72))
            .collect();
        let npts: usize = pl.iter().sum();
        let mut mask_mixed = vec![0_i32; npts];
        for (idx, m) in mask_mixed.iter_mut().enumerate() {
            if (idx >= npts / 4 && idx < npts / 2) || idx % 17 == 0 {
                *m = 1;
            }
        }
        assert_plan_matches_reference(&pl, &colat, &mask_mixed);
    }
}
