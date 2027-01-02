//! Regression tests using a counting global allocator to ensure `fill_batch`
//! reuses per-worker workspaces instead of allocating scratch buffers per slice.

use std::alloc::{GlobalAlloc, Layout, System};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use skyborn_gridfill::reduced::{reduced_gaussian_fill_batch, reduced_gaussian_fill_uv_batch};
use skyborn_gridfill::{
    FillMethod, GridFillOptions, InitMode, MaxIterSpec, ReducedGridFillPlan, SphericalGridFillPlan,
    ToleranceSpec, PAR_WORK_THRESHOLD,
};

static ALLOC_TEST_LOCK: Mutex<()> = Mutex::new(());

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` while atomically counting allocations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        // SAFETY: Caller upholds GlobalAlloc layout preconditions.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds GlobalAlloc pointer/layout preconditions.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        // SAFETY: Caller upholds GlobalAlloc pointer/layout/new_size preconditions.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn reset_counters() {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
}

fn read_counters() -> (usize, usize) {
    (
        ALLOC_COUNT.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

#[test]
fn fill_batch_allocations_scale_with_workers_not_slice_count() {
    let _guard = ALLOC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let nlat = 41_usize;
    let nlon = 72_usize;
    let plane = nlat * nlon;
    let colat: Vec<f64> = (0..nlat)
        .map(|j| PI * (j as f64) / ((nlat - 1) as f64))
        .collect();
    let mut mask = vec![0_i32; plane];
    for j in 8..32 {
        for i in 16..56 {
            mask[j * nlon + i] = 1;
        }
    }
    let s_plan = SphericalGridFillPlan::new(nlat, nlon, &colat, &mask).unwrap();
    assert!(s_plan.gap_radius() > 5);

    let make_spherical_batch = |nt: usize| -> Vec<f64> {
        let mut data = vec![0.0_f64; nt * plane];
        for k in 0..nt {
            for j in 0..nlat {
                let th = colat[j];
                for i in 0..nlon {
                    let lon = 2.0 * PI * (i as f64) / (nlon as f64);
                    let idx = j * nlon + i;
                    data[k * plane + idx] = if mask[idx] != 0 {
                        f64::NAN
                    } else {
                        280.0 + 10.0 * th.sin() * (lon + 0.1 * k as f64).cos()
                    };
                }
            }
        }
        data
    };

    let methods = [
        FillMethod::Harmonic,
        FillMethod::Screened {
            length_scale_rad: 0.25,
        },
        FillMethod::Biharmonic,
        FillMethod::Blend {
            alpha: 0.5,
            length_scale_rad: 0.1,
        },
    ];

    // Warm up Rayon's global thread pool before measuring allocations.
    {
        let mut warm = make_spherical_batch(8);
        let opts = GridFillOptions {
            method: FillMethod::Harmonic,
            init_mode: InitMode::ZonalMean,
            tol: ToleranceSpec::Relative(1e-12),
            max_iter: MaxIterSpec::Fixed(5),
            omega: None,
        };
        let _ = s_plan.fill_batch(&mut warm, 8, &opts).unwrap();
    }

    let mut harm_bytes_24 = 0usize;
    let mut bih_bytes_24 = 0usize;

    for &method in &methods {
        let opts = GridFillOptions {
            method,
            init_mode: InitMode::ZonalMean,
            tol: ToleranceSpec::Relative(1e-12),
            max_iter: MaxIterSpec::Fixed(5),
            omega: None,
        };

        // Sequential path (nt = 4, 4 * 2952 = 11808 < PAR_WORK_THRESHOLD = 16384):
        // should allocate exactly 1 workspace, not 4.
        let mut seq_grid = make_spherical_batch(4);
        reset_counters();
        let _ = s_plan.fill_batch(&mut seq_grid, 4, &opts).unwrap();
        let (seq_allocs, seq_bytes) = read_counters();
        assert!(
            seq_allocs <= 14,
            "spherical sequential {method:?}: expected <= 14 allocs for 1 workspace, got {seq_allocs}"
        );

        // Parallel path: compare nt = 8 vs nt = 24 (3x more slices).
        // Under work-stealing, nt = 8 may activate fewer than `n_threads` workers while nt = 24
        // activates all of them, so bound nt = 24 by `O(num_threads)` workspaces rather than
        // requiring identical active worker counts across both runs.
        let n_threads = rayon::current_num_threads().max(1);
        let mut par_8 = make_spherical_batch(8);
        reset_counters();
        let _ = s_plan.fill_batch(&mut par_8, 8, &opts).unwrap();
        let (allocs_8, bytes_8) = read_counters();

        let mut par_24 = make_spherical_batch(24);
        reset_counters();
        let _ = s_plan.fill_batch(&mut par_24, 24, &opts).unwrap();
        let (allocs_24, bytes_24) = read_counters();

        // If per-slice allocations returned, allocs_24 would exceed `n_threads * seq_allocs`
        // and bytes_24 would exceed `n_threads * seq_bytes` substantially (e.g. 24x instead of <=4x).
        let max_extra_bytes = plane * std::mem::size_of::<f64>();
        let alloc_bound = (seq_allocs * n_threads + 16).max(allocs_8 + 12);
        let byte_bound = (seq_bytes * n_threads + max_extra_bytes).max(bytes_8 + max_extra_bytes);
        assert!(
            allocs_24 <= alloc_bound,
            "spherical parallel {method:?}: allocs grew past O(num_threads) (seq={seq_allocs}, nt=8: {allocs_8}, nt=24: {allocs_24}, threads={n_threads})"
        );
        assert!(
            bytes_24 <= byte_bound,
            "spherical parallel {method:?}: bytes grew past O(num_threads) (seq={seq_bytes}, nt=8: {bytes_8}, nt=24: {bytes_24}, threads={n_threads})"
        );

        if matches!(method, FillMethod::Harmonic) {
            harm_bytes_24 = bytes_24;
        }
        if matches!(method, FillMethod::Biharmonic) {
            bih_bytes_24 = bytes_24;
        }
    }

    // Harmonic skips y_buf and ky_buf (2 full planes) while Biharmonic skips ssor_buf (1 full plane),
    // so Harmonic must allocate strictly fewer bytes than Biharmonic.
    assert!(
        harm_bytes_24 < bih_bytes_24,
        "expected Harmonic ({harm_bytes_24} B) < Biharmonic ({bih_bytes_24} B)"
    );

    // Reduced Gaussian grid check (gap_radius > 12 to exercise PCG).
    let r_nlat = 48_usize;
    let r_colat: Vec<f64> = (0..r_nlat)
        .map(|j| PI * (j as f64 + 0.5) / (r_nlat as f64))
        .collect();
    let pl: Vec<usize> = r_colat
        .iter()
        .map(|&th| ((96.0 * th.sin()).round() as usize).clamp(16, 96))
        .collect();
    let npoints: usize = pl.iter().sum();
    let mut offsets = Vec::with_capacity(r_nlat + 1);
    offsets.push(0);
    for &p in &pl {
        offsets.push(offsets.last().copied().unwrap() + p);
    }
    let mut r_mask = vec![0_i32; npoints];
    for j in 8..40 {
        let p = pl[j];
        let off = offsets[j];
        for i in (p / 5)..(4 * p / 5) {
            r_mask[off + i] = 1;
        }
    }
    let r_plan = ReducedGridFillPlan::new(&pl, &r_colat, &r_mask).unwrap();
    assert!(r_plan.gap_radius() > 12);

    let make_reduced_batch = |nt: usize| -> Vec<f64> {
        let mut data = vec![0.0_f64; nt * npoints];
        for k in 0..nt {
            for j in 0..r_nlat {
                let th = r_colat[j];
                let p = pl[j];
                let off = offsets[j];
                for i in 0..p {
                    let lon = 2.0 * PI * (i as f64) / (p as f64);
                    let idx = off + i;
                    data[k * npoints + idx] = if r_mask[idx] != 0 {
                        f64::NAN
                    } else {
                        270.0 + 10.0 * th.sin() * (lon + 0.1 * k as f64).cos()
                    };
                }
            }
        }
        data
    };

    for &method in &methods {
        let opts = GridFillOptions {
            method,
            init_mode: InitMode::ZonalMean,
            tol: ToleranceSpec::Relative(1e-12),
            max_iter: MaxIterSpec::Fixed(5),
            omega: None,
        };

        let n_threads = rayon::current_num_threads().max(1);
        let mut r_seq = make_reduced_batch(1);
        reset_counters();
        let _ = r_plan.fill_batch(&mut r_seq, 1, &opts).unwrap();
        let (r_seq_allocs, r_seq_bytes) = read_counters();

        let mut r_par_8 = make_reduced_batch(8);
        reset_counters();
        let _ = r_plan.fill_batch(&mut r_par_8, 8, &opts).unwrap();
        let (r_allocs_8, r_bytes_8) = read_counters();

        let mut r_par_24 = make_reduced_batch(24);
        reset_counters();
        let _ = r_plan.fill_batch(&mut r_par_24, 24, &opts).unwrap();
        let (r_allocs_24, r_bytes_24) = read_counters();

        let max_extra_bytes = npoints * std::mem::size_of::<f64>();
        let r_alloc_bound = (r_seq_allocs * n_threads + 16).max(r_allocs_8 + 12);
        let r_byte_bound =
            (r_seq_bytes * n_threads + max_extra_bytes).max(r_bytes_8 + max_extra_bytes);
        assert!(
            r_allocs_24 <= r_alloc_bound,
            "reduced parallel {method:?}: allocs grew past O(num_threads) (seq={r_seq_allocs}, nt=8: {r_allocs_8}, nt=24: {r_allocs_24}, threads={n_threads})"
        );
        assert!(
            r_bytes_24 <= r_byte_bound,
            "reduced parallel {method:?}: bytes grew past O(num_threads) (seq={r_seq_bytes}, nt=8: {r_bytes_8}, nt=24: {r_bytes_24}, threads={n_threads})"
        );
    }
}

fn make_reduced_grid(nlat: usize, max_pl: usize, include_poles: bool) -> (Vec<usize>, Vec<f64>) {
    let colat: Vec<f64> = if include_poles {
        (0..nlat)
            .map(|j| PI * (j as f64) / ((nlat - 1) as f64))
            .collect()
    } else {
        (0..nlat)
            .map(|j| PI * (j as f64 + 0.5) / (nlat as f64))
            .collect()
    };
    let pl: Vec<usize> = colat
        .iter()
        .map(|&th| ((max_pl as f64 * th.sin()).round() as usize).clamp(8, max_pl))
        .collect();
    (pl, colat)
}

#[test]
fn reduced_plan_new_allocations_are_constant() {
    let _guard = ALLOC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Small grid (~2k points) vs larger grid (~32k points) at both 5% and 50% masks.
    // Before flat CSR buffers, allocations grew as ~5-6 * n_missing (tens of thousands).
    // With flat CSR buffers, heap allocations stay O(1) regardless of n_missing.
    let cases = [
        (32usize, 64usize, 0.05_f64),
        (32usize, 64usize, 0.50_f64),
        (128usize, 256usize, 0.05_f64),
        (128usize, 256usize, 0.50_f64),
    ];

    let mut small_50_allocs = 0usize;
    let mut large_50_allocs = 0usize;

    for &(nlat, max_pl, frac) in &cases {
        let (pl, colat) = make_reduced_grid(nlat, max_pl, false);
        let npoints: usize = pl.iter().sum();
        let mut mask = vec![0_i32; npoints];
        let target = (npoints as f64 * frac) as usize;
        let start = (npoints - target) / 2;
        mask[start..start + target].fill(1);

        // Warm up once before measuring.
        let _ = ReducedGridFillPlan::new(&pl, &colat, &mask).unwrap();

        reset_counters();
        let plan = ReducedGridFillPlan::new(&pl, &colat, &mask).unwrap();
        let (allocs, _bytes) = read_counters();

        assert_eq!(plan.n_missing(), target);
        assert!(
            allocs <= 80,
            "ReducedGridFillPlan::new({nlat}x{max_pl}, frac={frac}, n_missing={target}) made {allocs} heap allocations; expected O(1) <= 80"
        );

        if nlat == 32 && (frac - 0.50).abs() < 1e-9 {
            small_50_allocs = allocs;
        }
        if nlat == 128 && (frac - 0.50).abs() < 1e-9 {
            large_50_allocs = allocs;
        }
    }

    // 16x more missing points must not cause a proportional jump in allocation count.
    assert!(
        large_50_allocs <= small_50_allocs + 16,
        "allocation count grew with grid size: small={small_50_allocs}, large={large_50_allocs}"
    );

    // Edge cases: zero missing cells and fully masked grid.
    let (pl, colat) = make_reduced_grid(32, 64, true);
    let npoints: usize = pl.iter().sum();
    for mask in [vec![0_i32; npoints], vec![1_i32; npoints]] {
        reset_counters();
        let plan = ReducedGridFillPlan::new(&pl, &colat, &mask).unwrap();
        let (allocs, _) = read_counters();
        assert!(
            allocs <= 80,
            "edge-case mask (n_missing={}) made {allocs} allocations; expected <= 80",
            plan.n_missing()
        );
    }
}

#[test]
fn reduced_plan_solvers_preserve_equivalence_across_modes_and_edges() {
    let _guard = ALLOC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Grid with pole rings and sharp coarse-to-fine ring transitions.
    let pl = vec![6, 18, 48, 72, 96, 72, 48, 18, 6];
    let nlat = pl.len();
    let colat: Vec<f64> = (0..nlat)
        .map(|j| PI * (j as f64) / ((nlat - 1) as f64))
        .collect();
    let npoints: usize = pl.iter().sum();

    let mut mask = vec![0_i32; npoints];
    for (idx, m) in mask.iter_mut().enumerate() {
        if (idx >= 4 && idx < 42) || idx % 11 == 0 {
            *m = 1;
        }
    }

    let mut field = vec![0.0_f64; npoints];
    let mut off = 0usize;
    for j in 0..nlat {
        let th = colat[j];
        let p = pl[j];
        for i in 0..p {
            let lon = 2.0 * PI * (i as f64) / (p as f64);
            let idx = off + i;
            field[idx] = if mask[idx] != 0 {
                f64::NAN
            } else {
                280.0 + 12.0 * th.sin() * lon.cos() + 5.0 * th.cos()
            };
        }
        off += p;
    }

    let plan = ReducedGridFillPlan::new(&pl, &colat, &mask).unwrap();
    let methods = [
        FillMethod::Harmonic,
        FillMethod::Screened {
            length_scale_rad: 0.3,
        },
        FillMethod::Biharmonic,
        FillMethod::Blend {
            alpha: 0.4,
            length_scale_rad: 0.2,
        },
    ];

    for &method in &methods {
        let opts = GridFillOptions {
            method,
            init_mode: InitMode::ZonalMean,
            tol: ToleranceSpec::Relative(1e-8),
            max_iter: MaxIterSpec::Auto,
            omega: None,
        };
        let mut via_plan = field.clone();
        let info_plan = plan.fill_slice(&mut via_plan, &opts).unwrap();
        assert!(
            info_plan.converged,
            "method {method:?} failed to converge on pole/transition grid"
        );

        let mut via_batch = field.clone();
        let infos_batch =
            reduced_gaussian_fill_batch(&mut via_batch, Some(&mask), 1, &pl, &colat, &opts)
                .unwrap();
        assert_eq!(infos_batch.len(), 1);
        assert_eq!(info_plan.n_iter, infos_batch[0].n_iter);
        for idx in 0..npoints {
            assert!(via_plan[idx].is_finite());
            assert!(
                (via_plan[idx] - via_batch[idx]).abs() <= 1e-12,
                "method {method:?} idx={idx}: {} vs {}",
                via_plan[idx],
                via_batch[idx]
            );
            if mask[idx] == 0 {
                assert_eq!(via_plan[idx], field[idx]);
            }
        }
    }

    // Zero missing cells and fully masked grids should complete without panic.
    let opts = GridFillOptions::default();
    let mut empty_field = vec![42.0_f64; npoints];
    let empty_mask = vec![0_i32; npoints];
    let empty_plan = ReducedGridFillPlan::new(&pl, &colat, &empty_mask).unwrap();
    let empty_info = empty_plan.fill_slice(&mut empty_field, &opts).unwrap();
    assert!(empty_info.converged);
    assert_eq!(empty_info.n_missing, 0);
    assert!(empty_field.iter().all(|&v| v == 42.0));

    let mut full_field = vec![f64::NAN; npoints];
    let full_mask = vec![1_i32; npoints];
    let full_plan = ReducedGridFillPlan::new(&pl, &colat, &full_mask).unwrap();
    let full_info = full_plan.fill_slice(&mut full_field, &opts).unwrap();
    assert!(full_info.converged);
    assert_eq!(full_info.n_missing, npoints);
}

#[test]
fn reduced_uv_batch_varying_masks_parallel_matches_single_slice() {
    let _guard = ALLOC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Choose grid size so nt = 8 crosses PAR_WORK_THRESHOLD (16_384) and exercises the
    // parallel varying-mask path, while nt = 1 and nt = 2 exercise the sequential path.
    let (pl, colat) = make_reduced_grid(48, 96, false);
    let npoints: usize = pl.iter().sum();
    assert!(8 * npoints >= PAR_WORK_THRESHOLD);
    assert!(2 * npoints < PAR_WORK_THRESHOLD);

    let build_uv_case = |nt: usize| -> (Vec<f64>, Vec<f64>, Vec<i32>, Vec<i32>) {
        let mut u = vec![0.0_f64; nt * npoints];
        let mut v = vec![0.0_f64; nt * npoints];
        let mut mu = vec![0_i32; nt * npoints];
        let mut mv = vec![0_i32; nt * npoints];
        for k in 0..nt {
            let mut off = 0usize;
            for (j, &p) in pl.iter().enumerate() {
                let th = colat[j];
                for i in 0..p {
                    let lon = 2.0 * PI * (i as f64) / (p as f64);
                    let idx = off + i;
                    let flat = k * npoints + idx;
                    // Distinct mask window per slice `k`, with slight u/v mask offset.
                    let in_u_gap = j >= 12 + k && j < 20 + k && i >= p / 4 && i < p / 2;
                    let in_v_gap = j >= 13 + k && j < 21 + k && i >= p / 4 && i < p / 2;
                    mu[flat] = i32::from(in_u_gap);
                    mv[flat] = i32::from(in_v_gap);
                    u[flat] = if in_u_gap {
                        f64::NAN
                    } else {
                        10.0 * th.sin() * (lon + 0.2 * k as f64).cos()
                    };
                    v[flat] = if in_v_gap {
                        f64::NAN
                    } else {
                        -6.0 * th.sin() * (lon - 0.15 * k as f64).sin()
                    };
                }
                off += p;
            }
        }
        (u, v, mu, mv)
    };

    let opts = GridFillOptions {
        method: FillMethod::Harmonic,
        init_mode: InitMode::ZonalMean,
        tol: ToleranceSpec::Relative(1e-7),
        max_iter: MaxIterSpec::Auto,
        omega: None,
    };

    for &nt in &[1usize, 2usize, 8usize] {
        let (mut u_batch, mut v_batch, mu, mv) = build_uv_case(nt);
        let batch_infos = reduced_gaussian_fill_uv_batch(
            &mut u_batch,
            &mut v_batch,
            Some(&mu),
            Some(&mv),
            nt,
            &pl,
            &colat,
            None,
            &opts,
        )
        .unwrap();
        assert_eq!(batch_infos.len(), nt);

        let (u_orig, v_orig, _, _) = build_uv_case(nt);
        for k in 0..nt {
            let mut u_ref = u_orig[k * npoints..(k + 1) * npoints].to_vec();
            let mut v_ref = v_orig[k * npoints..(k + 1) * npoints].to_vec();
            let mu_k = &mu[k * npoints..(k + 1) * npoints];
            let mv_k = &mv[k * npoints..(k + 1) * npoints];
            let ref_infos = reduced_gaussian_fill_uv_batch(
                &mut u_ref,
                &mut v_ref,
                Some(mu_k),
                Some(mv_k),
                1,
                &pl,
                &colat,
                None,
                &opts,
            )
            .unwrap();
            assert_eq!(batch_infos[k].converged, ref_infos[0].converged);
            assert_eq!(batch_infos[k].n_iter, ref_infos[0].n_iter);
            assert_eq!(batch_infos[k].n_missing, ref_infos[0].n_missing);

            let u_got = &u_batch[k * npoints..(k + 1) * npoints];
            let v_got = &v_batch[k * npoints..(k + 1) * npoints];
            for idx in 0..npoints {
                assert!(
                    (u_got[idx] - u_ref[idx]).abs() <= 1e-12,
                    "nt={nt} slice={k} idx={idx} u mismatch: {} vs {}",
                    u_got[idx],
                    u_ref[idx]
                );
                assert!(
                    (v_got[idx] - v_ref[idx]).abs() <= 1e-12,
                    "nt={nt} slice={k} idx={idx} v mismatch: {} vs {}",
                    v_got[idx],
                    v_ref[idx]
                );
            }
        }
    }
}
