//! Regression tests using a counting global allocator to ensure `fill_batch`
//! reuses per-worker workspaces instead of allocating scratch buffers per slice.

use std::alloc::{GlobalAlloc, Layout, System};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};

use skyborn_gridfill::{
    FillMethod, GridFillOptions, InitMode, MaxIterSpec, ReducedGridFillPlan, SphericalGridFillPlan,
    ToleranceSpec,
};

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
