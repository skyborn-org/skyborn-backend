<h1 align="center">skyborn-backend (<code>skybornbackend</code>)</h1>

<p align="center">
  <strong>Pure-Rust numerical computation kernels powering the <a href="https://github.com/skyborn-org/Skyborn">Skyborn</a> atmospheric and climate science ecosystem</strong>
</p>

<p align="center">
  Part of the <a href="https://github.com/skyborn-org"><strong>Skyborn</strong> (<code>skyborn-org</code>)</a> ecosystem.
</p>

---

## Why `skyborn-backend`?

- **Pure-Rust Cargo Workspace (v0.2.1)**: Compiled with **PyO3 0.30** + **maturin** (`--profile dist`, Fat LTO) into a single self-contained `_backend_rs` binary extension with zero `gfortran` / `libgfortran` / OpenBLAS / Cython runtime dependencies (`numpy>=1.24.0` only).
- **Prebuilt Cross-Platform Wheels (Python 3.9–3.15)**: Distributed for Linux (`manylinux2014 x86_64`), macOS (`arm64` & `x86_64`), and Windows (`win_amd64`).
- **Zero-Copy NumPy & Adaptive GIL Detach**: Supports native `float32` and `float64` C-contiguous and Fortran-order strides, automatically releasing the Python GIL (`maybe_detach`) and dispatching `rayon` work-stealing parallelism for workloads with `>= 16,384` scalar elements.
- **Exact Legacy Parity + Modern Spherical Solvers**: Preserves numerical parity with legacy `0.1.0` Fortran/C/Cython kernels while adding spherical-metric conservative gap filling (`SphericalPlan`, `ReducedPlan`, 3D Cartesian vector wind filling), fused `mk_batch_v2` trend kernels, and N-D hybrid-sigma vertical interpolation.

---

## Architecture & Cargo Workspace

<p align="center">
  <img src="assets/skyborn_backend_architecture.svg" alt="skyborn-backend Pure-Rust Workspace &amp; Python Extension Architecture" width="880"/>
</p>

| Workspace Crate (`rust/`) | Python Modules (`src/skybornbackend/`) | Core Capabilities |
| :--- | :--- | :--- |
| `skyborn-core` | `—` | Shared `BackendFloat` (`f32`/`f64`) traits, `PAR_WORK_THRESHOLD = 16,384` |
| `skyborn-gridfill` | `gridfill._gridfill` | Planar Poisson SOR (`poisson_fill_corder`), `SphericalPlan` (Harmonic, Biharmonic, Screened, Blend), `ReducedPlan`, 3D Cartesian UV fill |
| `skyborn-interp` | `interp.regrid`, `interp.fortran.*` | Hybrid-sigma (`vinth2p`, `interp_hybrid_to_pressure_nd`), pressure (`int2p`), isentropic, bilinear & conservative regridding, `rcm2rgrid`, `triple2grid` |
| `skyborn-stats` | `calc.mann_kendall`, `calc.causality`, `calc.filter` | Mann–Kendall (`mk_batch_v2`, Sen's slope, Hamed–Rao, Yue–Wang, partial & seasonal), Liang–Kleeman information flow, Lanczos 1D/2D/3D |
| `skyborn-thermo` | `calc.GPI`, `calc.cape`, `calc.dcape`, `calc.srh` | Emanuel tropical cyclone potential intensity (GPI), CAPE/CIN/MUCAPE, downdraft DCAPE, storm-relative helicity (SRH) |
| `skyborn-dynamics` | `calc.geostrophic`, `calc.troposphere`, `calc.growth_rate` | Geostrophic wind (`z2geouv` 2D–4D), WMO tropopause height, Eady baroclinic QZ & barotropic growth rates |
| `skybornbackend-py` | `_backend_rs` + `_backend_rs.pyi` | Unified PyO3 FFI bridge exposing 17 `sys.modules` submodules with typed `.pyi` stubs |

---

## Observed Performance Benchmarks

All benchmarks below were measured on **Apple M5 (`arm64`, 10 CPUs, 32 GB RAM)** after warmup using median wall time. Current `skyborn-backend==0.2.1`, `tcpyPI==1.5.0`, and `pymannkendall==1.4.3` ran under Python `3.13.18` (`numpy==2.5.5`); baseline `skyborn-backend==0.1.0` wheels ran under Python `3.12.16` (`numpy==2.5.5`).

<p align="center">
  <img src="assets/skyborn_backend_benchmark.svg" alt="skyborn-backend v0.2.1 Observed Pure-Rust Performance Benchmarks" width="880"/>
</p>

### 1. vs. External Scientific Python / Numba Libraries

| Kernel & Input Shape | Baseline Package | `0.2.1` Median | Baseline Median | Speedup | Numerical Agreement |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Mann–Kendall Original `(60, 2000)` | `pymannkendall==1.4.3` | **2.59 ms** | 1,465.47 ms | **566.9×** | `z` / `τ` diff `0.0`, slope diff `1.39e−17` |
| Mann–Kendall Hamed–Rao `(60, 500)` | `pymannkendall==1.4.3` | **0.63 ms** | 400.96 ms | **633.3×** | `τ` diff `0.0`, `z` diff `7.82e−14` |
| TC GPI Gridded `(8, 32, 64)` (`2,048` profiles) | `tcpyPI==1.5.0` (loop) | **3.18 ms** | 37.45 ms | **11.76×** | `vmax` max diff `0.365 m/s` (f32 vs f64 constants) |
| TC GPI Single Profile (`8` levels) | `tcpyPI==1.5.0` | **0.0083 ms** | 0.0194 ms | **2.32×** | `vmax` diff `0.051 m/s` |

### 2. Pure-Rust `0.2.1` vs. Legacy `0.1.0` (Fortran / C / Cython)

| Kernel & Input Shape | `0.2.1` Median | `0.1.0` Median | Speedup | Max Abs Difference |
| :--- | ---: | ---: | ---: | :--- |
| `mk_score_var_sen_batch` `(60, 2000)` | **1.91 ms** | 37.69 ms | **19.73×** | `0.0` |
| `mk_hamed_rao` `(60, 2000)` | **2.43 ms** | 42.98 ms | **17.68×** | `7.28e−12` |
| `sen_slope_batch` `(60, 2000)` | **1.52 ms** | 26.69 ms | **17.61×** | `0.0` |
| `bilinear_regrid_nd` `(12, 360, 181) → (180, 91)` | **0.17 ms** | 1.74 ms | **10.38×** | `8.88e−16` |
| `gridfill_poisson` `(73, 144, 12)` | **8.47 ms** | 82.74 ms | **9.77×** | `0.0` |
| `dcape_grid` `(11, 64, 128)` | **43.88 ms** | 268.61 ms | **6.12×** | `1.85e−11` |
| `conservative_regrid` `(12, 360, 181) → (180, 91)` | **21.99 ms** | 101.57 ms | **4.62×** | `4.44e−16` |
| `cape_grid` `(11, 64, 128)` | **94.83 ms** | 424.44 ms | **4.48×** | `1.84e−10` |
| `gpi_gridded` `(8, 32, 64)` | **3.18 ms** | 12.39 ms | **3.89×** | `2.29e−5 m/s` (`vmax`) |
| `dbaroc_growth_rate_profiles` `(17, 600)` | **863.70 ms** | 2,835.54 ms | **3.28×** | `3.41e−19` |
| `tropopause_grid_3d` `(73, 144, 11)` | **0.27 ms** | 0.41 ms | **1.53×** | `1.71e−13` |
| `z2geouv_3d` `(73, 144, 12)` | **0.12 ms** | 0.12 ms | **1.00×** | `0.0` |
| `dvinth2p_nodes_pa` `(26, 10512) → 17` | 0.94 ms | 0.73 ms | 0.77× | `5.68e−14` |
| `gpi_4d` `(4, 8, 24, 48)` | 9.74 ms | 5.49 ms | 0.56× | `1.91e−5 m/s` (`vmax`) |
| `liang_batch` `(200, 1000)` | 0.44 ms | 0.21 ms | 0.47× | `3.99e−17` |
| `lanczos_2d` `(181, 360)` | 1.28 ms | 0.42 ms | 0.33× | `4.44e−16` |

> Sub-millisecond/small-batch calls (`liang_batch`, `lanczos_2d`, `dvinth2p_nodes_pa`, `gpi_4d`) reflect PyO3 array-view validation and Rayon thread-pool dispatch overhead relative to single-threaded F2PY/C calls; all outputs match to machine precision.

### 3. New `0.2.x` Capabilities (Zero-Copy C-Order & Spherical Solvers)

| Kernel & Input Shape | `0.2.1` Median | `p95` | Notes |
| :--- | ---: | ---: | :--- |
| `calculate_pi_gridded_data` `(8, 73, 144)` | **19.69 ms** | 48.54 ms | **533,941 profiles/s** (`10,512` profiles) |
| `SphericalPlan.fill` `(12, 73, 144)` | **3.73 ms** | 4.54 ms | Harmonic spherical FVM + PCG |
| `poisson_fill_corder` `(12, 73, 144)` | **8.80 ms** | 9.81 ms | Zero-copy C-order SOR |
| `interp_hybrid_to_pressure_nd` `(26, 73, 144) → 17` | **2.46 ms** | 3.03 ms | N-D hybrid-sigma vertical interpolation |

---

## Installation

Most users should install the high-level `skyborn` package, which pulls `skyborn-backend` automatically:

```bash
pip install skyborn
```

Or install the standalone Pure-Rust kernel package directly:

```bash
pip install skyborn-backend
```

---

## Quick Start

### Spherical Harmonic-Style Grid Filling (`SphericalPlan`)

```python
import numpy as np
from skybornbackend.gridfill._gridfill import SphericalPlan

nlat, nlon, nt = 73, 144, 12
colat_rad = np.linspace(0.0, np.pi, nlat)
mask = np.zeros((nlat, nlon), dtype=np.int32)
mask[30:40, 50:70] = 1

field = np.random.randn(nt, nlat, nlon)
field[:, mask != 0] = np.nan

plan = SphericalPlan(colat_rad, mask)
plan.fill(field, method="harmonic")  # in-place C-order fill across all 12 timesteps
```

### Fused Vectorized Mann–Kendall & Sen's Slope (`mk_batch_v2`)

```python
import numpy as np
from skybornbackend.calc.mann_kendall.mann_kendall_core import mk_batch_v2

# (ntime, nseries) float64 array: 60 timesteps across 2,000 grid points
data = np.random.randn(60, 2000) + np.linspace(0.0, 2.0, 60)[:, None]

# test_kind=0 (original MK), method_kind=0 (Theil-Sen), z_crit=1.95996 (alpha=0.05)
slope, h, p, z, tau, se = mk_batch_v2(data, test_kind=0, method_kind=0, z_crit=1.959963984540054)
```

### Gridded Tropical Cyclone Potential Intensity (`calculate_pi_gridded_data`)

```python
import numpy as np
from skybornbackend.calc.GPI.tropical_cyclone_potential_intensity import calculate_pi_gridded_data

plevs = np.array([1000, 925, 850, 700, 500, 300, 200, 100], dtype=np.float32)  # hPa
base_t = np.array([300.5, 295.5, 290.5, 281.0, 265.0, 240.0, 218.0, 198.0], dtype=np.float32)
base_r = np.array([0.018, 0.015, 0.012, 0.007, 0.003, 6e-4, 1e-4, 2e-5], dtype=np.float32)

sst = np.full((73, 144), 301.5, dtype=np.float32)        # K
psl = np.full((73, 144), 101000.0, dtype=np.float32)     # Pa
temp = np.broadcast_to(base_t[:, None, None], (8, 73, 144)).copy()
mixr = np.broadcast_to(base_r[:, None, None], (8, 73, 144)).copy()

pmin, vmax, err = calculate_pi_gridded_data(sst, psl, plevs, temp, mixr)
```

---

## Developer Incremental Builds

```bash
# Run Rust workspace unit tests & rustdoc checks (uses RAM disk on macOS):
./tools/with_ramdisk.sh cargo test --release --workspace --exclude skybornbackend-py

# Build a fast incremental wheel (Thin LTO):
./tools/with_ramdisk.sh maturin build --release -m rust/skybornbackend-py/Cargo.toml

# Build a release distribution wheel (Fat LTO):
./tools/with_ramdisk.sh maturin build --profile dist -m rust/skybornbackend-py/Cargo.toml
```

## Legacy Reference Archive

The original `0.1.x` Fortran, C, and Cython reference sources (plus legacy `meson.build` and `setup.py` scripts) are archived for differential testing under [`legacy/`](legacy/README.md) (and git tag `v0.1.0`) and are excluded from Pure-Rust binary wheels and source distributions via `[tool.maturin] exclude` in [`pyproject.toml`](pyproject.toml).

## License

BSD 3-Clause License. See [LICENSE](LICENSE).
