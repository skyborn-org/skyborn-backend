<h1 align="center">skyborn-backend (<code>skybornbackend</code>)</h1>

<p align="center">
  <strong>Pure-Rust numerical computation kernels powering the <a href="https://github.com/skyborn-org/Skyborn">Skyborn</a> atmospheric and climate science ecosystem</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/skyborn-backend/"><img src="https://img.shields.io/pypi/v/skyborn-backend" alt="PyPI version"/></a>
  <a href="https://pypi.org/project/skyborn-backend/"><img src="https://img.shields.io/pypi/pyversions/skyborn-backend" alt="Python versions"/></a>
  <a href="https://github.com/skyborn-org/skyborn-backend/blob/main/LICENSE"><img src="https://img.shields.io/github/license/skyborn-org/skyborn-backend" alt="License"/></a>
</p>

<p align="center">
  Part of the <a href="https://github.com/skyborn-org"><strong>Skyborn</strong> (<code>skyborn-org</code>)</a> ecosystem.
</p>

---

## Why `skyborn-backend`?

- **Pure-Rust Cargo Workspace**: Compiled with **PyO3** + **maturin** (Fat LTO) into a single self-contained `_backend_rs` binary extension with zero `gfortran` / `libgfortran` / OpenBLAS / Cython runtime dependencies (`numpy` only).
- **Prebuilt Cross-Platform Wheels (`Python 3.10+`)**: Distributed for Linux (`manylinux_2_28 x86_64` &amp; `aarch64`), macOS (`arm64` &amp; `x86_64`), and Windows (`win_amd64`).
- **Zero-Copy NumPy &amp; Adaptive GIL Detach**: Supports native `float32` and `float64` C-contiguous and Fortran-order strides, automatically releasing the Python GIL (`maybe_detach`) and dispatching `rayon` work-stealing parallelism for workloads with `>= 16,384` scalar elements.
- **Physical Parity + Modern Spherical Solvers**: Preserves numerical parity with legacy Fortran/C/Cython kernels while aligning tropical cyclone potential intensity (`GPI`) with the Emanuel `JMIN` formulation (`tcpyPI`-compatible) and adding spherical-metric conservative gap filling (`SphericalPlan`, `ReducedPlan`, 3D Cartesian vector wind filling), fused `mk_batch_v2` trend kernels, and N-D hybrid-sigma vertical interpolation.

---

## Architecture &amp; Cargo Workspace

<p align="center">
  <img src="https://raw.githubusercontent.com/skyborn-org/skyborn-backend/main/assets/skyborn_backend_architecture.svg" alt="skyborn-backend Pure-Rust Workspace &amp; Python Extension Architecture" width="880"/>
</p>

---

## Performance Benchmarks

<p align="center">
  <img src="https://raw.githubusercontent.com/skyborn-org/skyborn-backend/main/assets/skyborn_backend_benchmark.svg" alt="skyborn-backend Observed Pure-Rust Performance Benchmarks" width="880"/>
</p>

*Measured on **Apple M5** (`arm64`, 10 CPU, 32 GB RAM) comparing Pure-Rust kernels against legacy Fortran/C/Cython baselines and external Python libraries (`pymannkendall`, `tcpyPI`), including Emanuel `JMIN`-aligned gridded GPI (`1.30 ms` vs `37.44 ms`, `28.80×` faster, `5.5e−4 m/s` max `vmax` diff).*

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

The original legacy Fortran, C, and Cython reference sources (plus historical `meson.build` and `setup.py` scripts) are archived for differential testing under [`legacy/`](legacy/README.md) and are excluded from Pure-Rust binary wheels and source distributions via `[tool.maturin] exclude` in [`pyproject.toml`](pyproject.toml).

## License

BSD 3-Clause License. See [LICENSE](LICENSE).
