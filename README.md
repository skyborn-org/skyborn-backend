# skyborn-backend (`skybornbackend`)

Prebuilt Pure-Rust numerical computation kernels powering the [**Skyborn**](https://github.com/skyborn-org/Skyborn) atmospheric and climate science ecosystem.

Part of the [**Skyborn** (`skyborn-org`)](https://github.com/skyborn-org) organization.

## Included Compiled Modules

- `skybornbackend.gridfill`: Poisson spherical/rectangular gap-filling (`_gridfill`).
- `skybornbackend.interp`: Vertical hybrid/pressure/isentropic interpolation, horizontal bilinear/conserving regridding, and curvilinear-to-rectilinear kernels.
- `skybornbackend.calc`:
  - `GPI`: Potential intensity kernels (`tropical_cyclone_potential_intensity`)
  - `cape` & `dcape`: Convective and downdraft CAPE kernels
  - `causality`: Batch Liang–Kleeman information flow & AR(1) kernels
  - `filter`: Lanczos filtering kernels
  - `geostrophic`: Geostrophic wind solver (`geostrophicwind`)
  - `growth_rate`: Eady baroclinic & barotropic growth rate kernels
  - `mann_kendall`: Vectorized multidimensional Mann–Kendall & Theil–Sen kernels
  - `srh`: Storm-relative helicity kernels
  - `troposphere`: WMO tropopause height kernels

## Installation

Most users should install the high-level library instead, which pulls this package automatically:

```bash
pip install skyborn
```

## Developer Incremental Build Tips

```bash
# Run Rust workspace unit tests & doc check (uses RAM disk on macOS):
./tools/with_ramdisk.sh cargo test --release --workspace --exclude skybornbackend-py

# Build a fast incremental wheel (Thin LTO):
./tools/with_ramdisk.sh maturin build --release -m rust/skybornbackend-py/Cargo.toml

# Build a release distribution wheel (Fat LTO):
./tools/with_ramdisk.sh maturin build --profile dist -m rust/skybornbackend-py/Cargo.toml
```

## Legacy Reference Archive

The original `0.1.x` Fortran, C, and Cython reference sources (plus legacy `meson.build` and `setup.py` scripts) are archived for reference under [`fortran_ref/`](fortran_ref/README.md) (and git tag `v0.1.0`) and are excluded from binary wheels and source distributions.

## License

BSD 3-Clause License. See [LICENSE](LICENSE).
