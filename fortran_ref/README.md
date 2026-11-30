# Legacy Fortran / C / Cython Reference Archive (`fortran_ref/`)

This directory preserves a read-only archival copy of the original `skyborn-backend` `0.1.x` Fortran (F77/F90), C F2PY/extension wrappers, Cython (`_gridfill.pyx`), `.pyf` signature files, `meson.build` definitions, and `setup.py` build scripts (with full git history preserved at tag `v0.1.0`).

It is excluded from Pure-Rust binary wheels and source distributions via `[tool.maturin] exclude` in `pyproject.toml`.

## Archived Modules to Pure-Rust Crate Mapping (19 Modules)

| Legacy Archive Path (`fortran_ref/`) | Pure-Rust Crate (`rust/`) | Python Shim (`src/skybornbackend/`) |
| :--- | :--- | :--- |
| `gridfill/_gridfill.pyx`, `gridfill/meson.build` | `rust/skyborn-gridfill` | `gridfill/_gridfill.py` |
| `interp/regrid_module.c`, `interp/fortran/linint2*`, `linmsg_dp.f90`, `moc_loops.pyf` | `rust/skyborn-interp` | `interp/regrid.py` |
| `interp/vinth2p_kernels_module.c`, `interp/fortran/vinth2p_kernels*` | `rust/skyborn-interp` | `interp/fortran/vinth2p_kernels.py` |
| `interp/int2p_kernels_module.c`, `interp/fortran/int2p_kernels*` | `rust/skyborn-interp` | `interp/fortran/int2p_kernels.py` |
| `interp/isentropic_kernels_module.c`, `interp/fortran/isentropic_kernels*` | `rust/skyborn-interp` | `interp/fortran/isentropic_kernels.py` |
| `interp/grid2triple_module.c`, `interp/fortran/grid2triple*` | `rust/skyborn-interp` | `interp/fortran/grid2triple.py` |
| `interp/triple2grid_module.c`, `interp/fortran/triple2grid*` | `rust/skyborn-interp` | `interp/fortran/triple2grid.py` |
| `interp/rcm2points_module.c`, `interp/fortran/rcm2points*`, `rcm_geodesy.f90` | `rust/skyborn-interp` | `interp/fortran/rcm2points.py` |
| `interp/rcm2rgrid_module.c`, `interp/fortran/rcm2rgrid*`, `rcm_geodesy.f90` | `rust/skyborn-interp` | `interp/fortran/rcm2rgrid.py` |
| `calc/causality/` (`causality_core*`) | `rust/skyborn-stats` | `calc/causality/_causality_core.py` |
| `calc/mann_kendall/` (`mann_kendall_core*`) | `rust/skyborn-stats` | `calc/mann_kendall/mann_kendall_core.py` |
| `calc/filter/` (`_lanczos_core*`) | `rust/skyborn-dynamics` | `calc/filter/_lanczos_core.py` |
| `calc/geostrophic/` (`geostrophicwind_module.c`, `z2geouv*`) | `rust/skyborn-dynamics` | `calc/geostrophic/geostrophicwind.py` |
| `calc/troposphere/` (`tropopause_height*`, `stattrop_dp.f`, `stndAtmUS76_dp.f`) | `rust/skyborn-dynamics` | `calc/troposphere/tropopause_height.py` |
| `calc/growth_rate/` (`growth_rate_kernels*`, `qzhes.f90`, `qzit.f90`, `qzval.f90`, `epslon.f90`) | `rust/skyborn-dynamics` | `calc/growth_rate/growth_rate_kernels.py` |
| `calc/GPI/` (`tropical_cyclone_potential_intensity*`) | `rust/skyborn-thermo` | `calc/GPI/tropical_cyclone_potential_intensity.py` |
| `calc/cape/` (`cape_core*`, `cape.f90`, `cape_bindings.f90`) | `rust/skyborn-thermo` | `calc/cape/cape_core.py` |
| `calc/dcape/` (`dcape_core*`, `dcape.f90`, `dcape_bindings.f90`) | `rust/skyborn-thermo` | `calc/dcape/dcape_core.py` |
| `calc/srh/` (`srh_core*`, `srh.f90`, `srh_bindings.f90`) | `rust/skyborn-thermo` | `calc/srh/srh_core.py` |
