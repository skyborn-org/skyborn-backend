from types import ModuleType
from typing import Any, overload

import numpy as np
import numpy.typing as npt

__version__: str

def _enter_worker_scope() -> None: ...
def _exit_worker_scope() -> None: ...
def _default_rayon_threads() -> int: ...
def _active_rayon_threads() -> int: ...

class SphericalPlan:
    def __init__(
        self,
        colat_rad: npt.NDArray[np.float64],
        mask: npt.NDArray[np.int32],
    ) -> None: ...
    @property
    def nlat(self) -> int: ...
    @property
    def nlon(self) -> int: ...
    @property
    def gap_radius(self) -> int: ...
    @property
    def n_missing(self) -> int: ...
    def fill(
        self,
        grids: npt.NDArray[np.floating[Any]],
        method: str = "harmonic",
        init_mode: str = "zonal_mean",
        initial_value: float = 0.0,
        tol: str | float | None = None,
        max_iter: str | int | None = None,
        omega: float | None = None,
        length_scale_rad: float | None = None,
        blend_alpha: float = 0.5,
        blend_length_rad: float = 0.05,
        return_info: bool = False,
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float64]] | list[dict[str, Any]]: ...
    def fill_uv(
        self,
        u: npt.NDArray[np.floating[Any]],
        v: npt.NDArray[np.floating[Any]],
        lon_rad: npt.NDArray[np.float64],
        method: str = "harmonic",
        init_mode: str = "zonal_mean",
        initial_value: float = 0.0,
        tol: str | float | None = None,
        max_iter: str | int | None = None,
        omega: float | None = None,
        length_scale_rad: float | None = None,
        blend_alpha: float = 0.5,
        blend_length_rad: float = 0.05,
        return_info: bool = False,
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float64]] | list[dict[str, Any]]: ...

class ReducedPlan:
    def __init__(
        self,
        pl: npt.NDArray[np.int64],
        colat_rad: npt.NDArray[np.float64],
        mask: npt.NDArray[np.int32],
    ) -> None: ...
    @property
    def nlat(self) -> int: ...
    @property
    def npoints(self) -> int: ...
    @property
    def gap_radius(self) -> int: ...
    @property
    def n_missing(self) -> int: ...
    def fill(
        self,
        grids: npt.NDArray[np.floating[Any]],
        method: str = "harmonic",
        init_mode: str = "zonal_mean",
        initial_value: float = 0.0,
        tol: str | float | None = None,
        max_iter: str | int | None = None,
        omega: float | None = None,
        length_scale_rad: float | None = None,
        blend_alpha: float = 0.5,
        blend_length_rad: float = 0.05,
        return_info: bool = False,
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float64]] | list[dict[str, Any]]: ...
    def fill_uv(
        self,
        u: npt.NDArray[np.floating[Any]],
        v: npt.NDArray[np.floating[Any]],
        lon_rad: npt.NDArray[np.float64] | None = None,
        method: str = "harmonic",
        init_mode: str = "zonal_mean",
        initial_value: float = 0.0,
        tol: str | float | None = None,
        max_iter: str | int | None = None,
        omega: float | None = None,
        length_scale_rad: float | None = None,
        blend_alpha: float = 0.5,
        blend_length_rad: float = 0.05,
        return_info: bool = False,
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float64]] | list[dict[str, Any]]: ...

class _GridfillModule(ModuleType):
    SphericalPlan: type[SphericalPlan]
    ReducedPlan: type[ReducedPlan]
    def poisson_fill_grids(
        self,
        grids: npt.NDArray[np.float64],
        masks: npt.NDArray[np.int32],
        relaxc: float,
        tolerance: float,
        itermax: int,
        cyclic: int,
        initialize_zonal: int,
        initialize_zonal_linear: int,
        initial_value: float,
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float64]]: ...
    def poisson_fill_corder(
        self,
        grids: npt.NDArray[np.floating[Any]],
        masks: npt.NDArray[np.int32] | None = None,
        relaxc: float = 0.6,
        tolerance: float = 1e-4,
        itermax: int = 500,
        cyclic: bool = True,
        init_mode: str = "zonal_mean",
        initial_value: float = 0.0,
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float64]]: ...
    def spherical_poisson_fill(
        self,
        grids: npt.NDArray[np.floating[Any]],
        colat_rad: npt.NDArray[np.float64],
        masks: npt.NDArray[np.int32] | None = None,
        omega: float | None = None,
        tolerance: float | None = None,
        itermax: int | None = None,
        init_mode: str = "zonal_mean",
        initial_value: float = 0.0,
        method: str = "harmonic",
        tol: str | float | None = None,
        max_iter: str | int | None = None,
        length_scale_rad: float | None = None,
        blend_alpha: float = 0.5,
        blend_length_rad: float = 0.05,
        return_info: bool = False,
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float64]] | list[dict[str, Any]]: ...
    def spherical_poisson_fill_uv(
        self,
        u: npt.NDArray[np.floating[Any]],
        v: npt.NDArray[np.floating[Any]],
        colat_rad: npt.NDArray[np.float64],
        lon_rad: npt.NDArray[np.float64],
        masks: npt.NDArray[np.int32] | None = None,
        masks_u: npt.NDArray[np.int32] | None = None,
        masks_v: npt.NDArray[np.int32] | None = None,
        omega: float | None = None,
        tol: str | float | None = None,
        max_iter: str | int | None = None,
        init_mode: str = "zonal_mean",
        initial_value: float = 0.0,
        method: str = "harmonic",
        length_scale_rad: float | None = None,
        blend_alpha: float = 0.5,
        blend_length_rad: float = 0.05,
        return_info: bool = False,
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float64]] | list[dict[str, Any]]: ...
    def reduced_gaussian_poisson_fill(
        self,
        grids: npt.NDArray[np.floating[Any]],
        pl: npt.NDArray[np.int64],
        colat_rad: npt.NDArray[np.float64],
        masks: npt.NDArray[np.int32] | None = None,
        omega: float | None = None,
        tolerance: float | None = None,
        itermax: int | None = None,
        init_mode: str = "zonal_mean",
        initial_value: float = 0.0,
        method: str = "harmonic",
        tol: str | float | None = None,
        max_iter: str | int | None = None,
        length_scale_rad: float | None = None,
        blend_alpha: float = 0.5,
        blend_length_rad: float = 0.05,
        return_info: bool = False,
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float64]] | list[dict[str, Any]]: ...
    def reduced_gaussian_poisson_fill_uv(
        self,
        u: npt.NDArray[np.floating[Any]],
        v: npt.NDArray[np.floating[Any]],
        pl: npt.NDArray[np.int64],
        colat_rad: npt.NDArray[np.float64],
        lon_rad: npt.NDArray[np.float64] | None = None,
        masks: npt.NDArray[np.int32] | None = None,
        masks_u: npt.NDArray[np.int32] | None = None,
        masks_v: npt.NDArray[np.int32] | None = None,
        omega: float | None = None,
        tol: str | float | None = None,
        max_iter: str | int | None = None,
        init_mode: str = "zonal_mean",
        initial_value: float = 0.0,
        method: str = "harmonic",
        length_scale_rad: float | None = None,
        blend_alpha: float = 0.5,
        blend_length_rad: float = 0.05,
        return_info: bool = False,
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float64]] | list[dict[str, Any]]: ...

class _RegridModule(ModuleType):
    def conservative_latitude_weights(
        self,
        src_lat: npt.NDArray[np.float64],
        tgt_lat: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]: ...
    def conservative_longitude_weights(
        self,
        src_lon: npt.NDArray[np.float64],
        tgt_lon: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]: ...
    def conservative_regrid(
        self,
        field: npt.NDArray[np.float64],
        lon_weights: npt.NDArray[np.float64],
        lat_weights: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]: ...
    def bilinear_regrid(
        self,
        field: npt.NDArray[np.float64],
        src_lon: npt.NDArray[np.float64],
        src_lat: npt.NDArray[np.float64],
        tgt_lon: npt.NDArray[np.float64],
        tgt_lat: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]: ...
    def bilinear_regrid_nd(
        self,
        field: npt.NDArray[np.float64],
        src_lon: npt.NDArray[np.float64],
        src_lat: npt.NDArray[np.float64],
        tgt_lon: npt.NDArray[np.float64],
        tgt_lat: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]: ...
    def nearest_neighbor_indices(
        self,
        src_lon: npt.NDArray[np.float64],
        src_lat: npt.NDArray[np.float64],
        tgt_lon: npt.NDArray[np.float64],
        tgt_lat: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.intp]: ...
    def nearest_regrid_apply(
        self,
        field: npt.ArrayLike,
        indices: npt.NDArray[np.intp],
        ntgt_lon: int,
        ntgt_lat: int,
    ) -> npt.NDArray[Any]: ...

class _CausalityModule(ModuleType):
    def liang_single(
        self,
        y1: npt.NDArray[np.float64],
        y2: npt.NDArray[np.float64],
        npt: int,
    ) -> tuple[float, float, float, float, float]: ...
    def liang_batch(
        self,
        y1: npt.NDArray[np.float64],
        y2: npt.NDArray[np.float64],
        npt: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    def ar1_filter_batch(
        self,
        innovations: npt.NDArray[np.float64],
        g: float,
        nout: int,
    ) -> npt.NDArray[np.float64]: ...

class _LanczosModule(ModuleType):
    def compute_lanczos_weights(
        self,
        cutoff_freq: float,
        nwt: int,
        pass_type: int,
    ) -> tuple[npt.NDArray[np.float64], int]: ...
    def apply_filter_1d(
        self,
        data: npt.NDArray[np.float64],
        weights: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]: ...
    def apply_filter_1d_periodic(
        self,
        data: npt.NDArray[np.float64],
        weights: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]: ...
    def apply_filter_1d_batch(
        self,
        data: npt.NDArray[np.float64],
        weights: npt.NDArray[np.float64],
        periodic: bool = False,
    ) -> npt.NDArray[np.float64]: ...
    def apply_filter_1d_batch_skipna(
        self,
        data: npt.NDArray[np.float64],
        weights: npt.NDArray[np.float64],
        boundary: str = "reflect",
        fill_value: float = ...,
        min_periods: int = 1,
    ) -> npt.NDArray[np.float64]: ...
    def apply_filter_2d(
        self,
        data: npt.NDArray[np.float64],
        weights_y: npt.NDArray[np.float64],
        weights_x: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]: ...
    def apply_filter_3d(
        self,
        data: npt.NDArray[np.float64],
        weights_z: npt.NDArray[np.float64],
        weights_y: npt.NDArray[np.float64],
        weights_x: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]: ...

class _Vinth2pModule(ModuleType):
    def dvinth2p_nodes_pa(
        self,
        dati: npt.ArrayLike,
        hbcofa: npt.ArrayLike,
        hbcofb: npt.ArrayLike,
        p0: float,
        plevo: npt.ArrayLike,
        intyp: int,
        psfc: npt.ArrayLike,
        spvl: float,
        kxtrp: int,
    ) -> npt.NDArray[np.float64]: ...
    def dvinth2p_nodes_pa_into(
        self,
        dati: npt.ArrayLike,
        dato: npt.NDArray[np.float64],
        hbcofa: npt.ArrayLike,
        hbcofb: npt.ArrayLike,
        p0: float,
        plevo: npt.ArrayLike,
        intyp: int,
        psfc: npt.ArrayLike,
        spvl: float,
        kxtrp: int,
        nlevi: int = 0,
        ncol: int = 0,
        nlevo: int = 0,
    ) -> None: ...
    def dvinth2p_ecmwf_nodes_pa(
        self,
        dati: npt.ArrayLike,
        hbcofa: npt.ArrayLike,
        hbcofb: npt.ArrayLike,
        p0: float,
        plevo: npt.ArrayLike,
        intyp: int,
        psfc: npt.ArrayLike,
        spvl: float,
        kxtrp: int,
        varflg: int,
        tbot: npt.ArrayLike,
        phis: npt.ArrayLike,
    ) -> npt.NDArray[np.float64]: ...
    def dvinth2p_ecmwf_nodes_pa_into(
        self,
        dati: npt.ArrayLike,
        dato: npt.NDArray[np.float64],
        hbcofa: npt.ArrayLike,
        hbcofb: npt.ArrayLike,
        p0: float,
        plevo: npt.ArrayLike,
        intyp: int,
        psfc: npt.ArrayLike,
        spvl: float,
        kxtrp: int,
        varflg: int,
        tbot: npt.ArrayLike,
        phis: npt.ArrayLike,
        nlevi: int = 0,
        ncol: int = 0,
        nlevo: int = 0,
    ) -> None: ...
    def ddelta_pressure_hybrid_pa(
        self,
        psfc: npt.ArrayLike,
        hbcofa: npt.ArrayLike,
        hbcofb: npt.ArrayLike,
        p0: float,
        nlevo: int = 0,
        ncol: int = 0,
        nlev: int = 0,
    ) -> npt.NDArray[np.float64]: ...
    def ddelta_pressure_hybrid_pa_into(
        self,
        psfc: npt.ArrayLike,
        dph: npt.NDArray[np.float64],
        hbcofa: npt.ArrayLike,
        hbcofb: npt.ArrayLike,
        p0: float,
        nlevo: int = 0,
        ncol: int = 0,
        nlev: int = 0,
    ) -> None: ...
    def dpressure_at_hybrid_levels_pa(
        self,
        psfc: npt.ArrayLike,
        hbcofa: npt.ArrayLike,
        hbcofb: npt.ArrayLike,
        p0: float,
        ncol: int = 0,
        nlev: int = 0,
    ) -> npt.NDArray[np.float64]: ...
    def dpressure_at_hybrid_levels_pa_into(
        self,
        psfc: npt.ArrayLike,
        pressure: npt.NDArray[np.float64],
        hbcofa: npt.ArrayLike,
        hbcofb: npt.ArrayLike,
        p0: float,
        ncol: int = 0,
        nlev: int = 0,
    ) -> None: ...
    def dgeopotential_height_hybrid_corder_pa_into(
        self,
        temp_flat: npt.ArrayLike,
        q_flat: npt.ArrayLike,
        z3_flat: npt.NDArray[np.float64],
        psfc: npt.ArrayLike,
        phis: npt.ArrayLike,
        hyai: npt.ArrayLike,
        hybi: npt.ArrayLike,
        p0: float,
        nouter: int = 0,
        nlev: int = 0,
        ninner: int = 0,
    ) -> None: ...
    def dsigma2hybrid_nodes(
        self,
        dati: npt.ArrayLike,
        sigmai: npt.ArrayLike,
        sigmao: npt.ArrayLike,
        intyp: int,
        spvl: float,
        nlevo: int = 0,
        nlevi: int = 0,
        ncol: int = 0,
    ) -> npt.NDArray[np.float64]: ...
    def dsigma2hybrid_nodes_into(
        self,
        dati: npt.ArrayLike,
        dato: npt.NDArray[np.float64],
        sigmai: npt.ArrayLike,
        sigmao: npt.ArrayLike,
        intyp: int,
        spvl: float,
        nlevo: int = 0,
        nlevi: int = 0,
        ncol: int = 0,
    ) -> None: ...
    def dsigma2hybrid_nodes_corder_into(
        self,
        dati_flat: npt.ArrayLike,
        dato_flat: npt.NDArray[np.float64],
        sigmai: npt.ArrayLike,
        hyam: npt.ArrayLike,
        hybm: npt.ArrayLike,
        p0: float,
        psfc: npt.ArrayLike,
        intyp: int,
        spvl: float,
        nouter: int,
        ninner: int,
        nlevo: int,
        nlevi: int = 0,
    ) -> None: ...
    def dvinth2p_nodes_corder_pa_into(
        self,
        dati_flat: npt.ArrayLike,
        dato_flat: npt.NDArray[np.float64],
        hbcofa: npt.ArrayLike,
        hbcofb: npt.ArrayLike,
        p0: float,
        plevo: npt.ArrayLike,
        intyp: int,
        psfc: npt.ArrayLike,
        spvl: float,
        kxtrp: int,
        nouter: int,
        ninner: int,
    ) -> None: ...
    def dvinth2p_ecmwf_nodes_corder_pa_into(
        self,
        dati_flat: npt.ArrayLike,
        dato_flat: npt.NDArray[np.float64],
        hbcofa: npt.ArrayLike,
        hbcofb: npt.ArrayLike,
        p0: float,
        plevo: npt.ArrayLike,
        intyp: int,
        psfc: npt.ArrayLike,
        spvl: float,
        kxtrp: int,
        nouter: int,
        ninner: int,
        varflg: int,
        tbot: npt.ArrayLike,
        phis: npt.ArrayLike,
    ) -> None: ...
    def delta_pressure_hybrid_nd(
        self,
        ps: npt.ArrayLike,
        hyai: npt.ArrayLike,
        hybi: npt.ArrayLike,
        p0: float = 1.0,
        lev_axis: int = 0,
        out: npt.NDArray[Any] | None = None,
    ) -> npt.NDArray[Any]: ...
    def geopotential_height_hybrid_nd(
        self,
        t: npt.ArrayLike,
        q: npt.ArrayLike,
        ps: npt.ArrayLike,
        phis: npt.ArrayLike,
        hyai: npt.ArrayLike,
        hybi: npt.ArrayLike,
        p0: float = 1.0,
        lev_axis: int = 0,
        return_geopotential: bool = False,
        gravity: float = 9.80665,
        out: npt.NDArray[Any] | None = None,
    ) -> npt.NDArray[Any]: ...
    def hybrid_hydrostatic_nd(
        self,
        t: npt.ArrayLike,
        q: npt.ArrayLike,
        ps: npt.ArrayLike,
        phis: npt.ArrayLike,
        hyai: npt.ArrayLike,
        hybi: npt.ArrayLike,
        p0: float = 1.0,
        lev_axis: int = 0,
        return_geopotential: bool = False,
        gravity: float = 9.80665,
    ) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]: ...
    def interp_hybrid_to_pressure_nd(
        self,
        data: npt.ArrayLike,
        ps: npt.ArrayLike,
        hyam: npt.ArrayLike,
        hybm: npt.ArrayLike,
        new_levels: npt.ArrayLike,
        p0: float = 1.0,
        lev_axis: int = 0,
        intyp: int = 1,
        kxtrp: bool = False,
        spvl: float | None = None,
        ecmwf: bool = False,
        tbot: npt.ArrayLike | None = None,
        phis: npt.ArrayLike | None = None,
        varflg: int = 0,
        out: npt.NDArray[Any] | None = None,
    ) -> npt.NDArray[Any]: ...
    def interp_hybrid_to_pressure_reduce_nd(
        self,
        data: npt.ArrayLike,
        ps: npt.ArrayLike,
        hyam: npt.ArrayLike,
        hybm: npt.ArrayLike,
        new_levels: npt.ArrayLike,
        p0: float = 1.0,
        lev_axis: int = -1,
        reduce_axis: int = 1,
        reduction: str = "sum",
        intyp: int = 1,
        kxtrp: bool = False,
        spvl: float | None = None,
    ) -> npt.NDArray[Any]: ...

class _Int2pModule(ModuleType):
    def dinterp_pressure_1d(
        self,
        ppin: npt.ArrayLike,
        xxin: npt.ArrayLike,
        ppout: npt.ArrayLike,
        linlog: int,
        xmsg: float,
    ) -> tuple[npt.NDArray[np.float64], int]: ...
    def interp_pressure_nd(
        self,
        pin: npt.ArrayLike,
        xin: npt.ArrayLike,
        pout: npt.ArrayLike,
        lev_axis: int = 0,
        linlog: int = 1,
        spvl: float | None = None,
        out: npt.NDArray[Any] | None = None,
    ) -> npt.NDArray[Any]: ...

class _IsentropicModule(ModuleType):
    def dinterp_to_isentropic_corder_into(
        self,
        data_flat: npt.ArrayLike,
        temp_flat: npt.ArrayLike,
        pressure_flat: npt.ArrayLike,
        theta_levels: npt.ArrayLike,
        output_flat: npt.NDArray[np.float64],
        p0: float,
        kappa: float,
        spvl: float,
        kxtrp: int,
        nouter: int,
        nlev: int,
        ninner: int,
    ) -> None: ...
    def interp_to_isentropic_nd(
        self,
        data: npt.ArrayLike,
        temperature: npt.ArrayLike,
        pressure: npt.ArrayLike,
        theta_levels: npt.ArrayLike,
        lev_axis: int = 0,
        p0: float = 100000.0,
        kappa: float = 0.2854,
        extrapolate: bool | int = False,
        spvl: float | None = None,
        out: npt.NDArray[Any] | None = None,
    ) -> npt.NDArray[Any]: ...

class _TripleModule(ModuleType):
    def grid2triple(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        z: npt.ArrayLike,
        zmsg: float,
    ) -> tuple[npt.NDArray[np.float64], int]: ...
    def triple2grid1(
        self,
        xi: npt.ArrayLike,
        yi: npt.ArrayLike,
        zi: npt.ArrayLike,
        gx: npt.ArrayLike,
        gy: npt.ArrayLike,
        zmsg: float | None = None,
        domain: float | None = None,
        method: int | None = None,
        distmx: float | None = None,
    ) -> npt.NDArray[np.float64]: ...
    def triple2grid1_batch(
        self,
        xi: npt.ArrayLike,
        yi: npt.ArrayLike,
        zi: npt.ArrayLike,
        gx: npt.ArrayLike,
        gy: npt.ArrayLike,
        zmsg: float | None = None,
        domain: float | None = None,
        method: int | None = None,
        distmx: float | None = None,
    ) -> npt.NDArray[np.float64]: ...

class _RcmModule(ModuleType):
    def drcm2points(
        self,
        lat2d: npt.ArrayLike,
        lon2d: npt.ArrayLike,
        fi: npt.ArrayLike,
        lat1d: npt.ArrayLike,
        lon1d: npt.ArrayLike,
        xmsg: float = -99.0,
        opt: int = 0,
    ) -> npt.NDArray[np.float64]: ...
    def drcm2rgrid(
        self,
        lat2d: npt.ArrayLike,
        lon2d: npt.ArrayLike,
        fi: npt.ArrayLike,
        lat1d: npt.ArrayLike,
        lon1d: npt.ArrayLike,
        xmsg: float = -99.0,
        ncrit: int = 1,
        opt: int = 1,
    ) -> npt.NDArray[np.float64]: ...
    def drgrid2rcm(
        self,
        lat1d: npt.ArrayLike,
        lon1d: npt.ArrayLike,
        fi: npt.ArrayLike,
        lat2d: npt.ArrayLike,
        lon2d: npt.ArrayLike,
        xmsg: float = -99.0,
        ncrit: int = 1,
        opt: int = 1,
    ) -> npt.NDArray[np.float64]: ...
    def drcm2points_corder(
        self,
        lat2d: npt.ArrayLike,
        lon2d: npt.ArrayLike,
        fi: npt.ArrayLike,
        lat1d: npt.ArrayLike,
        lon1d: npt.ArrayLike,
        xmsg: float | None = None,
        opt: int = 0,
    ) -> npt.NDArray[np.float64]: ...
    def drcm2rgrid_corder(
        self,
        lat2d: npt.ArrayLike,
        lon2d: npt.ArrayLike,
        fi: npt.ArrayLike,
        lat1d: npt.ArrayLike,
        lon1d: npt.ArrayLike,
        xmsg: float | None = None,
        ncrit: int = 1,
        opt: int = 1,
    ) -> npt.NDArray[np.float64]: ...
    def drgrid2rcm_corder(
        self,
        lat1d: npt.ArrayLike,
        lon1d: npt.ArrayLike,
        fi: npt.ArrayLike,
        lat2d: npt.ArrayLike,
        lon2d: npt.ArrayLike,
        xmsg: float | None = None,
        ncrit: int = 1,
        opt: int = 1,
    ) -> npt.NDArray[np.float64]: ...

class _MannKendallModule(ModuleType):
    def mk_score_var_batch(
        self,
        data: npt.ArrayLike,
        modified: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    def sen_slope_batch(
        self,
        data: npt.ArrayLike,
    ) -> npt.NDArray[np.float64]: ...
    def grouped_sen_slope_batch(
        self,
        data: npt.ArrayLike,
        period: int,
    ) -> npt.NDArray[np.float64]: ...
    def grouped_correlated_stats_batch(
        self,
        data: npt.ArrayLike,
        period: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]: ...
    def partial_stats_batch(
        self,
        response: npt.ArrayLike,
        covariate: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    def partial_stats_sen_batch(
        self,
        response: npt.ArrayLike,
        covariate: npt.ArrayLike,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]: ...
    def mk_score_var_sen_batch(
        self,
        data: npt.ArrayLike,
        modified: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    def mk_yue_wang_score_var_sen_batch(
        self,
        data: npt.ArrayLike,
        lag: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    def mk_hamed_rao_score_var_sen_batch(
        self,
        data: npt.ArrayLike,
        interval: float,
        lag: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    def mk_batch_v2(
        self,
        data: npt.ArrayLike,
        test_kind: int,
        method_kind: int,
        z_crit: float,
        period: int = 1,
        lag: int | None = None,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.bool_],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]: ...
    def mk_grouped_batch_v2(
        self,
        data: npt.ArrayLike,
        test_kind: int,
        method_kind: int,
        z_crit: float,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.bool_],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]: ...
    def mk_partial_batch_v2(
        self,
        response: npt.ArrayLike,
        covariate: npt.ArrayLike,
        method_kind: int,
        z_crit: float,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.bool_],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]: ...

class _GpiModule(ModuleType):
    def calculate_pi_gridded_data(
        self,
        sst_in: npt.ArrayLike,
        psl_in: npt.ArrayLike,
        pressure_levels: npt.ArrayLike,
        temp_in: npt.ArrayLike,
        mixing_ratio_in: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], int]: ...
    def calculate_pi_gridded_with_missing(
        self,
        sst_in: npt.ArrayLike,
        psl_in: npt.ArrayLike,
        pressure_levels: npt.ArrayLike,
        temp_in: npt.ArrayLike,
        mixing_ratio_in: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], int]: ...
    def calculate_pi_gridded_diagnostics(
        self,
        sst_in: npt.ArrayLike,
        psl_in: npt.ArrayLike,
        pressure_levels: npt.ArrayLike,
        temp_in: npt.ArrayLike,
        mixing_ratio_in: npt.ArrayLike,
        outflow_source_flag: int = 0,
        ckcd_in: float = 0.9,
    ) -> tuple[
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        int,
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        float,
    ]: ...
    def calculate_pi_gridded_diagnostics_with_missing(
        self,
        sst_in: npt.ArrayLike,
        psl_in: npt.ArrayLike,
        pressure_levels: npt.ArrayLike,
        temp_in: npt.ArrayLike,
        mixing_ratio_in: npt.ArrayLike,
        outflow_source_flag: int = 0,
        ckcd_in: float = 0.9,
    ) -> tuple[
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        int,
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        float,
    ]: ...
    def calculate_pi_single_profile(
        self,
        sst_in: float,
        psl_in: float,
        pressure_levels: npt.ArrayLike,
        temp_in: npt.ArrayLike,
        mixing_ratio_in: npt.ArrayLike,
        actual_levels: int,
    ) -> tuple[float, float, int]: ...
    def calculate_pi_profile_diagnostics(
        self,
        sst_in: float,
        psl_in: float,
        pressure_levels: npt.ArrayLike,
        temp_in: npt.ArrayLike,
        mixing_ratio_in: npt.ArrayLike,
        actual_levels: int,
        outflow_source_flag: int = 0,
        ckcd_in: float = 0.9,
    ) -> tuple[float, float, int, float, float, float, float, float, float]: ...
    def calculate_pi_4d_data(
        self,
        sst_in: npt.ArrayLike,
        psl_in: npt.ArrayLike,
        pressure_levels: npt.ArrayLike,
        temp_in: npt.ArrayLike,
        mixing_ratio_in: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], int]: ...
    def calculate_pi_4d_with_missing(
        self,
        sst_in: npt.ArrayLike,
        psl_in: npt.ArrayLike,
        pressure_levels: npt.ArrayLike,
        temp_in: npt.ArrayLike,
        mixing_ratio_in: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], int]: ...
    def calculate_pi_4d_diagnostics(
        self,
        sst_in: npt.ArrayLike,
        psl_in: npt.ArrayLike,
        pressure_levels: npt.ArrayLike,
        temp_in: npt.ArrayLike,
        mixing_ratio_in: npt.ArrayLike,
        outflow_source_flag: int = 0,
        ckcd_in: float = 0.9,
    ) -> tuple[
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        int,
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        float,
    ]: ...
    def calculate_pi_4d_diagnostics_with_missing(
        self,
        sst_in: npt.ArrayLike,
        psl_in: npt.ArrayLike,
        pressure_levels: npt.ArrayLike,
        temp_in: npt.ArrayLike,
        mixing_ratio_in: npt.ArrayLike,
        outflow_source_flag: int = 0,
        ckcd_in: float = 0.9,
    ) -> tuple[
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        int,
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        float,
    ]: ...
    def cape(
        self,
        parcel_temp: float,
        parcel_mixing_ratio: float,
        parcel_pressure: float,
        temp_profile: npt.ArrayLike,
        mixing_ratio_profile: npt.ArrayLike,
        pressure_profile: npt.ArrayLike,
        num_points: int,
        buoyancy_param: float,
    ) -> tuple[float, float, float, int]: ...

class _CapeModule(ModuleType):
    def cape_profile(
        self,
        pressure: npt.ArrayLike,
        temperature: npt.ArrayLike,
        dewpoint: npt.ArrayLike,
    ) -> tuple[float, float, float, float]: ...
    def cape_grid(
        self,
        pressure: npt.ArrayLike,
        temperature: npt.ArrayLike,
        dewpoint: npt.ArrayLike,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]: ...
    def parcel_profile(
        self,
        pressure: npt.ArrayLike,
        temperature: npt.ArrayLike,
        dewpoint: npt.ArrayLike,
    ) -> npt.NDArray[np.float64]: ...
    def parcel_profile_grid(
        self,
        pressure: npt.ArrayLike,
        temperature: npt.ArrayLike,
        dewpoint: npt.ArrayLike,
    ) -> npt.NDArray[np.float64]: ...
    def most_unstable_parcel(
        self,
        pressure: npt.ArrayLike,
        temperature: npt.ArrayLike,
        dewpoint: npt.ArrayLike,
        depth: float = 300.0,
    ) -> tuple[float, float, float, int]: ...
    def most_unstable_parcel_grid(
        self,
        pressure: npt.ArrayLike,
        temperature: npt.ArrayLike,
        dewpoint: npt.ArrayLike,
        depth: float = 300.0,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int32],
    ]: ...
    def mucape_profile(
        self,
        pressure: npt.ArrayLike,
        temperature: npt.ArrayLike,
        dewpoint: npt.ArrayLike,
        depth: float = 300.0,
    ) -> tuple[float, float, float, float]: ...
    def mucape_grid(
        self,
        pressure: npt.ArrayLike,
        temperature: npt.ArrayLike,
        dewpoint: npt.ArrayLike,
        depth: float = 300.0,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]: ...

class _DcapeModule(ModuleType):
    def dcape_profile(
        self,
        pressure: npt.ArrayLike,
        temperature: npt.ArrayLike,
        dewpoint: npt.ArrayLike,
    ) -> float: ...
    def dcape_grid(
        self,
        pressure: npt.ArrayLike,
        temperature: npt.ArrayLike,
        dewpoint: npt.ArrayLike,
    ) -> npt.NDArray[np.float64]: ...

class _SrhModule(ModuleType):
    def srh_profile(
        self,
        height: npt.ArrayLike,
        u: npt.ArrayLike,
        v: npt.ArrayLike,
        depth: float,
        bottom: float = 0.0,
        storm_u: float = 0.0,
        storm_v: float = 0.0,
    ) -> tuple[float, float, float]: ...
    def srh_grid(
        self,
        height: npt.ArrayLike,
        u: npt.ArrayLike,
        v: npt.ArrayLike,
        depth: float,
        bottom: float = 0.0,
        storm_u: float = 0.0,
        storm_v: float = 0.0,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

class _GeostrophicModule(ModuleType):
    @overload
    def z2geouv(
        self,
        z: npt.ArrayLike,
        zmsg: float,
        glon: npt.ArrayLike,
        glat: npt.ArrayLike,
        iopt: int,
        *,
        nlat: int | None = None,
        mlon: int | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    @overload
    def z2geouv(
        self,
        z: npt.ArrayLike,
        nlat: int,
        mlon: int,
        zmsg: float,
        glon: npt.ArrayLike,
        glat: npt.ArrayLike,
        iopt: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    @overload
    def z2geouv_3d(
        self,
        z: npt.ArrayLike,
        zmsg: float,
        glon: npt.ArrayLike,
        glat: npt.ArrayLike,
        iopt: int,
        *,
        nlat: int | None = None,
        mlon: int | None = None,
        n3rd: int | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    @overload
    def z2geouv_3d(
        self,
        z: npt.ArrayLike,
        nlat: int,
        mlon: int,
        n3rd: int,
        zmsg: float,
        glon: npt.ArrayLike,
        glat: npt.ArrayLike,
        iopt: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    @overload
    def z2geouv_4d(
        self,
        z: npt.ArrayLike,
        zmsg: float,
        glon: npt.ArrayLike,
        glat: npt.ArrayLike,
        iopt: int,
        *,
        nlat: int | None = None,
        mlon: int | None = None,
        n3rd: int | None = None,
        n4th: int | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    @overload
    def z2geouv_4d(
        self,
        z: npt.ArrayLike,
        nlat: int,
        mlon: int,
        n3rd: int,
        n4th: int,
        zmsg: float,
        glon: npt.ArrayLike,
        glat: npt.ArrayLike,
        iopt: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    @overload
    def zuvnew(
        self,
        z: npt.ArrayLike,
        zmsg: float,
        glon: npt.ArrayLike,
        glat: npt.ArrayLike,
        iopt: int,
        *,
        nlat: int | None = None,
        mlon: int | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    @overload
    def zuvnew(
        self,
        z: npt.ArrayLike,
        nlat: int,
        mlon: int,
        zmsg: float,
        glon: npt.ArrayLike,
        glat: npt.ArrayLike,
        iopt: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    @overload
    def z2guv(
        self,
        z: npt.ArrayLike,
        zmsg: float,
        glon: npt.ArrayLike,
        glat: npt.ArrayLike,
        iopt: int,
        *,
        nlat: int | None = None,
        mlon: int | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    @overload
    def z2guv(
        self,
        z: npt.ArrayLike,
        nlat: int,
        mlon: int,
        zmsg: float,
        glon: npt.ArrayLike,
        glat: npt.ArrayLike,
        iopt: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

class _TroposphereModule(ModuleType):
    def tropopause_grid_2d(
        self,
        nlevm: int,
        pfull: npt.ArrayLike,
        tfull: npt.ArrayLike,
        tmsg: float,
        lapsec: float,
        punit: int,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int32],
        npt.NDArray[np.float64],
        npt.NDArray[np.bool_],
    ]: ...
    def tropopause_grid_3d(
        self,
        nlevm: int,
        pfull: npt.ArrayLike,
        tfull: npt.ArrayLike,
        tmsg: float,
        lapsec: float,
        punit: int,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int32],
        npt.NDArray[np.float64],
        npt.NDArray[np.bool_],
    ]: ...
    def tropopause_grid_4d(
        self,
        nlevm: int,
        pfull: npt.ArrayLike,
        tfull: npt.ArrayLike,
        tmsg: float,
        lapsec: float,
        punit: int,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int32],
        npt.NDArray[np.float64],
        npt.NDArray[np.bool_],
    ]: ...
    def tropopause_grid_c_order(
        self,
        tfull: npt.ArrayLike,
        pfull: npt.ArrayLike,
        lev_axis: int = -1,
        tmsg: float = -999.0,
        lapsec: float = 2.0,
        punit: int = 0,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int32],
        npt.NDArray[np.float64],
        npt.NDArray[np.bool_],
    ]: ...
    def tropopause_profile_1d(
        self,
        nlevm: int,
        pfull: npt.ArrayLike,
        tfull: npt.ArrayLike,
        tmsg: float,
        lapsec: float,
        punit: int,
    ) -> tuple[float, float, int, float, bool]: ...

class _GrowthRateModule(ModuleType):
    def dbarot_growth_rate_1d(
        self,
        lat: npt.ArrayLike,
        u: npt.ArrayLike,
    ) -> tuple[float, int]: ...
    def dbaroc_growth_rate_1d(
        self,
        u: npt.ArrayLike,
        theta: npt.ArrayLike,
        pressure: npt.ArrayLike,
        temperature: npt.ArrayLike,
        f_cor: float,
        beta: float,
        smooth_window: int,
        wavenumber_mode: int,
        wavenumber_count: int,
        zonal_length: float,
    ) -> tuple[float, int]: ...
    def dbaroc_growth_rate_profiles(
        self,
        u_input: npt.ArrayLike,
        temperature_input: npt.ArrayLike,
        source_pressure: npt.ArrayLike,
        target_pressure: npt.ArrayLike,
        f_cor: npt.ArrayLike,
        beta: npt.ArrayLike,
        interp_kind: int,
        smooth_window: int,
        wavenumber_mode: int,
        wavenumber_count: int,
        zonal_length: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]: ...

gridfill: _GridfillModule
regrid: _RegridModule
causality: _CausalityModule
lanczos: _LanczosModule
vinth2p: _Vinth2pModule
int2p: _Int2pModule
isentropic: _IsentropicModule
triple: _TripleModule
rcm: _RcmModule
mann_kendall: _MannKendallModule
gpi: _GpiModule
cape: _CapeModule
dcape: _DcapeModule
srh: _SrhModule
geostrophic: _GeostrophicModule
troposphere: _TroposphereModule
growth_rate: _GrowthRateModule
