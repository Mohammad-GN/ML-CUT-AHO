"""ctypes wrapper for the Stage 1 C/LAPACK/OpenBLAS float64 RK4 backend."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from .generators import ALL_GENERATORS, GeneratorSpec


GEN_NAME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(ALL_GENERATORS)}
_SO_PATH = Path(__file__).resolve().parent / "_fast_rk4.so"
_LIB: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        if not _SO_PATH.exists():
            raise FileNotFoundError(
                f"Compiled backend not found at {_SO_PATH}. "
                "Compile _fast_rk4.c with gcc -O3 -shared -fPIC ... -llapack -lopenblas -lm."
            )
        lib = ctypes.CDLL(str(_SO_PATH))
        lib.run_rk4_sector.argtypes = [
            ctypes.c_int,     # n
            ctypes.c_int,     # p
            ctypes.c_int,     # gen_id
            ctypes.c_double,  # phi
            ctypes.c_double,  # delta
            ctypes.c_double,  # l0
            ctypes.c_double,  # dt
            ctypes.c_int,     # n_steps
            ctypes.c_int,     # save_every
            ctypes.c_double,  # eta_res
            ctypes.c_int,     # max_alerts
            ctypes.POINTER(ctypes.c_double),  # M_inout
            ctypes.POINTER(ctypes.c_double),  # snapshots
            ctypes.POINTER(ctypes.c_double),  # stage_min_gaps
            ctypes.POINTER(ctypes.c_double),  # stats
            ctypes.POINTER(ctypes.c_int),     # alert_steps
            ctypes.POINTER(ctypes.c_int),     # alert_reasons
            ctypes.POINTER(ctypes.c_double),  # alert_mats
            ctypes.POINTER(ctypes.c_int),     # n_alerts_out
            ctypes.POINTER(ctypes.c_int),     # total_crossings_out
            ctypes.POINTER(ctypes.c_longlong),  # tracker_int_out[6]
            ctypes.POINTER(ctypes.c_double),    # tracker_dbl_out[4]
        ]
        lib.run_rk4_sector.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def run_rk4_sector_fast(
    m0: np.ndarray,
    p_dim: int,
    spec: GeneratorSpec,
    dt: float,
    n_steps: int,
    save_every: int,
    l0: float = 0.0,
    eta_res: float = 1e-2,
    max_alerts: int = 16,
) -> dict[str, Any]:
    """Run fixed-step RK4 on one real symmetric sector matrix via C/LAPACK."""
    if n_steps % save_every != 0:
        raise ValueError(
            f"n_steps={n_steps} must be an exact multiple of save_every={save_every}."
        )
    lib = _get_lib()
    n = int(m0.shape[0])
    n_saves = n_steps // save_every + 1
    gen_id = GEN_NAME_TO_ID[spec.name]

    m_work = np.ascontiguousarray(m0, dtype=np.float64).copy()
    snapshots = np.empty((n_saves, n, n), dtype=np.float64)
    stage_min_gaps = np.empty(4, dtype=np.float64)
    stats = np.empty(2, dtype=np.float64)
    alert_steps = np.empty(max_alerts, dtype=np.int32)
    alert_reasons = np.empty(max_alerts, dtype=np.int32)
    alert_mats = np.empty((max_alerts, n, n), dtype=np.float64)
    n_alerts_out = np.zeros(1, dtype=np.int32)
    total_crossings_out = np.zeros(1, dtype=np.int32)
    tracker_int_out = np.zeros(6, dtype=np.int64)
    tracker_dbl_out = np.zeros(4, dtype=np.float64)

    rc = int(
        lib.run_rk4_sector(
            n,
            int(p_dim),
            gen_id,
            float(spec.phi),
            float(spec.delta),
            float(l0),
            float(dt),
            int(n_steps),
            int(save_every),
            float(eta_res),
            int(max_alerts),
            m_work.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            snapshots.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            stage_min_gaps.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            stats.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            alert_steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            alert_reasons.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            alert_mats.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_alerts_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            total_crossings_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            tracker_int_out.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
            tracker_dbl_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    if rc != 0:
        raise RuntimeError(
            f"C/LAPACK RK4 backend failed with rc={rc} for gen={spec.name}, "
            f"n={n}, p={p_dim}, dt={dt}, n_steps={n_steps}."
        )

    na = int(n_alerts_out[0])
    alerts = [
        {
            "step": int(alert_steps[k]),
            "ell_start": float(l0 + int(alert_steps[k]) * dt),
            "ell_end": float(l0 + (int(alert_steps[k]) + 1) * dt),
            "reason": int(alert_reasons[k]),
            "mat_start": alert_mats[k].copy(),
        }
        for k in range(na)
    ]

    return {
        "m_final": m_work,
        "snapshots": snapshots,
        "min_stage_gap_all": float(stage_min_gaps[0]),
        "min_stage_gap_coupled": float(stage_min_gaps[1]),
        "min_stage_gap_ell": float(stage_min_gaps[2]),
        "min_stage_signed_qp": float(stage_min_gaps[3]),
        "max_eta_norm": float(stats[0]),
        "final_signed_qp": float(stats[1]),
        "total_crossings": int(total_crossings_out[0]),
        "alerts": alerts,
        "tracker_diagnostics": {
            "rr_hits": int(tracker_int_out[0]),
            "rr_refreshes": int(tracker_int_out[1]),
            "rr_fallbacks_full": int(tracker_int_out[2]),
            "weyl_hits": int(tracker_int_out[3]),
            "weyl_refreshes": int(tracker_int_out[4]),
            "max_active_m": int(tracker_int_out[5]),
            "max_accepted_rho": float(tracker_dbl_out[0]),
            "max_rejected_rho": float(tracker_dbl_out[1]),
            "max_vu_ref": float(tracker_dbl_out[2]),
            "max_step_gap_speed_bound": float(tracker_dbl_out[3]),
        },
    }
