"""README injection, and the Monte Carlo study reproducing its committed numbers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from quant_pricing.errors import InvalidParameterError
from quant_pricing.reporting import inject, md_table
from quant_pricing.studies import (
    asian_study,
    barrier_study,
    hedging_study,
    heston_study,
    local_vol_study,
    montecarlo_study,
    numerics_study,
    sabr_study,
    svi_study,
)

ROOT = Path(__file__).resolve().parents[1]


def test_inject_replaces_only_between_markers() -> None:
    text = "intro\n<!-- X:START -->\nold\n<!-- X:END -->\noutro\n"
    out = inject(text, "X", "new")
    assert out == "intro\n<!-- X:START -->\nnew\n<!-- X:END -->\noutro\n"
    with pytest.raises(InvalidParameterError):
        inject("no markers", "X", "new")


def test_md_table_escapes_pipes() -> None:
    assert md_table(["a"], [["x|y"]]).splitlines()[-1] == "| x\\|y |"


# The studies are deterministic, but linear algebra libraries differ between platforms
# (Accelerate on macOS, OpenBLAS on Linux) in the last bits. Prices are of order 1 to 100, so
# an absolute tolerance of 1e-11 still pins every reported digit; small error values (down to
# 1e-6) are compared with it too, rather than relative to themselves.
# Fitted slopes come from logs of errors as small as 1e-5, which magnifies those last-bit
# differences (about 3e-8 relative seen on Linux vs macOS), so they get 1e-6: still far
# tighter than the two decimals the README shows.
ATOL, RTOL, SLOPE_RTOL = 1e-11, 1e-9, 1e-6


def _mismatch(
    a: object, b: object, path: str = "", tol: tuple[float, float] | None = None
) -> str | None:
    """Path of the first value that differs, or None. ``tol`` = (rtol, atol) overrides the
    defaults for every value."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return f"{path}: keys {sorted(a)} != {sorted(b)}"
        return next((m for k in a if (m := _mismatch(a[k], b[k], f"{path}.{k}", tol))), None)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: lengths {len(a)} != {len(b)}"
        return next(
            (
                m
                for i, (x, y) in enumerate(zip(a, b, strict=True))
                if (m := _mismatch(x, y, f"{path}[{i}]", tol))
            ),
            None,
        )
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return f"{path}: {a} != {b}"
        rtol, atol = tol or (SLOPE_RTOL if "slope" in path else RTOL, ATOL)
        ok = np.isclose(float(a), float(b), rtol=rtol, atol=atol, equal_nan=True)  # type: ignore[arg-type]
        return None if ok else f"{path}: {a!r} != {b!r}"
    return None if a == b else f"{path}: {a!r} != {b!r}"


def test_montecarlo_study_reproduces_the_committed_results() -> None:
    committed = json.loads((ROOT / "reports" / "montecarlo.json").read_text())
    fresh = json.loads(json.dumps(montecarlo_study.run_all()))
    assert _mismatch(fresh, committed) is None, _mismatch(fresh, committed)


def test_numerics_study_reproduces_the_committed_results() -> None:
    committed = json.loads((ROOT / "reports" / "numerics.json").read_text())
    fresh = json.loads(json.dumps(numerics_study.run_all()))
    assert _mismatch(fresh, committed) is None, _mismatch(fresh, committed)


def test_hedging_study_reproduces_the_committed_results() -> None:
    committed = json.loads((ROOT / "reports" / "hedging.json").read_text())
    fresh = json.loads(json.dumps(hedging_study.run_all()))
    assert _mismatch(fresh, committed) is None, _mismatch(fresh, committed)


# SVI and SSVI parameters come out of iterative optimisers (least squares, SLSQP) that stop
# at a tolerance, so last-bit platform differences can move them further than a closed form:
# 1e-6 relative still pins every digit the README shows (two to four decimals).
FIT_TOL = (1e-6, 1e-9)


def test_svi_study_reproduces_the_committed_results() -> None:
    committed = json.loads((ROOT / "reports" / "svi.json").read_text())
    fresh = json.loads(json.dumps(svi_study.run_all()))
    assert _mismatch(fresh, committed, tol=FIT_TOL) is None, _mismatch(
        fresh, committed, tol=FIT_TOL
    )


def test_heston_study_reproduces_the_committed_results() -> None:
    committed = json.loads((ROOT / "reports" / "heston.json").read_text())
    fresh = json.loads(json.dumps(heston_study.run_all()))
    assert _mismatch(fresh, committed, tol=FIT_TOL) is None, _mismatch(
        fresh, committed, tol=FIT_TOL
    )


def test_sabr_study_reproduces_the_committed_results() -> None:
    committed = json.loads((ROOT / "reports" / "sabr.json").read_text())
    fresh = json.loads(json.dumps(sabr_study.run_all()))
    assert _mismatch(fresh, committed, tol=FIT_TOL) is None, _mismatch(
        fresh, committed, tol=FIT_TOL
    )


def test_local_vol_study_reproduces_the_committed_results() -> None:
    committed = json.loads((ROOT / "reports" / "local_vol.json").read_text())
    fresh = json.loads(json.dumps(local_vol_study.run_all()))
    assert _mismatch(fresh, committed, tol=FIT_TOL) is None, _mismatch(
        fresh, committed, tol=FIT_TOL
    )


def test_asian_study_reproduces_the_committed_results() -> None:
    committed = json.loads((ROOT / "reports" / "asians.json").read_text())
    fresh = json.loads(json.dumps(asian_study.run_all()))
    assert _mismatch(fresh, committed) is None, _mismatch(fresh, committed)


def test_barrier_study_reproduces_the_committed_results() -> None:
    committed = json.loads((ROOT / "reports" / "barriers.json").read_text())
    fresh = json.loads(json.dumps(barrier_study.run_all()))
    assert _mismatch(fresh, committed) is None, _mismatch(fresh, committed)


def test_speed_study_runs_quickly_and_every_implementation_agrees() -> None:
    from quant_pricing.studies import speed_study

    rows = speed_study.run_jobs(speed_study.QUICK, repeats=1)
    assert len(rows) == 6 and all(r["agree"] for r in rows)
    assert all(r["NumPy"] > 0 and r["C++"] > 0 for r in rows)
