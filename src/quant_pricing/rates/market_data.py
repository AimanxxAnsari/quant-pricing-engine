"""Market curves from free public sources, cached under ``data/raw/`` (git-ignored).

**US Treasury par yield curve** (home.treasury.gov, daily, no key). One CSV per year: a ``Date``
column (MM/DD/YYYY) and one column per tenor, yields in percent on a bond-equivalent basis
(semi-annual coupons). Empty cells (a tenor not yet issued, such as 4 months before October
2022) are skipped. The 1.5-month column is the six-week bill, read as tenor ``6W``.

**Bank of England SONIA (OIS) curve.** The Bank publishes fitted spot and instantaneous forward
curves, continuously compounded, in percent, in a zip of spreadsheets ("OIS daily data ...
.xlsx"). Its site refuses scripted downloads (HTTP 403), so the zip is downloaded by hand from
the Bank's yield-curve page into ``data/raw/boe/`` (the zip itself or its unzipped folder);
``boe_ois`` reads every OIS workbook found there. Each workbook has a short-end sheet (monthly,
1 month to 5 years) and a long sheet (half-yearly, 6 months to 25 years) for both spot and
forward rates; they agree to 1e-6 bp where they overlap, so they are joined at 5 years. Rows are
dates, maturities are years from that date.

Parsing is separate from fetching so it is tested offline on small handmade payloads.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from openpyxl import load_workbook

from quant_pricing.data import _cached, get
from quant_pricing.errors import InvalidParameterError
from quant_pricing.paths import FloatArray

TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all"
)
TREASURY_COLUMNS = {
    "1 Mo": "1M", "1.5 Month": "6W", "2 Mo": "2M", "3 Mo": "3M", "4 Mo": "4M", "6 Mo": "6M",
    "1 Yr": "1Y", "2 Yr": "2Y", "3 Yr": "3Y", "5 Yr": "5Y", "7 Yr": "7Y", "10 Yr": "10Y",
    "20 Yr": "20Y", "30 Yr": "30Y",
}  # fmt: skip


@dataclass(frozen=True)
class ParYields:
    """One day's par yields: tenor strings and yields as decimals (0.0425 for 4.25%)."""

    date: dt.date
    tenors: tuple[str, ...]
    yields: tuple[float, ...]

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.tenors, self.yields, strict=True))


def parse_treasury(payload: bytes) -> list[ParYields]:
    """Treasury par yield CSV, oldest day first."""
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")))
    header = reader.fieldnames or []
    if "Date" not in header:
        raise InvalidParameterError("Treasury CSV has no Date column")
    unknown = [c for c in header if c != "Date" and c not in TREASURY_COLUMNS]
    if unknown:
        raise InvalidParameterError(f"Treasury CSV has unknown columns {unknown}")
    days = []
    for row in reader:
        date = dt.datetime.strptime(row["Date"], "%m/%d/%Y").date()
        cells = [(c, v) for c in header[1:] if (v := row[c].strip())]  # empty: not issued then
        pairs = [(TREASURY_COLUMNS[c], round(float(v) / 100, 10)) for c, v in cells]
        if pairs:
            tenors, yields = zip(*pairs, strict=True)
            days.append(ParYields(date, tenors, yields))
    if not days:
        raise InvalidParameterError("Treasury CSV has no rows")
    return sorted(days, key=lambda d: d.date)


def treasury_par_yields(root: Path, year: int, fetch: bool = False) -> list[ParYields]:
    """Every day's par yields for ``year``, from the cache or downloaded."""

    def download() -> bytes:
        params = {"type": "daily_treasury_yield_curve", "field_tdr_date_value": str(year)}
        return get(TREASURY_URL.format(year=year), {**params, "_format": "csv"})

    path = root / "data" / "raw" / "treasury" / f"par_yield_{year}.csv"
    return parse_treasury(_cached(path, fetch, download))


# --- Bank of England -------------------------------------------------------------------------

BOE_SHEETS = {
    "spot": ("3. spot, short end", "4. spot curve"),
    "forward": ("1. fwds, short end", "2. fwd curve"),
}
BOE_JOIN_YEARS = 5.0
BOE_HEADER_ROW = 3  # the "years:" row; data rows follow the next one


@dataclass(frozen=True)
class BoeCurve:
    """One day of the Bank's fitted OIS curve: maturities in years, continuously compounded
    zero rates and instantaneous forwards as decimals."""

    date: dt.date
    times: FloatArray
    zeros: FloatArray
    forwards: FloatArray


def _boe_sheet(rows: list[tuple[Any, ...]]) -> tuple[FloatArray, dict[dt.date, FloatArray]]:
    header = rows[BOE_HEADER_ROW]
    if str(header[0]).strip().lower() != "years:":
        raise InvalidParameterError("Bank of England sheet: no 'years:' row where expected")
    years = np.array([float(x) for x in header[1:] if x is not None])
    days: dict[dt.date, FloatArray] = {}
    for row in rows[BOE_HEADER_ROW + 2 :]:
        if not isinstance(row[0], dt.datetime):
            continue
        vals = row[1 : 1 + years.size]
        if any(v is None for v in vals):
            continue  # a day the Bank left incomplete
        days[row[0].date()] = np.array(vals, dtype=float) / 100
    return years, days


def _boe_join(wb: Any, kind: str) -> tuple[FloatArray, dict[dt.date, FloatArray]]:
    short_name, long_name = BOE_SHEETS[kind]
    ts, short = _boe_sheet(list(wb[short_name].iter_rows(values_only=True)))
    tl, long = _boe_sheet(list(wb[long_name].iter_rows(values_only=True)))
    keep_s, keep_l = ts <= BOE_JOIN_YEARS + 1e-9, tl > BOE_JOIN_YEARS + 1e-9
    times = np.concatenate([ts[keep_s], tl[keep_l]])
    days = {d: np.concatenate([short[d][keep_s], long[d][keep_l]]) for d in short if d in long}
    return times, days


def parse_boe_ois(payload: bytes) -> list[BoeCurve]:
    """One Bank of England OIS workbook, oldest day first."""
    wb = load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
    missing = [n for pair in BOE_SHEETS.values() for n in pair if n not in wb.sheetnames]
    if missing:
        raise InvalidParameterError(f"Bank of England workbook lacks sheets {missing}")
    t_spot, spot = _boe_join(wb, "spot")
    t_fwd, fwd = _boe_join(wb, "forward")
    if not np.allclose(t_spot, t_fwd):
        raise InvalidParameterError("Bank of England spot and forward grids differ")
    out = [BoeCurve(d, t_spot, spot[d], fwd[d]) for d in sorted(spot) if d in fwd]
    if not out:
        raise InvalidParameterError("Bank of England workbook has no complete days")
    return out


def _boe_workbooks(folder: Path) -> list[bytes]:
    found = [p.read_bytes() for p in sorted(folder.rglob("OIS daily data*.xlsx"))]
    for z in sorted(folder.rglob("*.zip")):
        with zipfile.ZipFile(z) as archive:
            names = [n for n in archive.namelist() if Path(n).name.startswith("OIS daily data")]
            found += [archive.read(n) for n in sorted(names) if n.endswith(".xlsx")]
    return found


def boe_ois(root: Path) -> list[BoeCurve]:
    """Every day in the hand-downloaded Bank of England OIS files, oldest first (a day found
    in more than one file is taken once)."""
    folder = root / "data" / "raw" / "boe"
    books = _boe_workbooks(folder) if folder.exists() else []
    if not books:
        raise InvalidParameterError(
            f"no Bank of England OIS workbook in {folder}: download the latest yield curve "
            "data zip from bankofengland.co.uk (Statistics, Yield curves) and save it there"
        )
    days = {c.date: c for book in books for c in parse_boe_ois(book)}
    return [days[d] for d in sorted(days)]
