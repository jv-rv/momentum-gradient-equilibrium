"""Download hourly flow forecasts from the California-Nevada River Forecast Center."""

import calendar
import csv
import io
import math
import re
import struct
import time
import zipfile
from argparse import ArgumentParser
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from src.data.dam import FORECAST_KEYS, FORECAST_STATIONS, deduplicate_forecasts


def fetch_forecasts(dam: str, start: str, end: str) -> pd.DataFrame:
    """Fetch deterministic forecasts of hourly flow in cubic feet per second."""
    group, station_id, flow_type = FORECAST_STATIONS[dam]

    records = []
    for chunk_start, chunk_end in _date_chunks(start, end, max_days=180):
        raw = _fetch_archive(group, chunk_start, chunk_end)
        if raw is not None:
            records.extend(_parse_zip(raw, station_id))
        time.sleep(2)

    df = pd.DataFrame(
        records,
        columns=["forecast_reference_time", "file_modified_at", "target_time", flow_type],
    )
    if df.empty:
        return df
    df["forecast_reference_time"] = pd.to_datetime(
        df["forecast_reference_time"], format="%Y%m%d%H", utc=True
    )
    df["file_modified_at"] = pd.to_datetime(df["file_modified_at"], utc=True)
    df["target_time"] = pd.to_datetime(df["target_time"], utc=True)
    df[flow_type] *= 1000  # Convert to cubic feet per second

    df = deduplicate_forecasts(df).sort_values(FORECAST_KEYS).reset_index(drop=True)
    gaps = df.groupby("forecast_reference_time")["target_time"].diff()
    cycles_with_gaps = df.loc[
        gaps.notna() & gaps.ne(pd.Timedelta(hours=1)), "forecast_reference_time"
    ].unique()
    if len(cycles_with_gaps):
        raise ValueError(
            "Expected hourly target times. The first affected forecast was issued at "
            f"{cycles_with_gaps[0]} ({len(cycles_with_gaps)} affected in total)."
        )
    return df


def _download_archive(group: str, start: str, end: str) -> bytes | None:
    """Download the forecast ZIP file or return `None` if no files are available."""
    post_url = "https://www.cnrfc.noaa.gov/includes/handleDownload.php"
    export_url = "https://www.cnrfc.noaa.gov/export"

    resp = requests.post(
        post_url,
        data={
            "fg": group,
            "startDate": f"{start} 00_00_00",
            "endDate": f"{end} 23_00_00",
            "type": "hourlyDetCsv",
        },
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=60,
    )
    body = resp.text.strip()
    if body.startswith("ERROR;No files"):
        return None
    if not body.startswith("SUCCESS;"):
        raise ValueError(f"CNRFC: {body[:100]}")

    resp2 = requests.get(
        f"{export_url}/{body.split(';', 1)[1]}",
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=600,
    )
    resp2.raise_for_status()
    if resp2.content[:2] != b"PK":
        raise ValueError("Response is not a ZIP.")
    return resp2.content


def _fetch_archive(group: str, start: str, end: str, max_attempts: int = 3) -> bytes | None:
    """Download an archive, retrying on failure."""
    for attempt in range(1, max_attempts):
        try:
            return _download_archive(group, start, end)
        except requests.RequestException, ValueError:
            time.sleep(10 * attempt)
    return _download_archive(group, start, end)


def _parse_zip(data: bytes, station: str) -> list[tuple[str, str, str, float]]:
    """Extract a station's forecasts, including any in nested ZIP files."""
    records = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            content = zf.read(info)
            if info.filename.lower().endswith(".zip"):
                records.extend(_parse_zip(content, station))
            else:
                text = content.decode("utf-8", errors="replace")
                records.extend(
                    _parse_forecast_csv(
                        text,
                        info.filename,
                        station,
                        _zip_file_modified_at(info),
                    )
                )
    return records


def _zip_file_modified_at(info: zipfile.ZipInfo) -> str:
    """Read the UTC modification time from the Info-ZIP extended timestamp (0x5455).

    The standard ZIP timestamp gives only local time.
    """
    offset = 0
    while offset + 4 <= len(info.extra):
        field_id, size = struct.unpack_from("<HH", info.extra, offset)
        offset += 4
        end = offset + size
        if end > len(info.extra):
            raise ValueError(f"Malformed ZIP metadata for {info.filename}.")
        field = info.extra[offset:end]
        offset = end
        if field_id == 0x5455 and len(field) >= 5 and field[0] & 1:
            seconds = struct.unpack_from("<I", field, 1)[0]
            return datetime.fromtimestamp(seconds, tz=UTC).isoformat()
    raise ValueError(f"ZIP entry lacks a UTC modification time: {info.filename}.")


def _parse_forecast_csv(
    text: str,
    filename: str,
    station: str,
    file_modified_at: str,
) -> list[tuple[str, str, str, float]]:
    """Read the station's flow forecasts using the issue time in the filename."""
    match = re.search(r"\d{10}", filename)
    if not match:
        return []
    forecast_reference_time = match.group()

    lines = list(csv.reader(io.StringIO(text)))
    if len(lines) < 3:
        raise ValueError(f"Forecast CSV has fewer than three rows: {filename}.")

    header = [c.strip().upper() for c in lines[0]]
    variables = [c.strip().upper() for c in lines[1]]
    station_columns = [i for i, name in enumerate(header) if name == station]
    if not station_columns:
        return []
    qine_columns = [i for i in station_columns if variables[i] == "QINE"]
    if len(qine_columns) != 1:
        raise ValueError(
            f"Expected one QINE column for {station}, found {len(qine_columns)} in {filename}."
        )
    col = qine_columns[0]

    records = []
    for row in lines[2:]:
        dt_str, val_str = row[0].strip(), row[col].strip()
        if not dt_str or not val_str:
            continue
        val = float(val_str)
        if not math.isfinite(val):
            raise ValueError(f"Nonfinite flow forecast in {filename}.")
        records.append((forecast_reference_time, file_modified_at, dt_str, val))
    return records


def _date_chunks(start: str, end: str, max_days: int) -> list[tuple[str, str]]:
    """Split a date range into chunks of at most `max_days` days."""
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    if s > e:
        raise ValueError("Start date must not follow end date.")
    chunks = []
    while s <= e:
        chunk_end = min(s + timedelta(days=max_days - 1), e)
        chunks.append((s.isoformat(), chunk_end.isoformat()))
        s = chunk_end + timedelta(days=1)
    return chunks


def _season_bounds(year: int, start_month: int, end_month: int) -> tuple[str, str]:
    """Include the day before the season to capture forecasts issued for its first hours."""
    if start_month > end_month:
        raise ValueError("Start month must not follow end month.")
    first = date(year, start_month, 1)
    last = date(year, end_month, calendar.monthrange(year, end_month)[1])
    return (first - timedelta(days=1)).isoformat(), last.isoformat()


def main(
    dam: str,
    start_year: int,
    end_year: int,
    start_month: int,
    end_month: int,
    skip_if_existing: bool,
) -> None:
    flow_type = FORECAST_STATIONS[dam].flow_type
    path = Path(f"data/{dam}-hourly-{flow_type}-forecasts.csv")
    if skip_if_existing and path.exists():
        print(f"Skipping {path}: file already exists.")
        return

    frames = []
    total = 0
    years = range(start_year, end_year + 1)
    for year in (pbar := tqdm(years, desc=f"{dam.title()} forecasts", unit="yr")):
        forecasts = fetch_forecasts(dam, *_season_bounds(year, start_month, end_month))
        if forecasts.empty:
            raise ValueError(f"No forecasts returned for {year}.")
        frames.append(forecasts)
        total += len(forecasts)
        pbar.set_postfix(records=f"{total:,}")

    df = deduplicate_forecasts(pd.concat(frames, ignore_index=True))
    path.parent.mkdir(exist_ok=True)
    df.to_csv(path, index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--dam", default="shasta", choices=FORECAST_STATIONS)
    parser.add_argument("--start_year", type=int, default=2017)
    parser.add_argument("--end_year", type=int, default=2025)
    parser.add_argument("--start_month", type=int, default=2)
    parser.add_argument("--end_month", type=int, default=6)
    parser.add_argument("--skip_if_existing", action="store_true")
    args = parser.parse_args()

    main(**vars(args))
