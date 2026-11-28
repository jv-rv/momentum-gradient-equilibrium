"""Download dam observations from the California Data Exchange Center (CDEC)."""

import calendar
import time
from argparse import ArgumentParser
from datetime import date, timedelta
from pathlib import Path
lazy from collections.abc import Sequence

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from src.data.dam import CDEC_TIMEZONE

CDEC_URL = "https://cdec.water.ca.gov/dynamicapp/req/JSONDataServlet"
STATIONS = {"shasta": "SHA", "oroville": "ORO"}
SENSORS = {"inflow": 76, "outflow": 23}
DURATIONS = {"hourly": "H", "daily": "D"}
RAW_COLUMNS = [
    "stationId",
    "durCode",
    "SENSOR_NUM",
    "sensorType",
    "date",
    "obsDate",
    "value",
    "dataFlag",
    "units",
]


def fetch_observations(
    dam: str,
    start: str,
    end: str,
    series: str,
    frequency: str,
) -> tuple[pd.Series, pd.DataFrame]:
    """Fetch observations for an inclusive range of CDEC dates.

    Return observations indexed by UTC time and the raw records, which can include the next day.
    """
    start_date, end_date = date.fromisoformat(start), date.fromisoformat(end)
    if start_date > end_date:
        raise ValueError("Start date must not follow end date.")

    query = {
        "Stations": STATIONS[dam],
        "SensorNums": SENSORS[series],
        "dur_code": DURATIONS[frequency],
        "Start": start,
        "End": (end_date + timedelta(days=1)).isoformat(),
    }
    resp = _fetch(query)
    if not resp:
        return (
            pd.Series(dtype=float, name=series),
            pd.DataFrame(columns=RAW_COLUMNS),
        )

    raw = pd.DataFrame(resp)
    _validate_raw_data(
        raw,
        station=STATIONS[dam],
        sensor=SENSORS[series],
        duration=DURATIONS[frequency],
        series=series,
    )
    floor = "h" if frequency == "hourly" else "D"
    local_times = pd.to_datetime(raw["date"]).dt.floor(floor)
    times = pd.DatetimeIndex(local_times, name="timestamp").tz_localize(CDEC_TIMEZONE)
    times = times.tz_convert("UTC")
    values = pd.Series(pd.to_numeric(raw["value"]).to_numpy(), index=times, name=series)
    values = values.dropna()
    reported = values.index  # A missing-value code still means CDEC reported the timestamp
    values = values[~values.isin({-9999, -9998, -9997})]
    if values.groupby(level=0).nunique().gt(1).any():
        raise ValueError("CDEC response contains conflicting duplicate timestamps.")

    result = values[~values.index.duplicated(keep="last")].sort_index()
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("CDEC response contains nonfinite values.")

    expected = pd.date_range(
        start_date,
        end_date + timedelta(days=1),
        freq=floor,
        tz=CDEC_TIMEZONE,
        inclusive="left",
    ).tz_convert("UTC")
    result = result[result.index.isin(expected)]
    unexpected_missing = expected[~expected.isin(reported)]
    if len(unexpected_missing):
        raise ValueError(
            f"The first missing CDEC timestamp is {unexpected_missing[0]} "
            f"({len(unexpected_missing)} missing in total)."
        )
    return result, raw


def _validate_raw_data(
    raw: pd.DataFrame,
    *,
    station: str,
    sensor: int,
    duration: str,
    series: str,
) -> None:
    """Check that CDEC returned the requested series in cubic feet per second."""
    missing = set(RAW_COLUMNS).difference(raw.columns)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"CDEC response is missing required fields: {names}.")

    expected = {
        "stationId": station.upper(),
        "durCode": duration.upper(),
        "SENSOR_NUM": sensor,
        "sensorType": series.upper(),
        "units": "CFS",
    }
    for column, value in expected.items():
        actual = raw[column]
        if column == "SENSOR_NUM":
            actual = pd.to_numeric(actual)
        else:
            actual = actual.astype(str).str.strip().str.upper()
        if not actual.eq(value).all():
            raise ValueError(f"Unexpected value for {column} in the CDEC response.")


def _request(params: dict[str, str | int]) -> Sequence[object]:
    """Return CDEC's list of observation records."""
    resp = requests.get(CDEC_URL, params=params, timeout=300)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        raise TypeError(f"Expected list, got {type(data).__name__}.")
    return data


def _fetch(params: dict[str, str | int], max_attempts: int = 3) -> Sequence[object]:
    """Request records from CDEC, retrying on failure."""
    for attempt in range(1, max_attempts):
        try:
            return _request(params)
        except requests.RequestException, TypeError, ValueError:
            time.sleep(5 * attempt)
    return _request(params)


def main(
    dam: str,
    series: str,
    frequency: str,
    start_year: int,
    end_year: int,
    start_month: int,
    end_month: int,
    skip_if_existing: bool,
) -> None:
    path = Path(f"data/{dam}-{frequency}-{series}-observations.csv")
    raw_path = path.with_name(f"{path.stem}-raw.csv")
    if skip_if_existing and path.exists() and raw_path.exists():
        print(f"Skipping {path} and {raw_path}: both files exist.")
        return

    frames = []
    raw_frames = []
    total = 0
    years = range(start_year, end_year + 1)
    for year in (pbar := tqdm(years, desc=f"{dam.title()} {series}", unit="yr")):
        last_day = calendar.monthrange(year, end_month)[1]
        observations, raw = fetch_observations(
            dam,
            f"{year}-{start_month:02d}-01",
            f"{year}-{end_month:02d}-{last_day}",
            series,
            frequency,
        )
        if observations.empty:
            raise ValueError(f"No observations returned for {year}.")
        frames.append(observations)
        raw_frames.append(raw)
        total += len(observations)
        pbar.set_postfix(records=f"{total:,}")

    data = pd.concat(frames)
    path.parent.mkdir(exist_ok=True)
    data.to_csv(path)
    pd.concat(raw_frames, ignore_index=True).to_csv(raw_path, index=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--dam", default="shasta", choices=STATIONS)
    parser.add_argument("--series", default="inflow", choices=SENSORS)
    parser.add_argument("--frequency", default="hourly", choices=DURATIONS)
    parser.add_argument("--start_year", type=int, default=2017)
    parser.add_argument("--end_year", type=int, default=2025)
    parser.add_argument("--start_month", type=int, default=2)
    parser.add_argument("--end_month", type=int, default=6)
    parser.add_argument("--skip_if_existing", action="store_true")
    args = parser.parse_args()

    main(**vars(args))
