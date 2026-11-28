"""Prepare dam inflow observations and forecasts for debiasing."""

from datetime import timedelta, timezone
from typing import NamedTuple

import numpy as np
import pandas as pd
lazy from numpy.typing import NDArray

CDEC_TIMEZONE = timezone(-timedelta(hours=8))
FORECAST_TIME_COLUMNS = ["target_time", "forecast_reference_time", "file_modified_at"]
FORECAST_KEYS = ["forecast_reference_time", "target_time"]


class ForecastStation(NamedTuple):
    """A station in the California-Nevada River Forecast Center archive."""

    group: str
    station_id: str
    flow_type: str


FORECAST_STATIONS = {
    "shasta": ForecastStation("UpperSacramento", "SHDC1", "full_natural_flow"),
    "oroville": ForecastStation("FeatherYuba", "ORDC1", "regulated_inflow"),
}


def deduplicate_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate rows and raise an error if two rows still share issue and target times."""
    if not df.duplicated(FORECAST_KEYS).any():
        return df
    df = df.drop_duplicates()
    if df.duplicated(FORECAST_KEYS).any():
        raise ValueError("Forecast archive contains conflicting duplicate records.")
    return df


def select_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Select the most recently issued forecast for each target hour.

    Only consider files last modified before the target hour.
    """
    forecasts = deduplicate_forecasts(forecasts)
    if (forecasts["forecast_reference_time"] > forecasts["file_modified_at"]).any():
        raise ValueError("A file was last modified before its forecast was issued.")
    forecasts = forecasts[forecasts["file_modified_at"] < forecasts["target_time"]]
    forecasts = forecasts.sort_values(["target_time", "forecast_reference_time"])
    return forecasts.drop_duplicates(subset="target_time", keep="last")


def load_inflows(dam: str) -> pd.DataFrame:
    """Match hourly inflow observations to forecasts."""
    obs = pd.read_csv(f"data/{dam}-hourly-inflow-observations.csv")
    obs["timestamp"] = pd.to_datetime(obs["timestamp"], utc=True)
    if obs[["timestamp", "inflow"]].isna().any(axis=None):
        raise ValueError("Observation data contain missing timestamps or inflows.")
    obs = obs.set_index("timestamp").sort_index()

    flow_type = FORECAST_STATIONS[dam].flow_type
    fc = pd.read_csv(f"data/{dam}-hourly-{flow_type}-forecasts.csv")
    fc[FORECAST_TIME_COLUMNS] = fc[FORECAST_TIME_COLUMNS].apply(pd.to_datetime, utc=True)
    if fc[FORECAST_TIME_COLUMNS].isna().any(axis=None):
        raise ValueError("Forecast data contain missing timestamps.")
    fc = select_forecasts(fc).set_index("target_time")

    missing = obs.index.difference(fc.index)
    if len(missing):
        raise ValueError(
            f"The first observation without a selected forecast is at {missing[0]} "
            f"({len(missing)} unmatched in total)."
        )

    data = obs.rename(columns={"inflow": "response"}).join(
        fc.rename(columns={flow_type: "forecast"}), how="inner", validate="one_to_one"
    )
    data.index.name = "target_time"
    if not np.isfinite(data[["response", "forecast"]].to_numpy()).all():
        raise ValueError("Inflow observations and flow forecasts must be finite.")
    return data


def prepare_debiasing_inputs(
    data: pd.DataFrame, multigroup: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64], pd.DataFrame]:
    """Return forecasts, observed inflows, and a table of group indicators.

    With `multigroup=True`, group observations by calendar month in CDEC time (UTC-8).
    Otherwise, use one group.
    """
    if multigroup:
        months = pd.DatetimeIndex(data.index).tz_convert(CDEC_TIMEZONE).month
        groups = pd.get_dummies(months, dtype=np.float64)
    else:
        groups = pd.DataFrame({"all": np.ones(len(data))})
    forecasts = np.ascontiguousarray(data["forecast"], dtype=np.float64)
    responses = np.ascontiguousarray(data["response"], dtype=np.float64)
    return forecasts, responses, groups
