from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class MeanReversionSpec:
    """Long-run anchor and convergence rule for an SAA assumption path."""

    anchor: float
    half_life_quarters: float
    floor: float | None = None
    cap: float | None = None

    def validate(self) -> None:
        if self.half_life_quarters <= 0:
            raise ValueError("half_life_quarters must be positive")
        if self.floor is not None and self.cap is not None and self.floor > self.cap:
            raise ValueError("floor must be less than or equal to cap")
        if self.floor is not None and self.anchor < self.floor:
            raise ValueError("anchor must be greater than or equal to floor")
        if self.cap is not None and self.anchor > self.cap:
            raise ValueError("anchor must be less than or equal to cap")

    @property
    def decay(self) -> float:
        self.validate()
        return 0.5 ** (1.0 / self.half_life_quarters)

    def clip(self, value: float) -> float:
        clipped = value
        if self.floor is not None:
            clipped = max(clipped, self.floor)
        if self.cap is not None:
            clipped = min(clipped, self.cap)
        return clipped

    def next_value(self, current_value: float) -> float:
        value = self.anchor + (current_value - self.anchor) * self.decay
        return self.clip(value)


def mean_reverting_values(
    *,
    start_value: float,
    spec: MeanReversionSpec,
    horizon_quarters: int,
) -> pd.Series:
    """Return future values that converge from start_value toward the anchor."""
    if horizon_quarters < 0:
        raise ValueError("horizon_quarters must be non-negative")

    current = float(start_value)
    values: list[float] = []
    for _ in range(horizon_quarters):
        current = spec.next_value(current)
        values.append(current)
    return pd.Series(values, dtype="float64", name="value")


def extend_path_to_anchor(
    *,
    short_term_values: Sequence[float],
    spec: MeanReversionSpec,
    total_quarters: int,
) -> pd.Series:
    """Keep short-term forecasts, then fill the remaining horizon by mean reversion."""
    if total_quarters < 0:
        raise ValueError("total_quarters must be non-negative")

    values = [float(value) for value in short_term_values[:total_quarters]]
    if len(values) == total_quarters:
        return pd.Series(values, dtype="float64", name="value")

    if not values:
        values = [spec.clip(float(spec.anchor))] * total_quarters
        return pd.Series(values, dtype="float64", name="value")

    tail = mean_reverting_values(
        start_value=values[-1],
        spec=spec,
        horizon_quarters=total_quarters - len(values),
    )
    values.extend(tail.tolist())
    return pd.Series(values, dtype="float64", name="value")


def stabilize_assumption_path(
    frame: pd.DataFrame,
    *,
    specs: Mapping[str, MeanReversionSpec],
    scenario_col: str = "scenario",
    quarter_col: str = "quarter",
    short_term_quarters: int = 4,
) -> pd.DataFrame:
    """Replace extrapolated tails with mean-reverting paths, scenario by scenario."""
    if short_term_quarters < 0:
        raise ValueError("short_term_quarters must be non-negative")
    missing_base = [col for col in (scenario_col, quarter_col) if col not in frame.columns]
    if missing_base:
        raise ValueError(f"assumption path missing required columns: {missing_base}")
    missing_specs = [col for col in specs if col not in frame.columns]
    if missing_specs:
        raise ValueError(f"assumption path missing mean-reversion columns: {missing_specs}")

    result = frame.copy()
    if result.empty or not specs:
        return result

    for column in specs:
        result[column] = pd.to_numeric(result[column], errors="raise")

    ordered = result.sort_values([scenario_col, quarter_col]).copy()
    for _, scenario_frame in ordered.groupby(scenario_col, sort=False):
        row_index = scenario_frame.index
        total_quarters = len(scenario_frame)
        keep_quarters = min(short_term_quarters, total_quarters)
        for column, spec in specs.items():
            short_term_values = scenario_frame[column].iloc[:keep_quarters].tolist()
            stabilized = extend_path_to_anchor(
                short_term_values=short_term_values,
                spec=spec,
                total_quarters=total_quarters,
            )
            ordered.loc[row_index, column] = stabilized.to_numpy()

    return ordered.sort_index()
