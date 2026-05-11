from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from src.saa.schema import validate_quarterly_return_frame


def aggregate_horizon_returns(
    df: pd.DataFrame,
    horizons: Iterable[int] = (4, 12, 20),
) -> pd.DataFrame:
    """Compound quarterly returns into cumulative and annualized horizon returns."""
    returns = validate_quarterly_return_frame(df)
    horizon_values = tuple(horizons)
    for horizon in horizon_values:
        if horizon <= 0:
            raise ValueError("horizons must contain positive quarter counts")
    max_horizon = max(horizon_values) if horizon_values else 0
    rows: list[dict[str, object]] = []

    for (asset, scenario), group in returns.groupby(["asset", "scenario"], sort=True):
        group = group.sort_values("quarter").reset_index(drop=True)
        _validate_contiguous_quarters(group, asset=asset, scenario=scenario)
        if max_horizon and len(group) < max_horizon:
            raise ValueError(
                f"{asset}/{scenario} requires at least {max_horizon} contiguous quarters "
                "for requested horizons"
            )

        for horizon in horizon_values:
            if len(group) < horizon:
                continue

            selected = group.iloc[:horizon]
            cumulative = float((1.0 + selected["expected_return"]).prod() - 1.0)
            annualized = float((1.0 + cumulative) ** (4.0 / horizon) - 1.0)
            rows.append(
                {
                    "asset": asset,
                    "scenario": scenario,
                    "horizon_quarters": horizon,
                    "horizon_years": horizon / 4.0,
                    "start_quarter": selected["quarter"].iloc[0],
                    "end_quarter": selected["quarter"].iloc[-1],
                    "cumulative_return": cumulative,
                    "annualized_return": annualized,
                }
            )

    return pd.DataFrame(rows)


def _validate_contiguous_quarters(
    group: pd.DataFrame,
    *,
    asset: str,
    scenario: str,
) -> None:
    if group.empty:
        return

    periods = pd.to_datetime(group["quarter"], errors="raise").dt.to_period("Q")
    expected = pd.period_range(periods.iloc[0], periods=len(periods), freq="Q")
    if list(periods) != list(expected):
        raise ValueError(
            f"{asset}/{scenario} must have a contiguous quarterly return path"
        )
