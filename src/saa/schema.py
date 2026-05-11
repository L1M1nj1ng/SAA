from __future__ import annotations

import pandas as pd

QUARTERLY_RETURN_COLUMNS = ["asset", "scenario", "quarter", "expected_return"]


def validate_quarterly_return_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize the common SAA quarterly return frame."""
    missing = [col for col in QUARTERLY_RETURN_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    result = df[QUARTERLY_RETURN_COLUMNS].copy()
    result["asset"] = result["asset"].astype(str)
    result["scenario"] = result["scenario"].astype(str)
    result["quarter"] = pd.to_datetime(result["quarter"], errors="raise")
    result["expected_return"] = pd.to_numeric(result["expected_return"], errors="raise")
    return result.sort_values(["asset", "scenario", "quarter"]).reset_index(drop=True)

