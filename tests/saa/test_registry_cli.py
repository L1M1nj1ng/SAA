from __future__ import annotations

import subprocess
import sys

from src.saa.models.registry import get_default_model_specs


def test_default_registry_contains_current_taa_asset_scope() -> None:
    specs = get_default_model_specs()

    assert set(specs) == {"A股", "港股", "中债", "黄金", "股权", "地产", "REITs"}
    assert all(spec.model_family != "machine_learning" for spec in specs.values())
    assert specs["中债"].output_target == "quarterly_total_return"


def test_cli_lists_registered_models() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "src.saa.run_saa", "--list-models"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "A股" in completed.stdout
    assert "REITs" in completed.stdout
    assert "machine_learning" not in completed.stdout

