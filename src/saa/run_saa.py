from __future__ import annotations

import argparse

from src.saa.models.registry import get_default_model_specs


def _create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SAA quarterly forecasting framework.")
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List registered interpretable SAA asset models.",
    )
    return parser


def _format_model_rows() -> str:
    specs = get_default_model_specs()
    lines = ["当前 SAA 资产模型："]
    for asset, spec in specs.items():
        factor_text = ", ".join(spec.factors)
        lines.append(
            f"- {asset}: {spec.model_family}; target={spec.output_target}; factors={factor_text}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = _create_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        print(_format_model_rows())
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

