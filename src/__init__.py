"""Top-level package exports for taa_CPIC.

Avoid importing heavy numerical dependencies during package import so that
lightweight modules like ``src.config`` can be used independently.
"""

from importlib import import_module

__all__ = ["ERP", "EarningPredict", "ERPMultiSheet", "ProfitMultiSheet"]

_EXPORTS = {
    "ERP": (".equity.A_equity.ERP", "ERP"),
    "ERPMultiSheet": (".equity.A_equity.ERP", "ERPMultiSheet"),
    "ProfitMultiSheet": (".equity.A_equity.ERP", "ProfitMultiSheet"),
    "EarningPredict": (".equity.A_equity.earning_predict", "EarningPredict"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
