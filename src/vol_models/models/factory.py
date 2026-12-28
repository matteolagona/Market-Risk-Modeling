from __future__ import annotations

from vol_models.models.ewma import EWMA
from vol_models.models.garch import GARCH


def build_model(name: str, spec: dict):
    options = {k: v for k, v in spec.items() if k != "kind"}
    if spec["kind"] == "ewma":
        return EWMA(name=name, **options)
    if spec["kind"] == "garch":
        return GARCH(name=name, **options)
    raise ValueError(f"Unknown model kind {spec['kind']!r}.")


def build_models(specs: dict[str, dict]) -> dict:
    return {name: build_model(name, spec) for name, spec in specs.items()}
