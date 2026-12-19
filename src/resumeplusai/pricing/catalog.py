from functools import lru_cache
from pathlib import Path

import yaml

from ..schemas.pricing import Catalog


@lru_cache(maxsize=1)
def load_catalog() -> Catalog:
    path = Path(__file__).resolve().parents[1] / "config" / "model_pricing.yaml"
    return Catalog.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def get_model(code):
    return next((m for m in load_catalog().models if m.code == code), None)


def display_name(model_id):
    return next((m.name for m in load_catalog().models if m.model_id == model_id), model_id)
