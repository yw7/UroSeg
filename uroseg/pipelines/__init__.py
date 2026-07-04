from __future__ import annotations
from uroseg.pipelines.base import Pipeline
from uroseg.pipelines.prostate import ProstatePipeline
from uroseg.pipelines.bladder import BladderPipeline

_REGISTRY: dict[str, type[Pipeline]] = {
    cls.model.name: cls for cls in [ProstatePipeline, BladderPipeline]
}


def get_pipeline(name: str) -> Pipeline:
    if name not in _REGISTRY:
        raise ValueError(f"Unknown pipeline: {name!r}. Available: {list(_REGISTRY)}")
    return _REGISTRY[name]()


def list_pipelines() -> list[str]:
    return list(_REGISTRY)
