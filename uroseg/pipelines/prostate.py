from __future__ import annotations
from uroseg.pipelines.base import Pipeline
from uroseg.models.prostate import Prostate


class ProstatePipeline(Pipeline):
    model = Prostate()


def main() -> None:
    ProstatePipeline.cli_main()
