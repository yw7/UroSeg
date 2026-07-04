from __future__ import annotations
from uroseg.pipelines.base import Pipeline
from uroseg.models.bladder import Bladder


class BladderPipeline(Pipeline):
    model = Bladder()


def main() -> None:
    BladderPipeline.cli_main()
