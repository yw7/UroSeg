from __future__ import annotations
from uroseg.models.base import NNUNetSegModel


class Prostate(NNUNetSegModel):
    name = "prostate"
    description = "Prostate: whole (1), transition zone (2), peripheral zone (3)"
    weights_url = "https://github.com/yw7/UroSeg/releases/download/20260704/Dataset101_Prostate__nnUNetTrainerDAExtGPU__nnUNetPlans__3d_fullres__fold_0_20260704.zip"
    labels = {
        "background": 0,
        "prostate": [1, 2, 3],
        "prostate_tz": 2,
        "prostate_pz": 3,
    }
    nnunet_task = "Dataset101_Prostate"
    post_largest_component = True
    post_nearest_label = True


# Backward-compat aliases (used by existing consumers of resources/models/prostate)
MODEL = Prostate()
NNUNET_TASK = Prostate.nnunet_task


def main() -> None:
    Prostate.cli_main()
