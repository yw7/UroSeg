# <img src="logo.svg" width="32" height="32" valign="middle" alt="UroSeg logo"/> UroSeg

Automated segmentation of urological anatomy from MRI/CT.

<img width="1470" height="700" alt="UroSeg segmentation preview" src="https://github.com/user-attachments/assets/c8af9851-a7b8-4de1-bffc-db45839e1f59" />

---

## Models

| Model | Modality | Labels |
|-------|----------|--------|
| `prostate` | CT/MRI | whole prostate (1+2+3), transition zone (2), peripheral zone (3) |

---

## Install

```bash
# 1. PyTorch — auto-detects CUDA version
pip install light-the-torch
ltt install torch

# 2. UroSeg
pip install uroseg

# 3. Download model weights
uroseg install --model prostate
uroseg install --model bladder
uroseg install --all       # all models
```

Weights are stored in `~/uroseg/` by default. Override with `--data-dir PATH` or `export UROSEG_DATA=/path`.

Development install:

```bash
git clone https://github.com/yw7/uroseg && cd uroseg
pip install -e .

# Only needed for training (SmaugLab augmentation)
pip install -e ".[train]"
```

---

## Predict

`uroseg <model>` runs the full pipeline: segment, then compute volumes.

**Breaking change:** Previously, `uroseg <model>` ran raw model inference only, writing segmentation directly to your output folder. That behavior is now `uroseg predict <model>`. If you have existing scripts or pipelines relying on the old `uroseg <model>` output layout, switch them to `uroseg predict <model>` to maintain the same behavior.

Non-nifti input (a DICOM series folder, a single DICOM/nrrd file, or a batch
folder of such items) is automatically converted to `.nii.gz` first, into
`out/nifti/`. If the source is DICOM, tag metadata is also written to
`out/dicom_metadata.csv`.

```bash
# Single file — writes out/seg/scan.nii.gz, out/preview/scan_ax_0.5.jpg,
# and out/prostate_volumes.csv
uroseg prostate scan.nii.gz out/
uroseg bladder  scan.nii.gz out/

# Whole folder — one CSV row per file
uroseg prostate mri_dir/ out/

# Skip the preview/ folder
uroseg prostate scan.nii.gz out/ --no-preview

# Keep output in 1mm isotropic space instead of resampling back to input
uroseg prostate scan.nii.gz out/ --iso

# CPU / Apple Silicon
uroseg prostate scan.nii.gz out/ --device cpu
uroseg prostate scan.nii.gz out/ --device mps
```

`out/preview/` holds one axial, contour-outlined JPG per case, centered on
the segmentation's mid-slice — a quick sanity check without opening a NIfTI
viewer.

For raw segmentation only (no volumes CSV), use `uroseg predict <model>`:

```bash
uroseg predict prostate scan.nii.gz segs/
uroseg predict bladder  scan.nii.gz segs/
```

---

## Tools

```bash
# Volume — prints mm³ per label, or saves CSV for a folder
uroseg volume --seg seg.nii.gz  --model prostate
uroseg volume --seg segs/       --model prostate  --out volumes.csv
uroseg volume --seg seg.nii.gz  --labels 1:prostate 2:tz 3:pz   # LABEL:NAME pairs (or a path to a JSON label file)

# Extract common DICOM tags to CSV
uroseg dcminfo --input dicom_dir/       --out metadata.csv
uroseg dcminfo --input dicom_dir/a.dcm

# Convert any supported format (DICOM series/file, nrrd, mgz...) to nii.gz
uroseg convert --input dicom_dir/       --out out/ --out-csv metadata.csv
uroseg convert --input scan.dcm         --out out/

# Generate JPG slice preview with optional seg overlay
uroseg preview --img scan.nii.gz --seg seg.nii.gz --out previews/ --orient sag --sliceloc 0.5
uroseg preview --img scan.nii.gz --seg seg.nii.gz --out previews/ --orient ax     # axial slice
uroseg preview --img scan.nii.gz --seg seg.nii.gz --out previews/ --orient cor    # coronal slice
uroseg preview --img scan.nii.gz --seg seg.nii.gz --out previews/ --sliceloc 0.3  # 30% along the axis
uroseg preview --img scan.nii.gz --seg seg.nii.gz --out previews/ --sliceloc-seg  # center slice on seg bounding box
uroseg preview --img scan.nii.gz --seg seg.nii.gz --out previews/ --contour       # draw label outlines instead of filled regions
uroseg preview --img scan.nii.gz --seg seg.nii.gz --out previews/ --seed 1        # different label colors
uroseg preview --img scan.nii.gz --seg seg.nii.gz --out previews/ --sliceloc-seg --hide-seg  # same seg-centered slice, image only

# Crop image to segmentation bounding box
uroseg crop --img scan.nii.gz --seg seg.nii.gz --out cropped/

# Resample to target voxel size
uroseg resample --img scan.nii.gz --out out/ --mm 1         # isotropic 1mm
uroseg resample --img scan.nii.gz --out out/ --mm 1 1 3     # anisotropic

# Reorient to RAS canonical
uroseg reorient --img scan.nii.gz --out out/

# Average a 4D image's last dimension into 3D
uroseg average4d --img scan4d.nii.gz --out out/

# Keep only largest connected component
uroseg largest_component --seg seg.nii.gz --out out/
uroseg largest_component --seg seg.nii.gz --out out/ --binarize  # across all labels

# Remap label IDs
uroseg map --seg seg.nii.gz --out out/ --map 1:10 2:20
uroseg map --seg seg.nii.gz --out out/ --map labels.json

# Resample segmentation to reference image space
uroseg transform_seg2image --seg seg.nii.gz --img ref.nii.gz --out out/

# Copy/rename NIfTI files
uroseg cpdir --img dir/ --out copy/ --out-prefix sub01_

# List available models and commands
uroseg list
```

All tools accept `--overwrite`, `--max-workers N`, and `--quiet`.

---

## Python API

```python
import uroseg

# Predict (raw segmentation only)
uroseg.Prostate().predict('scan.nii.gz', 'segs/')
uroseg.Bladder().predict('scan.nii.gz', 'segs/')

# Pipeline (segment + volumes + preview)
uroseg.ProstatePipeline().run('scan.nii.gz', 'out/')
uroseg.ProstatePipeline().run('scan.nii.gz', 'out/', preview=False)  # skip preview/

# Volume
vols = uroseg.volume('seg.nii.gz', {'prostate': [1, 2, 3], 'prostate_tz': 2})
# → {'prostate': 28540.0, 'prostate_tz': 12340.0}  (mm³)

# Tools
uroseg.resample('scan.nii.gz', 'out/', mm=1.0)
uroseg.convert_file('scan.dcm', 'out/')
uroseg.convert_dir('dicom_dir/', 'out/', out_csv='metadata.csv')
uroseg.crop('scan.nii.gz', 'seg.nii.gz', 'out/')
uroseg.reorient('scan.nii.gz', 'out/')
uroseg.average4d('scan4d.nii.gz', 'out/')
uroseg.preview('scan.nii.gz', 'previews/', seg='seg.nii.gz', orient='sag', sliceloc=0.5)
uroseg.preview('scan.nii.gz', 'previews/', seg='seg.nii.gz', orient='ax', sliceloc=0.3, sliceloc_seg=True, contour=True)
```

---

## Add a New Model

### 1. Create `uroseg/models/<name>.py`

```python
from uroseg.models.base import NNUNetSegModel

class Kidney(NNUNetSegModel):
    name = "kidney"
    description = "Kidney (CT)"
    weights_url = "https://github.com/yw7/UroSeg/releases/download/<tag>/Dataset020_Kidney_<tag>.zip"
    labels = {"background": 0, "kidney": 1}
    nnunet_task = "Dataset020_Kidney"

MODEL = Kidney()
NNUNET_TASK = Kidney.nnunet_task

def main():
    Kidney.cli_main()
```

For region-based models (sigmoid per region) use a list value: `"prostate": [1, 2, 3]`.

### 2. Register in `uroseg/models/__init__.py`

```python
from uroseg.models.kidney import Kidney

_REGISTRY = {cls.name: cls for cls in [Prostate, Bladder, Kidney]}
```

### 3. Place training data

```
~/uroseg/nnUNet/raw/Dataset020_Kidney/
├── imagesTr/
│   ├── kidney_001_0000.nii.gz   ← image (channel 0)
│   └── ...
└── labelsTr/
    ├── kidney_001.nii.gz        ← ground truth
    └── ...
```

### 4. Train

Training requires the optional [SmaugLab](https://github.com/neuropoly/SmaugLab) dependency (formerly AugLab): `pip install "uroseg[train]"` (or `pip install -e ".[train]"`).

```bash
uroseg train nnunet kidney

# With a custom SmaugLab augmentation config
uroseg train nnunet kidney --aug-config my_aug.json

# Custom data path
uroseg train nnunet kidney --data-dir /scratch/data
```

Generates `dataset.json`, runs `nnUNetv2_plan_and_preprocess` and `nnUNetv2_train`. Trained weights land in:

```
~/uroseg/<name>/<release_tag>/
```

### 5. Add a Pipeline (optional)

Give the model a `uroseg <name>` command that segments and computes volumes
in one step. Without a pipeline, the model is only accessible via `uroseg predict <model>` and cannot be invoked by its bare name.

```python
# uroseg/pipelines/kidney.py
from uroseg.pipelines.base import Pipeline
from uroseg.models.kidney import Kidney

class KidneyPipeline(Pipeline):
    model = Kidney()

def main():
    KidneyPipeline.cli_main()
```

Register in `uroseg/pipelines/__init__.py`:

```python
from uroseg.pipelines.kidney import KidneyPipeline

_REGISTRY = {cls.model.name: cls for cls in [ProstatePipeline, BladderPipeline, KidneyPipeline]}
```

### 6. Contribute

1. Upload trained weights zip to a GitHub Release
2. Set `weights_url` in the model class
3. Open a pull request
