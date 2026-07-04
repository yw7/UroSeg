from importlib.metadata import version, PackageNotFoundError

# Models
from uroseg.models import get_model, list_models
from uroseg.models.prostate import Prostate
from uroseg.models.bladder import Bladder

# Pipelines
from uroseg.pipelines import Pipeline, ProstatePipeline, BladderPipeline

# In-memory data layer
from uroseg.utils.image import Image
from uroseg.tools.largest_component import largest_component
from uroseg.tools.transform_seg2image import transform_seg2image
from uroseg.tools.map_labels import map_labels
from uroseg.tools.preview import preview
from uroseg.tools.resample import resample
from uroseg.tools.reorient import reorient
from uroseg.tools.average4d import average4d
from uroseg.tools.crop import crop
from uroseg.tools.volume import volume
from uroseg.tools.dcminfo import dcminfo

# Tools — single file
from uroseg.tools.map_labels import map_labels_file
from uroseg.tools.resample import resample_file
from uroseg.tools.preview import preview_file
from uroseg.tools.crop import crop_file
from uroseg.tools.largest_component import largest_component_file
from uroseg.tools.reorient import reorient_file
from uroseg.tools.average4d import average4d_file
from uroseg.tools.transform_seg2image import transform_seg2image_file
from uroseg.tools.cpdir import cpdir_file
from uroseg.tools.volume import volume_file
from uroseg.tools.dcminfo import dcminfo_file
from uroseg.tools.convert import convert_file

# Tools — directory (multiprocessing)
from uroseg.tools.map_labels import map_labels_dir
from uroseg.tools.resample import resample_dir
from uroseg.tools.preview import preview_dir
from uroseg.tools.crop import crop_dir
from uroseg.tools.largest_component import largest_component_dir
from uroseg.tools.reorient import reorient_dir
from uroseg.tools.average4d import average4d_dir
from uroseg.tools.transform_seg2image import transform_seg2image_dir
from uroseg.tools.cpdir import cpdir_dir
from uroseg.tools.volume import volume_dir
from uroseg.tools.dcminfo import dcminfo_dir
from uroseg.tools.convert import convert_dir

try:
    __version__ = version("uroseg")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "get_model",
    "list_models",
    "Prostate",
    "Bladder",
    "Pipeline",
    "ProstatePipeline",
    "BladderPipeline",
    "Image",
    # in-memory
    "map_labels",
    "resample",
    "reorient",
    "average4d",
    "largest_component",
    "crop",
    "preview",
    "transform_seg2image",
    "volume",
    "dcminfo",
    # single file
    "map_labels_file",
    "resample_file",
    "reorient_file",
    "average4d_file",
    "largest_component_file",
    "crop_file",
    "preview_file",
    "transform_seg2image_file",
    "volume_file",
    "dcminfo_file",
    "cpdir_file",
    "convert_file",
    # directory
    "map_labels_dir",
    "resample_dir",
    "reorient_dir",
    "average4d_dir",
    "largest_component_dir",
    "crop_dir",
    "preview_dir",
    "transform_seg2image_dir",
    "volume_dir",
    "dcminfo_dir",
    "cpdir_dir",
    "convert_dir",
]
