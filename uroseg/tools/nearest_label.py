from __future__ import annotations
import numpy as np
import scipy.ndimage as ndi


def _bbox_slices(mask: np.ndarray) -> tuple[slice, ...] | None:
    """Return the tightest bounding-box slices containing every True voxel in mask."""
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    return tuple(slice(int(mn), int(mx) + 1) for mn, mx in zip(mins, maxs))


def nearest_label(
    data: np.ndarray,
    label: int,
    labels: list[int] | None = None,
) -> np.ndarray:
    """Reassign every voxel of *label* to the closest other non-zero label.

    Parameters
    ----------
    data:
        Integer label array (segmentation volume).
    label:
        Source label whose voxels get reassigned.
    labels:
        Candidate destination labels in priority order (first entry wins
        ties). Defaults to all other non-zero values present in *data*,
        sorted ascending.
    """
    mask_source = data == label
    if not mask_source.any():
        return data.copy()

    present = set(np.unique(data).tolist())
    if labels is None:
        candidates = sorted(v for v in present if v != label and v != 0)
    else:
        candidates = [v for v in labels if v in present]

    if not candidates:
        raise ValueError(f"No other non-zero labels found to map label {label} to")

    candidate_mask = np.isin(data, candidates)
    bbox = _bbox_slices(mask_source | candidate_mask)
    cropped = data[bbox]
    cropped_source = mask_source[bbox]

    best_dist = np.full(cropped.shape, np.inf, dtype=np.float64)
    best_label = np.zeros(cropped.shape, dtype=data.dtype)
    for candidate in candidates:
        dist = ndi.distance_transform_edt(cropped != candidate)
        improved = dist < best_dist
        best_dist[improved] = dist[improved]
        best_label[improved] = candidate

    result = data.copy()
    region = result[bbox]
    region[cropped_source] = best_label[cropped_source]
    return result
