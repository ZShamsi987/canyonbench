"""Measure feature geometry, visibility, and grid occupancy from exact view masks.

Pipeline stage: rendering. ``render`` calls ``derive_feature`` on every feature
mask of every view and writes the resulting ``FeatureDerived`` record (apparent
width, contrast, border reach, grid occupancy, and the resolvable and extinction
flags) into the view manifest, where interventions and metrics read it. The gates
reuse the border-distance and contrast helpers on candidate sites.
"""

from __future__ import annotations

import cv2
import numpy as np

from canyonbench.trace.schemas import CaseType, FeatureDerived


def apparent_widths(mask: np.ndarray) -> tuple[float, float]:
    """Return the minimum and median raster width of a mask, in pixels.

    The width at a foreground pixel is twice its Euclidean distance to the
    nearest background pixel. That distance is at least 1.0, so both values are
    at least 2.0 px for any non-empty mask: a binary raster cannot express a
    sub-pixel feature, which is why ``derive_feature`` prefers the analytic
    apparent width when the true ground width is known. Returns ``(0.0, 0.0)``
    for an empty mask.
    """

    binary = (mask > 0).astype(np.uint8)
    if not binary.any():
        return 0.0, 0.0
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    widths = distance[binary > 0] * 2
    return float(np.min(widths)), float(np.median(widths))


def boundary_distance(mask: np.ndarray) -> float:
    """Closest approach of the mask to any frame border, in pixels."""

    binary = mask > 0
    if not binary.any():
        return 0.0
    rows, columns = np.where(binary)
    height, width = binary.shape
    return float(np.min(np.concatenate([rows, columns, height - rows - 1, width - columns - 1])))


def interior_distance(mask: np.ndarray) -> float:
    """Deepest penetration of the mask away from every frame border, in pixels.

    Resolvability must not depend on ``boundary_distance``: a through-going road
    or river always reaches the border, so its closest approach is zero even when
    it crosses the whole view. What separates a usable feature from a clipped
    corner sliver is how far inside the frame the feature actually reaches.
    """

    binary = mask > 0
    if not binary.any():
        return 0.0
    rows, columns = np.where(binary)
    height, width = binary.shape
    return float(
        np.max(
            np.minimum.reduce(
                [rows, columns, height - rows - 1, width - columns - 1],
            )
        )
    )


def grid_occupancy(mask: np.ndarray, grid_size: int) -> list[str]:
    """Return the ``"row,column"`` IDs of grid cells that contain any mask pixel.

    The view is split into ``grid_size`` by ``grid_size`` cells with rounded
    edges, listed in row-major order. These are the cell IDs that models cite.
    """

    binary = mask > 0
    height, width = binary.shape
    cells: list[str] = []
    for row in range(grid_size):
        y0, y1 = round(row * height / grid_size), round((row + 1) * height / grid_size)
        for column in range(grid_size):
            x0, x1 = round(column * width / grid_size), round((column + 1) * width / grid_size)
            if binary[y0:y1, x0:x1].any():
                cells.append(f"{row},{column}")
    return cells


def grid_target_pixel_counts(mask: np.ndarray, grid_size: int) -> dict[str, int]:
    """Count exact target-mask pixels in every occupied grid cell.

    Returns:
        Map from ``"row,column"`` to pixel count. Empty cells are omitted.
    """

    binary = mask > 0
    height, width = binary.shape
    counts: dict[str, int] = {}
    for row in range(grid_size):
        y0, y1 = round(row * height / grid_size), round((row + 1) * height / grid_size)
        for column in range(grid_size):
            x0, x1 = round(column * width / grid_size), round((column + 1) * width / grid_size)
            count = int(binary[y0:y1, x0:x1].sum())
            if count:
                counts[f"{row},{column}"] = count
    return counts


def local_contrast(image: np.ndarray, mask: np.ndarray, ring_px: int = 8) -> float:
    """Return the grey-level contrast between a mask and the ring of pixels around it.

    The ring holds the background pixels within ``ring_px`` of the mask (square
    dilation). The result is the absolute difference of mean grey levels on a 0-1
    scale, capped at 1, and is 0.0 when the mask or the ring is empty.
    """

    binary = (mask > 0).astype(np.uint8)
    if not binary.any():
        return 0.0
    gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(float) / 255
    kernel = np.ones((ring_px * 2 + 1, ring_px * 2 + 1), np.uint8)
    ring = cv2.dilate(binary, kernel) > 0
    ring &= binary == 0
    if not ring.any():
        return 0.0
    contrast = abs(float(np.mean(gray[binary > 0])) - float(np.mean(gray[ring])))
    return min(1.0, contrast)


def aliasing_risk(mask: np.ndarray) -> float:
    """Return a 0-1 score of how long a mask's outline is relative to its area.

    The external contour perimeter is divided by that of a square of equal area
    and then by 8, and clipped to [0, 1]. A filled square scores about 0.125;
    thin or ragged features score higher.
    """

    binary = (mask > 0).astype(np.uint8)
    if not binary.any():
        return 0.0
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    area = float(np.sum(binary))
    return float(np.clip(perimeter / max(4 * np.sqrt(area), 1) / 8, 0, 1))


def derive_feature(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    case_type: CaseType,
    occlusion_fraction: float = 0,
    minimum_resolvable_width_px: float = 1,
    extinction_width_px: float = 1,
    true_width_m: float | None = None,
    gsd_m_per_px: float | None = None,
    minimum_component_px: int = 4,
    minimum_boundary_distance_px: float = 2,
    minimum_local_contrast: float = 0.03,
    maximum_occlusion_fraction: float = 0.25,
    detector_score: np.ndarray | None = None,
    detector_min_score: float = 0.25,
) -> FeatureDerived:
    """Measure one feature mask in one view and classify its visibility.

    The band width is the analytic apparent width ``true_width_m / gsd_m_per_px``
    when both are given, otherwise the median raster width. A non-empty mask is
    resolvable when it has a component of at least ``minimum_component_px``
    pixels, a band width of at least ``minimum_resolvable_width_px``, an interior
    reach of at least ``minimum_boundary_distance_px``, local contrast of at least
    ``minimum_local_contrast``, and occlusion of at most
    ``maximum_occlusion_fraction``. It is an extinction case only when the band
    width is at most ``extinction_width_px``, the contrast is below
    ``minimum_local_contrast``, and a detector score map is given whose mean over
    the mask is below ``detector_min_score``.

    Args:
        image: RGB view of shape ``(H, W, 3)``.
        mask: Feature mask on the same pixel grid; values above zero are the
            feature.
        case_type: The site's case type for this feature. An extinction result
            overrides it; otherwise a negative stays negative and anything else
            is recorded as positive.
        detector_score: Optional per-pixel exclusion-detector scores in [0, 1].

    Returns:
        The ``FeatureDerived`` record, including occupancy and per-cell pixel
        counts on the 4x4, 6x6, and 8x8 grids. ``resolvability_score`` is a 0-1
        summary weighting raster median width (0.45), contrast (0.35), and the
        unoccluded fraction (0.2).
    """

    binary = mask > 0
    area = int(binary.sum())
    minimum, median = apparent_widths(binary)
    # apparent_widths measures the rasterized mask, whose distance transform is
    # at least 1.0 at every foreground pixel, so `median` floors at 2.0 px and the
    # extinction band (defined below one pixel) is unreachable through it.
    # Projecting the feature's true ground width through this view's GSD is the
    # estimator the band was registered against, so prefer it when available.
    analytic_width = (
        float(true_width_m) / float(gsd_m_per_px) if true_width_m and gsd_m_per_px else None
    )
    width_for_bands = analytic_width if analytic_width is not None else median
    contrast = local_contrast(image, binary)
    component_total, _, component_stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8)
    )
    component_areas = (
        component_stats[1:, cv2.CC_STAT_AREA] if component_total > 1 else np.asarray([], dtype=int)
    )
    valid_components = component_areas[component_areas >= minimum_component_px]
    edge_distance = boundary_distance(binary)
    interior_reach = interior_distance(binary)
    detector_values = detector_score[binary] if detector_score is not None and area else None
    detector_mean = (
        float(np.mean(detector_values))
        if detector_values is not None and detector_values.size
        else None
    )
    score = float(
        np.clip(
            0.45 * min(1, median / max(minimum_resolvable_width_px, 1e-9))
            + 0.35 * min(1, contrast / 0.1)
            + 0.2 * (1 - occlusion_fraction),
            0,
            1,
        )
    )
    extinction = bool(
        area > 0
        and width_for_bands <= extinction_width_px
        and contrast < minimum_local_contrast
        and detector_mean is not None
        and detector_mean < detector_min_score
    )
    resolvable = bool(
        area > 0
        and len(valid_components) > 0
        and width_for_bands >= minimum_resolvable_width_px
        and interior_reach >= minimum_boundary_distance_px
        and contrast >= minimum_local_contrast
        and occlusion_fraction <= maximum_occlusion_fraction
    )
    return FeatureDerived(
        present=bool(area),
        case_type=(
            "extinction" if extinction else "negative" if case_type == "negative" else "positive"
        ),
        area_px=area,
        area_fraction=area / binary.size,
        component_count=len(valid_components),
        largest_component_px=(int(np.max(component_areas)) if len(component_areas) else 0),
        minimum_width_px=minimum,
        median_width_px=median,
        apparent_width_px=analytic_width,
        true_width_m=true_width_m,
        boundary_distance_px=edge_distance,
        interior_distance_px=interior_reach,
        occlusion_fraction=occlusion_fraction,
        local_contrast=contrast,
        detector_mean_score=detector_mean,
        aliasing_risk=aliasing_risk(binary),
        resolvability_score=score,
        resolvable=resolvable,
        extinction=extinction,
        grid_occupancy={f"{size}x{size}": grid_occupancy(binary, size) for size in (4, 6, 8)},
        grid_target_pixel_counts={
            f"{size}x{size}": grid_target_pixel_counts(binary, size) for size in (4, 6, 8)
        },
    )
