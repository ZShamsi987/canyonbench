"""Bring georeferenced map layers into frame pixel coordinates.

Requires the ``registration`` extra (OpenCV and rasterio).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast

import numpy as np

from canyonbench.exceptions import DataValidationError


def _cv2() -> Any:
    """Import OpenCV, explaining which extra to install if it is missing."""
    try:
        import cv2
    except ImportError as exc:
        raise DataValidationError("Overlay warping requires the registration extra") from exc
    return cv2


def warp_reference_to_frame(
    reference: np.ndarray,
    image_to_reference_h: np.ndarray,
    *,
    image_width: int,
    image_height: int,
    nearest: bool = True,
) -> np.ndarray:
    """Warp a reference raster into a frame's pixel grid.

    Args:
        reference: Raster in reference (map) pixel coordinates.
        image_to_reference_h: 3x3 homography from frame to reference pixels;
            it is inverted here.
        image_width: Output width in pixels.
        image_height: Output height in pixels.
        nearest: Use nearest-neighbour sampling, which preserves class codes
            and mask values; otherwise bilinear.

    Returns:
        The warped raster; pixels that map outside the reference are 0.

    Raises:
        DataValidationError: If the homography is not 3x3 or OpenCV is missing.
    """
    if image_to_reference_h.shape != (3, 3):
        raise DataValidationError("Homography must be a 3x3 matrix")
    cv2 = _cv2()
    reference_to_image = np.linalg.inv(image_to_reference_h)
    interpolation = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cast(
        np.ndarray,
        cv2.warpPerspective(
            reference,
            reference_to_image,
            (image_width, image_height),
            flags=interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ),
    )


def rasterize_reference_shapes(
    shapes: Iterable[tuple[Any, int]],
    *,
    out_shape: tuple[int, int],
    transform: Any,
) -> np.ndarray:
    """Burn ``(geometry, value)`` pairs into a uint8 raster on a reference grid.

    Args:
        shapes: Geometries with the value to burn for each.
        out_shape: Output ``(rows, columns)``.
        transform: Affine transform of the reference grid.

    Raises:
        DataValidationError: If rasterio is not installed.
    """
    try:
        from rasterio.features import rasterize  # type: ignore[import-untyped]
    except ImportError as exc:
        raise DataValidationError("Vector rasterization requires the registration extra") from exc
    return cast(
        np.ndarray,
        rasterize(
            shapes=shapes,
            out_shape=out_shape,
            transform=transform,
            fill=0,
            dtype="uint8",
        ),
    )
