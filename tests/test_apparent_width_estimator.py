"""Tests for the apparent-width estimators in ``trace.derived``.

The extinction band is defined below one pixel, which a binary raster cannot
express. ``apparent_widths`` measures the rasterized mask, and the distance
transform is at least 1.0 at every foreground pixel, so the raster width floors at
2.0 px for every non-empty mask: a band defined as "median width <= 1 px" can never
be satisfied through it. ``derive_feature`` therefore prefers the true ground width
projected through the view's GSD, the quantity the band was registered against.
"""

from __future__ import annotations

import numpy as np

from canyonbench.trace.derived import apparent_widths, derive_feature


def _hairline(size: int = 64) -> np.ndarray:
    """Return a one-pixel-wide vertical line, the thinnest feature a raster can hold."""

    mask = np.zeros((size, size), dtype=np.uint8)
    mask[:, size // 2] = 1
    return mask


def test_rasterised_width_cannot_go_below_two_pixels() -> None:
    _, median = apparent_widths(_hairline())
    assert median == 2.0
    # The floor is a property of the raster, not of this particular mask.
    for width in (1, 2, 3):
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[:, 32 : 32 + width] = 1
        assert apparent_widths(mask)[1] >= 2.0


def test_analytic_width_expresses_the_sub_pixel_regime() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = _hairline()
    # An 11.6 m road at 17.06 m/px is 0.68 px across: inside the band.
    feature = derive_feature(
        image,
        mask,
        case_type="positive",
        true_width_m=11.6,
        gsd_m_per_px=17.06,
        detector_score=np.zeros((64, 64), dtype=float),
    )
    assert feature.apparent_width_px is not None
    assert feature.apparent_width_px < 1.0
    # The raster statistic still reports its floor, so the two must not be conflated.
    assert feature.median_width_px == 2.0


def test_raster_underestimates_width_even_when_resolved() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[:, 30:36] = 1  # six pixels across
    feature = derive_feature(image, mask, case_type="positive", true_width_m=12.0, gsd_m_per_px=2.0)
    # The analytic estimator recovers the true 12 m / 2 m-per-px = 6 px.
    assert feature.apparent_width_px == 6.0
    # The raster statistic is the median of 2*distance across the band, i.e. the
    # median of [2, 4, 6, 6, 4, 2] = 4.0, so it understates the width by a third
    # even where the feature is comfortably resolved.
    assert feature.median_width_px == 4.0
    assert feature.median_width_px < feature.apparent_width_px


def test_falls_back_to_the_raster_when_geometry_is_unknown() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    feature = derive_feature(image, _hairline(), case_type="positive")
    assert feature.apparent_width_px is None
    assert feature.median_width_px == 2.0
