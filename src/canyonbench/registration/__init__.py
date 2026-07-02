"""Register real-flight frames to georeferenced maps.

Homographies are fitted from manual control points and accepted only if
held-out points reproject within a metric threshold (``homography`` and
``batch``). ``reference`` downloads the NAIP orthoimagery used as the map,
``overlay`` warps map layers into frame pixels, and ``geometry`` gives
nadir-camera footprint and ground-sample-distance estimates.
"""
