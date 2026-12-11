"""Probabilistic geometric consistency update (Sec. IV-B.3, Eq. 7-9).

Each fused 3D point belonging to an object is treated as a random variable
whose occupancy is confirmed or contradicted by re-projecting it into the
current depth frame and comparing the projected depth against the raw
sensor reading. The resulting per-point evidence is fused recursively via a
log-odds occupancy filter (Eq. 8), which is what lets SuperMap prune stale
map content (occlusions, relocations, removals) without discarding points
that are merely temporarily out of view.

The paper's Gaussian sensor noise, p(Δd) ~ N(0, σ²), enters through the
threshold τ_ε of Eq. 9: a residual within τ_ε (a few σ) is consistent with
noise. The inverse sensor model P(o_k | Q_t) is then a constant per state
(:func:`inverse_sensor_model`), not a function of Δd; the paper gives no
other form (doc/paper-review-2026-09-25.md, D7).
"""
from __future__ import annotations

from enum import IntEnum

import numpy as np

from semantic_mapping import native

from semantic_mapping.geometry_utils import invert_se3, project_points

# Clamp bounds for the log-odds accumulator, standard practice in occupancy-grid
# mapping to keep a single outlier measurement from permanently pinning a value.
LOG_ODDS_MIN = -8.0
LOG_ODDS_MAX = 8.0


class GeometricState(IntEnum):
    """Classification codes, stored in a plain int array (not an object array of
    enum members): vectorized ``==`` against a ``str``-mixin Enum scalar is
    unreliable across numpy versions, silently comparing false even when the
    array does hold the expected member. Plain ints sidestep that entirely.
    """

    OBSERVABLE = 0
    """|delta_d| <= tau_eps: sensor confirms the point (Eq. 9, case 1)."""

    UNOBSERVABLE = 1
    """delta_d > tau_eps: point lies behind the observed surface, i.e. occluded."""

    DISAPPEARED = 2
    """delta_d < -tau_eps: point lies in front of the observed surface, i.e. empty space now."""

    OUT_OF_VIEW = 3
    """Projects outside the image or has no valid depth reading; no evidence either way."""


def logit(p: float | np.ndarray) -> float | np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1.0 - p))


def log_odds_to_prob(log_odds: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-log_odds))


def project_and_classify(
    K: np.ndarray,
    T_world_from_cam: np.ndarray,
    depth_image: np.ndarray,
    points_world: np.ndarray,
    tau_eps: float,
    contradiction_window_px: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify each world-frame point per Eq. (9) and return where it projects.

    ``contradiction_window_px`` (radius, 0 = off) makes the DISAPPEARED
    verdict conservative at silhouettes: a point is only "seen through" when
    the sensor surface lies behind it at every valid pixel of the
    (2r+1)^2 window around its projection, i.e. against the *nearest*
    reading nearby. A point on an object's outline whose rounded pixel
    lands on the background, while its neighbours still see the object, is
    left without evidence instead of being contradicted, so edges no longer
    erode one rounding error at a time.

    Returns
    -------
    states : int array of :class:`GeometricState` codes, one per point.
    delta_d : array of signed depth residuals (NaN where undefined).
    pixels : (N, 2) int array of rounded (u, v) image coordinates; only
        meaningful for points whose state is not ``OUT_OF_VIEW``.
    """
    n = points_world.shape[0]
    if n:
        # Keep the existing calibrated NumPy transform/matrix multiplication
        # so a different FP contraction cannot change a measured gate.
        T_cam_from_world = invert_se3(T_world_from_cam)
        pixels, d_proj = project_points(K, T_cam_from_world, points_world)
        kernels = native.object_kernels
        if (kernels is not None and hasattr(kernels,"classify_object_projection")
                and depth_image.dtype == np.float64 and np.isfinite(tau_eps) and tau_eps >= 0
                and int(contradiction_window_px) >= 0):
            return kernels.classify_object_projection(pixels,d_proj,depth_image,tau_eps,int(contradiction_window_px))
    states = np.full(n, int(GeometricState.OUT_OF_VIEW), dtype=np.int64)
    delta_d = np.full(n, np.nan, dtype=np.float64)
    pixels_int = np.full((n, 2), -1, dtype=np.int64)

    if n == 0:
        return states, delta_d, pixels_int

    h, w = depth_image.shape
    us = np.round(pixels[:, 0]).astype(np.int64)
    vs = np.round(pixels[:, 1]).astype(np.int64)
    in_front = np.isfinite(d_proj) & (d_proj > 1e-6)
    in_frame = (us >= 0) & (us < w) & (vs >= 0) & (vs < h)
    valid = in_front & in_frame
    pixels_int[valid, 0] = us[valid]
    pixels_int[valid, 1] = vs[valid]

    sensor_depth = np.full(n, np.nan, dtype=np.float64)
    sensor_depth[valid] = depth_image[vs[valid], us[valid]]
    has_reading = valid & np.isfinite(sensor_depth) & (sensor_depth > 0)

    delta = d_proj - sensor_depth
    delta_d[has_reading] = delta[has_reading]

    observable = has_reading & (np.abs(delta) <= tau_eps)
    unobservable = has_reading & (delta > tau_eps)
    disappeared = has_reading & (delta < -tau_eps)
    radius = int(contradiction_window_px)
    if radius > 0 and np.any(disappeared):
        idx = np.flatnonzero(disappeared)
        nearest = sensor_depth[idx].copy()
        for dv in range(-radius, radius + 1):
            for du in range(-radius, radius + 1):
                if du == 0 and dv == 0:
                    continue
                u = np.clip(us[idx] + du, 0, w - 1)
                v = np.clip(vs[idx] + dv, 0, h - 1)
                reading = depth_image[v, u]
                ok = np.isfinite(reading) & (reading > 0)
                nearest = np.where(ok, np.minimum(nearest, reading), nearest)
        disappeared[idx] = d_proj[idx] - nearest < -tau_eps

    states[observable] = GeometricState.OBSERVABLE
    states[unobservable] = GeometricState.UNOBSERVABLE
    states[disappeared] = GeometricState.DISAPPEARED
    # remaining entries keep GeometricState.OUT_OF_VIEW

    return states, delta_d, pixels_int


def project_and_classify_many(
    K: np.ndarray,
    T_world_from_cam: np.ndarray,
    depth_image: np.ndarray,
    point_sets: list[np.ndarray],
    tau_eps: float,
    contradiction_window_px: int = 0,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """:func:`project_and_classify` for several point sets in one pass.

    Every step classifies each point on its own (the camera transform is a
    4x4 product per point), so projecting the concatenation and splitting
    the result gives each set exactly what its own call gives, for one
    call's overhead instead of one per object.
    """
    sizes = [points.shape[0] for points in point_sets]
    if not sizes:
        return []
    points = np.concatenate([np.asarray(p, dtype=np.float64).reshape(-1, 3) for p in point_sets])
    states, delta_d, pixels = project_and_classify(
        K, T_world_from_cam, depth_image, points, tau_eps, contradiction_window_px)
    bounds = np.cumsum([0] + sizes)
    return [(states[a:b], delta_d[a:b], pixels[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]


def classify_points(
    K: np.ndarray,
    T_world_from_cam: np.ndarray,
    depth_image: np.ndarray,
    points_world: np.ndarray,
    tau_eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify each world-frame point per Eq. (9); see :func:`project_and_classify`."""
    states, delta_d, _pixels = project_and_classify(K, T_world_from_cam, depth_image, points_world, tau_eps)
    return states, delta_d


def inverse_sensor_model(
    states: np.ndarray,
    p_hit: float = 0.9,
    p_miss: float = 0.1,
    p_unknown: float = 0.5,
) -> np.ndarray:
    """Map the thresholded geometric-consistency classification to P(o_k | Q_t)."""
    probabilities = np.full(states.shape, p_unknown, dtype=np.float64)
    probabilities[states == GeometricState.OBSERVABLE] = p_hit
    probabilities[states == GeometricState.DISAPPEARED] = p_miss
    # UNOBSERVABLE (occluded) and OUT_OF_VIEW carry no evidence -> p_unknown,
    # which is a logit of 0 and therefore leaves the log-odds unchanged.
    return probabilities


def update_log_odds(prior_log_odds: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Recursive log-odds fusion, Eq. (8): L(o_k | Q_1:t) = L(o_k | Q_1:t-1) + logit(P(o_k | Q_t))."""
    updated = prior_log_odds + logit(probabilities)
    return np.clip(updated, LOG_ODDS_MIN, LOG_ODDS_MAX)


def update_object_points(
    K: np.ndarray,
    T_world_from_cam: np.ndarray,
    depth_image: np.ndarray,
    points_world: np.ndarray,
    prior_log_odds: np.ndarray,
    tau_eps: float,
    p_hit: float = 0.9,
    p_miss: float = 0.1,
    p_unknown: float = 0.5,
    contradiction_window_px: int = 0,
    classification: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One fused geometric-consistency step for all points of an object.

    Returns the updated per-point log-odds, the raw classification (so callers
    can restrict semantic updates to points classified
    :attr:`GeometricState.OBSERVABLE`), and each point's projected pixel.
    ``classification`` passes the (states, pixels) of these points computed
    in advance (:func:`project_and_classify_many`) instead of projecting here.
    """
    if classification is None:
        states, _delta_d, pixels = project_and_classify(
            K, T_world_from_cam, depth_image, points_world, tau_eps, contradiction_window_px)
    else:
        states, pixels = classification
    probabilities = inverse_sensor_model(states, p_hit=p_hit, p_miss=p_miss, p_unknown=p_unknown)
    new_log_odds = update_log_odds(prior_log_odds, probabilities)
    return new_log_odds, states, pixels


def min_contradiction_prune_threshold(prune_threshold: float, min_contradictions: int,
                                     p_miss: float = 0.1) -> float:
    """Prune threshold such that a fresh point (log-odds 0) needs at least
    ``min_contradictions`` contradicting frames before it is pruned.

    Each contradiction adds ``logit(p_miss)`` (-2.2 at the default 0.1), so a
    threshold of -1.5 let a single glitched frame -- a pose jump, a depth
    dropout at a silhouette -- delete a new point for good. The configured
    threshold is lowered to half a step past ``min_contradictions - 1``
    contradictions; it is never raised. ``min_contradictions <= 1`` returns
    the configured threshold unchanged.
    """
    if min_contradictions <= 1:
        return float(prune_threshold)
    step = float(logit(p_miss))
    return float(min(prune_threshold, (min_contradictions - 0.5) * step))


def prune_mask(log_odds: np.ndarray, prune_threshold: float = -1.5) -> np.ndarray:
    """Boolean mask of points whose occupancy evidence has fallen below threshold."""
    return log_odds < prune_threshold


def occupied_fraction(log_odds: np.ndarray) -> float:
    """Fraction of points not contradicted by evidence.

    A point at the neutral prior (log-odds 0, p = 0.5) counts as occupied: it
    was just back-projected from a detection and simply hasn't been re-observed
    yet, which is not evidence of absence. Only accumulated negative evidence
    (Eq. 9 "disappeared" classifications) moves a point below the line.
    """
    if log_odds.size == 0:
        return 0.0
    return float(np.mean(log_odds >= 0.0))
