"""O1/O2 observed normal-aligned object envelopes; no landmark/SLAM feedback.

The fixed map is explicitly Z-up. Normal signs and axis exchanges are
ambiguous; a previous valid yaw selects an equivalent representation only.
A valid fit describes measured geometry, not a known physical object center.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum
import hashlib
import math
import time

import numpy as np
from scipy.spatial import cKDTree

from semantic_mapping import native
from semantic_mapping.types import ObjectStatus


class BoxStatus(IntEnum):
    VALID = 0
    INSUFFICIENT_NORMALS = 1
    INSUFFICIENT_PATCHES = 2
    AMBIGUOUS_DIRECTIONS = 3
    INVALID_INPUT = 4


@dataclass(frozen=True)
class ObbPolicy:
    normal_radius: float = .35
    max_neighbors: int = 32
    min_neighbors: int = 5
    min_planarity: float = .08
    patch_size: float = .35
    patch_vote_cap: float = 4.
    min_horizontal: float = .8
    angular_tolerance_deg: float = 18.
    min_consensus: float = .50
    min_inlier_fraction: float = .70
    min_normals: int = 6
    min_patches: int = 2

    def __post_init__(self):
        if (not np.isfinite([self.normal_radius, self.patch_size, self.patch_vote_cap]).all()
                or min(self.normal_radius, self.patch_size, self.patch_vote_cap) <= 0
                or not 3 <= self.min_neighbors <= self.max_neighbors
                or not 0 <= self.min_planarity <= 1
                or not 0 < self.min_horizontal <= 1
                or not 0 < self.angular_tolerance_deg < 45
                or not 0 <= self.min_consensus <= 1
                or not 0 < self.min_inlier_fraction <= 1
                or min(self.min_normals, self.min_patches) < 1):
            raise ValueError("invalid object OBB policy")


@dataclass(frozen=True)
class BoxFit:
    status: BoxStatus
    center: np.ndarray
    dimensions: np.ndarray
    yaw: float = 0.
    consensus: float = 0.
    inlier_fraction: float = 0.
    angular_rms: float = 0.
    supported_points: int = 0
    reliable_normals: int = 0
    horizontal_normals: int = 0
    patches: int = 0
    capture_count: int = 0

    @property
    def valid(self):
        return self.status == BoxStatus.VALID


def _invalid(status, count=0, **kwargs):
    return BoxFit(status, np.zeros(3), np.zeros(3), supported_points=count, **kwargs)


def backend():
    k = native.object_obb_kernels
    if (native.kernels is not None and hasattr(k, "object_surface_normals")
            and hasattr(k, "fit_gravity_object_box")):
        return k
    return None


def _points_array(points):
    points = np.asarray(points, dtype=np.float64, order="C")
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("object normals require finite Nx3 points")
    return points


def object_normals(points, policy=ObbPolicy()):
    """Local normals, reliable flags, planarity values and neighbor counts."""
    points = _points_array(points)
    k = backend()
    if k is not None:
        return k.object_surface_normals(points, policy.normal_radius, policy.max_neighbors,
                                        policy.min_neighbors, policy.min_planarity)
    n = len(points)
    normals = np.zeros((n, 3))
    reliability = np.zeros(n, bool)
    quality = np.zeros(n)
    counts = np.zeros(n, np.int32)
    if not n:
        return normals, reliability, quality, counts
    radius = policy.normal_radius
    neighborhoods = cKDTree(points).query_ball_point(points, radius)
    for i, row in enumerate(neighborhoods):
        indices = np.asarray(row, np.int64)
        delta = points[indices] - points[i]
        squared = (delta[:, 0]**2 + delta[:, 1]**2) + delta[:, 2]**2
        keep = squared < radius*radius
        indices, squared = indices[keep], squared[keep]
        indices = indices[np.lexsort((indices, squared))[:policy.max_neighbors]]
        counts[i] = len(indices)
        if not len(indices):
            normals[i, 0] = 1.
            continue
        neighborhood = points[indices] - points[indices[0]]
        centered = neighborhood - neighborhood.mean(axis=0)
        eigen, basis = np.linalg.eigh(centered.T @ centered / len(indices))
        normals[i] = basis[:, 0]
        quality[i] = np.clip((eigen[1]-eigen[0])/max(eigen[2], 1e-12), 0., 1.)
        reliability[i] = (len(indices) >= policy.min_neighbors and eigen[1] > 1e-10
                          and eigen[0] <= .1*max(eigen.sum(), 1e-12)
                          and quality[i] >= policy.min_planarity)
    return normals, reliability, quality, counts


def _wrap(angle, period):
    return (angle+period/2.) % period - period/2.


def _modal_direction(x, y, w, gx, gy, limit):
    """Heaviest circular interval of width 2*limit in fourth-angle space."""
    angles = np.arctan2(y, x)
    order = np.argsort(angles, kind="stable")
    theta = np.concatenate((angles[order], angles[order]+2.*math.pi))
    weights = np.tile(w[order], 2)
    best = (-1., -math.inf)
    bx, by = 1., 0.
    end, score = 0, 0.
    for start in range(len(order)):
        while end < start+len(order) and theta[end]-theta[start] <= 2.*limit:
            score += weights[end]
            end += 1
        if score >= best[0]:
            mid = .5*(theta[start]+theta[end-1])
            cx, cy = math.cos(mid), math.sin(mid)
            rank = (score, cx*gx+cy*gy)
            if rank > best:
                best, bx, by = rank, cx, cy
        if end == start+len(order):
            break
        score -= weights[start]
    return bx, by


def fit_gravity_box(points, normals, reliable, planarity, weight, voxel_size, trim_percentile,
                    policy=ObbPolicy(), previous_yaw=math.nan):
    """Robust, map-aligned yaw fit over aligned supported object records."""
    points = _points_array(points)
    normals = np.asarray(normals, dtype=np.float64)
    reliable, planarity, weight = np.asarray(reliable, bool), np.asarray(planarity, float), np.asarray(weight, float)
    n = len(points)
    if (normals.shape != points.shape or any(a.shape != (n,) for a in (reliable, planarity, weight))
            or not np.isfinite(planarity).all() or not np.isfinite(weight).all()
            or np.any((planarity < 0) | (planarity > 1)) or np.any(weight < 0)
            or not np.isfinite(voxel_size) or voxel_size <= 0 or not 0 <= trim_percentile < 50):
        raise ValueError("invalid aligned oriented box inputs")
    angle_limit = math.radians(policy.angular_tolerance_deg)
    k = backend()
    if k is not None:
        fit = k.fit_gravity_object_box(points, normals, reliable, planarity, weight, voxel_size, trim_percentile,
                                       policy.patch_size, policy.patch_vote_cap, policy.min_horizontal,
                                       angle_limit, policy.min_consensus, policy.min_inlier_fraction,
                                       policy.min_normals, policy.min_patches, previous_yaw)
        fit["status"] = BoxStatus(fit["status"])
        return BoxFit(**fit)
    # Reference path: same fourth-angle and spatial patch policy, retaining
    # a distinct numerical implementation for parity testing.
    length = np.linalg.norm(normals, axis=1)
    horizontal = np.linalg.norm(normals[:, :2], axis=1)
    weights = weight*planarity
    good = reliable & np.isfinite(length) & (length > 0.) & (horizontal >= policy.min_horizontal*length) & (weights > 0)
    stats = {"reliable_normals": int(reliable.sum()), "horizontal_normals": int(good.sum())}
    if not good.any():
        return _invalid(BoxStatus.INSUFFICIENT_NORMALS, n, **stats)
    xyz = points[good]
    cells = np.floor((xyz-points.min(axis=0))/policy.patch_size).astype(np.int64)
    _, patch = np.unique(cells, axis=0, return_inverse=True)
    patch = patch.ravel()
    totals = np.bincount(patch, weights=weights[good])
    w = weights[good]*np.minimum(1., policy.patch_vote_cap/totals[patch])
    stats["patches"] = len(totals)
    if stats["horizontal_normals"] < policy.min_normals:
        return _invalid(BoxStatus.INSUFFICIENT_NORMALS, n, **stats)
    if stats["patches"] < policy.min_patches:
        return _invalid(BoxStatus.INSUFFICIENT_PATCHES, n, **stats)
    theta = 4.*np.arctan2(normals[good,1], normals[good,0])
    x,y = np.cos(theta),np.sin(theta)
    total = float(w.sum())
    gx,gy = float(w@x),float(w@y)
    stats["consensus"] = min(1., math.hypot(gx,gy)/total)

    def distance(dx, dy):
        return np.arctan2(np.abs(x*dy-y*dx), x*dx+y*dy)

    # Keep exact boundary samples through the fourth-angle round trip.
    limit = 4.*angle_limit + 64.*np.finfo(float).eps
    sx, sy = gx, gy
    if (gx == 0. and gy == 0.) or np.any(distance(gx, gy) > limit):
        bx, by = _modal_direction(x, y, w, gx, gy, limit)
        inside = distance(bx, by) <= limit
        sx,sy = float(w[inside]@x[inside]),float(w[inside]@y[inside])
    norm = math.hypot(sx,sy)
    if not norm:
        return _invalid(BoxStatus.AMBIGUOUS_DIRECTIONS, n, **stats)
    residual = distance(sx/norm, sy/norm)/4.
    inside = residual <= limit/4.
    mass = float(w[inside].sum())
    stats["inlier_fraction"] = min(1., mass/total)
    stats["angular_rms"] = float(np.sqrt(np.sum(w[inside]*residual[inside]**2)/mass)) if mass else 0.
    if stats["consensus"] < policy.min_consensus or stats["inlier_fraction"] < policy.min_inlier_fraction:
        return _invalid(BoxStatus.AMBIGUOUS_DIRECTIONS,n,**stats)
    period = math.pi/2.
    yaw = _wrap(math.atan2(sy,sx)/4.,period)
    if math.isfinite(previous_yaw):
        delta = (_wrap(previous_yaw,2.*math.pi)-yaw)/period
        # C++ round is nearest, ties away from zero.
        shifts = math.copysign(math.floor(abs(delta)+.5),delta)
        yaw = _wrap(yaw+shifts*period,2.*math.pi)
    center,dimensions = bounds_at_yaw(points,voxel_size,trim_percentile,yaw)
    return BoxFit(BoxStatus.VALID,center,dimensions,yaw=yaw,supported_points=n,**stats)


def bounds_at_yaw(points, voxel_size, trim_percentile, yaw):
    """Fit only measured extents in an established gravity-aligned basis."""
    points = _points_array(points)
    if (not len(points) or not np.isfinite(voxel_size) or voxel_size <= 0
            or not 0 <= trim_percentile < 50 or not math.isfinite(yaw)):
        raise ValueError("invalid fixed-yaw bounds")
    k = backend()
    if k is not None and hasattr(k,"gravity_obb_bounds"):
        return k.gravity_obb_bounds(points,voxel_size,trim_percentile,yaw)
    c,s = math.cos(yaw),math.sin(yaw)
    basis = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    local = (points-points[0])@basis
    lo,hi = np.percentile(local,[trim_percentile,100.-trim_percentile],axis=0)
    center = points[0]+basis@((lo+hi)/2.)
    dimensions = hi-lo+voxel_size*np.array([abs(c)+abs(s),abs(c)+abs(s),1.])
    return center,dimensions


def _digest(a):
    return hashlib.blake2b(np.ascontiguousarray(a),digest_size=16).digest()


@dataclass
class _CachedFit:
    key: tuple
    normals: tuple
    fit_key: tuple
    fit: BoxFit
    previous_yaw: float


class OrientedBoxCache:
    """Read-only shadow geometry cache, bounded by displayed object IDs.

    Content digests preserve correctness with the supported writable native
    record views. Normal queries repeat only when the qualified geometry
    changes; support-only changes rerun the cheap direction/bounds stage.
    """
    def __init__(self, policy=ObbPolicy()):
        self.policy = policy
        self.entries = {}
        self.last_metrics = {}

    def clear(self):
        self.entries.clear()
        self.last_metrics = {}

    def evaluate(self, object_map, objects):
        started = time.perf_counter()
        metrics = {"normal_ms":0.,"fit_ms":0.,"normal_recomputed":0,"fit_recomputed":0,"cache_hits":0,
                 "supported_points":0,"normal_points_recomputed":0,"valid":0,"evaluated":0}
        fits = {}
        seen = set()
        k = backend()
        for obj in objects:
            if (obj.status not in (ObjectStatus.ACTIVE,ObjectStatus.OCCLUDED)
                    or not object_map.has_trusted_geometry(obj)):
                continue
            seen.add(obj.instance_id)
            metrics["evaluated"] += 1
            points, indices = object_map._box_points(obj, with_indices=True)
            points = np.ascontiguousarray(points,dtype=np.float64)
            n = len(points)
            metrics["supported_points"] += n
            if not len(points) or not np.isfinite(points).all():
                fits[obj.instance_id] = _invalid(BoxStatus.INVALID_INPUT,n)
                self.entries.pop(obj.instance_id,None)
                continue
            weights = np.ones(n)
            if object_map.tracks_support and len(obj.point_support) == len(obj.points_world):
                support = obj.point_support if indices is None else obj.point_support[indices]
                weights = np.where(np.isfinite(support),np.clip(support,1.,4.),0.)
            captures = obj.point_capture
            capture_count = 0
            if len(captures) == len(obj.points_world):
                anchors = captures if indices is None else captures[indices]
                capture_count = int(len(np.unique(anchors[anchors >= 0])))
            key = (_digest(points),n,k,self.policy)
            entry = self.entries.get(obj.instance_id)
            previous = entry.previous_yaw if entry is not None else math.nan
            fit_key = (key,_digest(weights),object_map.voxel_size,object_map.bbox_trim_percentile)
            if entry is not None and fit_key == entry.fit_key:
                metrics["cache_hits"] += 1
                fit = entry.fit
            else:
                try:
                    if entry is None or entry.key != key:
                        t = time.perf_counter()
                        normals = object_normals(points,self.policy)
                        metrics["normal_ms"] += (time.perf_counter()-t)*1000.
                        metrics["normal_recomputed"] += 1
                        metrics["normal_points_recomputed"] += n
                    else:
                        normals = entry.normals
                    t = time.perf_counter()
                    fit = fit_gravity_box(points,*normals[:3],weights,object_map.voxel_size,
                                         object_map.bbox_trim_percentile,self.policy,previous)
                    metrics["fit_ms"] += (time.perf_counter()-t)*1000.
                    metrics["fit_recomputed"] += 1
                    self.entries[obj.instance_id] = _CachedFit(key,normals,fit_key,fit,fit.yaw if fit.valid else previous)
                except ValueError:
                    fit = _invalid(BoxStatus.INVALID_INPUT,n)
                    self.entries.pop(obj.instance_id,None)
            fits[obj.instance_id] = replace(fit,capture_count=capture_count)
            metrics["valid"] += int(fit.valid)
        for i in self.entries.keys()-seen:
            del self.entries[i]
        metrics["total_ms"] = (time.perf_counter()-started)*1000.
        self.last_metrics = metrics
        return fits
