"""Bayesian semantic label fusion (Sec. IV-B.4, Eq. 10).

Open-vocabulary detectors are intermittent and view-dependent: the same
physical object may be reported as "chair" from one angle and "seat" (or
misclassified entirely) from another. Each object instance therefore keeps a
categorical belief over labels and fuses new detections recursively via
Bayes' rule, which suppresses transient misclassifications instead of
letting the last detection silently overwrite the label.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from semantic_mapping import native

if TYPE_CHECKING:
    import numpy as np

LabelBelief = dict[str, float]


P_SELF = 0.85
P_OTHER = 0.05
P_SELF_CORROBORATED = 0.95
NEW_LABEL_PRIOR = 1e-4
"""Mass a label enters an instance's belief with the first time it is observed
there, and below which a label is dropped again. With a detection at score
0.9 moving the odds about 15:1, a label the instance has not taken overturns
its belief on the fourth consistent observation: often enough for a genuine
change of label, rarely enough that a detector flickering between two labels
one time in five (a run of four flips) relabels a well-established object.
At 1e-3 three flips did, a run the stress scene's 20% flicker produces for
about one object in four over 60 frames."""
"""Detector hit probability for an observation whose detection geometrically
confirmed the instance's existing points (ObjectMap.update_matched): stronger
evidence is a sharper likelihood in the one Eq. (10) update per frame, not a
second update, which would square the likelihood ratio."""


def new_belief(label: str, score: float, prior: float = 1.0) -> LabelBelief:
    """Initialize the categorical belief for a freshly spawned instance.

    The belief is a normalized distribution from the start -- the only label
    under consideration holds all the mass -- so ``label_confidence`` means
    the same thing before and after the first Eq. (10) update. The detector
    score enters every later update as the strength of the likelihood.
    ``score`` and ``prior`` are kept for API compatibility.
    """
    del score, prior
    return {label: 1.0}


def bayesian_label_update(
    belief: LabelBelief,
    observed_label: str,
    observed_score: float,
    p_self: float = P_SELF,
    p_other: float = P_OTHER,
    new_label_prior: float = NEW_LABEL_PRIOR,
) -> LabelBelief:
    """Fuse one detector observation z_t into the instance's label posterior.

    Implements P(L_j = c | z_1:t) = eta * P(z_t | L_j = c) * P(L_j = c | z_1:t-1)
    (Eq. 10). The detector confusion matrix P(z_t | L_j = c) is approximated
    as a two-level model: probability ``p_self`` (scaled by the detector's
    reported confidence) that the observation matches the true label, and a
    uniform ``p_other`` confusion probability spread over every other label
    currently under consideration for this instance. Labels never before
    seen for this instance are admitted with a small prior mass so repeated
    corroborating detections can still promote them.
    """
    if not belief:
        return new_belief(observed_label, observed_score)

    if hasattr(native.object_record_kernels, "observe_label"):
        return native.object_record_kernels.observe_label(
            belief, observed_label, observed_score, p_self, p_other, new_label_prior, 0.)
    working = dict(belief)
    if observed_label not in working:
        working[observed_label] = new_label_prior

    effective_p_self = p_other + float(observed_score) * (p_self - p_other)
    if not all(math.isfinite(x) and x >= 0 for x in (effective_p_self, p_other)):
        raise ValueError("invalid label likelihood")

    unnormalized: LabelBelief = {}
    for label, prior_prob in working.items():
        likelihood = effective_p_self if label == observed_label else p_other
        unnormalized[label] = prior_prob * likelihood

    total = _total_mass(unnormalized)
    if total == 0.0:
        # An impossible observation cannot add probability mass. Preserve
        # the pre-observation distribution without the proposed label.
        unnormalized = belief
        total = _total_mass(belief)
        if total == 0.0:
            raise ValueError("invalid total label mass")

    return {label: value / total for label, value in unnormalized.items()}


def _total_mass(belief: LabelBelief) -> float:
    if any(not math.isfinite(x) or x < 0 for x in belief.values()):
        raise ValueError("invalid label mass")
    return math.fsum(belief.values())


def fuse_label(belief: LabelBelief, label: str, score: float, p_self: float) -> LabelBelief:
    """Fuse and prune a matched object's label in one native call."""
    if hasattr(native.object_record_kernels, "observe_label"):
        return native.object_record_kernels.observe_label(
            belief, label, score, p_self, P_OTHER, NEW_LABEL_PRIOR, NEW_LABEL_PRIOR)
    return prune_low_confidence_labels(bayesian_label_update(belief, label, score, p_self))


def prune_low_confidence_labels(belief: LabelBelief, min_prob: float = NEW_LABEL_PRIOR) -> LabelBelief:
    """Drop negligible-probability label candidates and renormalize."""
    kept = {label: prob for label, prob in belief.items() if prob >= min_prob}
    if not kept:
        return belief
    total = _total_mass(kept)
    if total == 0.0:
        raise ValueError("invalid total label mass")
    return {label: prob / total for label, prob in kept.items()}


def best_label(belief: LabelBelief) -> tuple[str, float]:
    if not belief:
        return "unknown", 0.0
    label, prob = max(belief.items(), key=lambda kv: kv[1])
    return label, prob


def update_point_membership(
    membership: "np.ndarray",
    observable: "np.ndarray",
    inside_detection: "np.ndarray",
    p_inside: float = 0.8,
    p_outside: float = 0.3,
    clamp: float = 8.0,
) -> "np.ndarray":
    """Per-point instance-membership update, the point-level half of Sec. IV-B.4.

    For points the geometry confirms as observable this frame, being inside
    the detected region is evidence the point belongs to the instance
    (``p_inside``); being visible yet outside it is evidence it doesn't
    (``p_outside``). Points that are occluded or out of view carry no
    evidence and are left unchanged.
    """
    import numpy as np

    updated = membership.copy()
    inside = observable & inside_detection
    outside = observable & ~inside_detection
    updated[inside] += np.log(p_inside / (1.0 - p_inside))
    updated[outside] += np.log(p_outside / (1.0 - p_outside))
    return np.clip(updated, -clamp, clamp)


def should_discard_instance(belief: LabelBelief, min_confidence: float, min_observations: int,
                             observation_count: int) -> bool:
    """Instance-level counterpart of "remove content whose posterior belief is
    too small" (Sec. IV-B.4): once an instance has had enough opportunities
    to settle on a label, drop it if it never became confident, which
    suppresses one-off false-positive detections from polluting the map.
    """
    if observation_count < min_observations:
        return False
    _label, confidence = best_label(belief)
    return confidence < min_confidence
