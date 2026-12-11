import numpy as np
import pytest

from semantic_mapping import native, semantic_fusion as sf


def test_impossible_observation_does_not_inject_probability_mass(monkeypatch):
    for backend in (native.object_record_kernels, None):
        monkeypatch.setattr(native, "object_record_kernels", backend)
        prior = {"chair": .6, "stool": .4}
        assert sf.bayesian_label_update(prior, "lamp", 0., p_other=0.) == prior
        with pytest.raises(ValueError):
            sf.bayesian_label_update(prior, "chair", float("nan"))
        with pytest.raises(ValueError):
            sf.prune_low_confidence_labels({"chair": 0.}, min_prob=0.)


def test_native_beliefs_preserve_label_order_and_probability(monkeypatch):
    if not hasattr(native.object_record_kernels, "observe_label"):
        pytest.skip("native label fusion unavailable")
    rng = np.random.default_rng(329)
    labels = ["pear", "tree", "bush", "árbol", "Oak", "pole"]
    for _ in range(200):
        rng.shuffle(labels)
        n = int(rng.integers(1, len(labels)+1))
        belief = dict(zip(labels[:n], rng.dirichlet(np.full(n, .2)).tolist()))
        args = (belief, labels[-1], rng.random(), sf.P_SELF_CORROBORATED)
        result = sf.fuse_label(*args)
        with monkeypatch.context() as reference:
            reference.setattr(native, "object_record_kernels", None)
            expected = sf.fuse_label(*args)
        assert list(result) == list(expected)
        np.testing.assert_allclose(list(result.values()), list(expected.values()), rtol=5.e-16)
        assert sum(result.values()) == pytest.approx(1.)


def test_new_belief_is_single_label():
    belief = sf.new_belief("chair", 0.9)
    assert belief == {"chair": 1.0}


def test_repeated_corroborating_detections_increase_confidence():
    belief = sf.new_belief("chair", 0.6)
    for _ in range(5):
        belief = sf.bayesian_label_update(belief, "chair", 0.9)
    label, confidence = sf.best_label(belief)
    assert label == "chair"
    assert confidence > 0.95


def test_conflicting_detection_reduces_but_does_not_immediately_flip_label():
    belief = sf.new_belief("chair", 0.9)
    for _ in range(3):
        belief = sf.bayesian_label_update(belief, "chair", 0.9)
    before_label, before_confidence = sf.best_label(belief)

    updated = sf.bayesian_label_update(belief, "stool", 0.5)
    after_label, after_confidence = sf.best_label(updated)

    assert before_label == "chair"
    assert after_label == "chair"  # one weak conflicting observation shouldn't flip a confident belief
    assert after_confidence < before_confidence


def test_repeated_conflicting_detections_can_flip_the_label():
    belief = sf.new_belief("chair", 0.5)
    for _ in range(8):
        belief = sf.bayesian_label_update(belief, "stool", 0.95)
    label, _confidence = sf.best_label(belief)
    assert label == "stool"


def test_an_unseen_label_takes_four_consistent_detections_to_overturn_an_established_one():
    # Three flips in a row are common under a flickering detector; they must
    # dent the belief, not relabel the object (NEW_LABEL_PRIOR).
    belief = sf.new_belief("bucket", 0.9)
    for _ in range(20):
        belief = sf.bayesian_label_update(belief, "bucket", 0.9)
    for flips in range(1, 5):
        belief = sf.prune_low_confidence_labels(sf.bayesian_label_update(belief, "trash can", 0.9))
        assert sf.best_label(belief)[0] == ("trash can" if flips == 4 else "bucket"), flips


def test_prune_low_confidence_labels_renormalizes():
    belief = {"chair": 0.98, "stool": 0.019, "table": 0.001}
    pruned = sf.prune_low_confidence_labels(belief, min_prob=0.01)
    assert set(pruned) == {"chair", "stool"}
    assert abs(sum(pruned.values()) - 1.0) < 1e-9


def test_should_discard_instance_requires_enough_observations_first():
    belief = {"chair": 0.4, "stool": 0.35, "bench": 0.25}
    assert sf.should_discard_instance(belief, min_confidence=0.5, min_observations=5, observation_count=2) is False
    assert sf.should_discard_instance(belief, min_confidence=0.5, min_observations=5, observation_count=5) is True


def test_should_discard_instance_keeps_confident_instance():
    belief = sf.new_belief("chair", 0.95)
    assert sf.should_discard_instance(belief, min_confidence=0.5, min_observations=1, observation_count=10) is False
