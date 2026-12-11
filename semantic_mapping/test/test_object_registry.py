"""Identity order, camera ownership and staged remapping."""
from types import SimpleNamespace

import numpy as np
import pytest

from semantic_mapping import native, object_registry as registry
from semantic_mapping.types import ObjectStatus
from test.helpers import make_object


@pytest.fixture(params=["reference", "native"])
def backend(request, monkeypatch):
    if request.param == "reference":
        monkeypatch.setattr(native, "registry_kernels", None)
    elif native.registry_kernels is None:
        pytest.skip("native instance registry unavailable")


def test_ordered_ownership_includes_aged_image_only_tracks(backend):
    objects = {i: make_object(i, "chair", [0., 0., 1., 1., 1., 2.]) for i in [8, 3, 5, 2, 1]}
    objects[3].status = ObjectStatus.DISAPPEARED
    objects[1].points_world = np.ones((2, 3))
    tracks = {(8, "left"): (objects[8].track, 2.), (5, "left"): (objects[5].track, 1.)}
    live, retired, local, foreign, localized, boxes = registry.camera_view(objects, tracks, "left", 5., True)
    assert [o.instance_id for o in live] == [8, 5, 2, 1]
    assert retired == {3}
    assert local[0] is tracks[(8, "left")] and local[1:] == [None, None, None]
    assert foreign.tolist() == [False, False, True, False]
    assert localized.tolist() == [False, False, False, True]
    np.testing.assert_array_equal(boxes, [o.bbox3d for o in live])
    objects[3].status = ObjectStatus.ACTIVE
    assert len(registry.camera_view(objects, tracks, "", 6., False)[0]) == 5


def test_remaps_run_in_event_order_and_reject_a_cycle_per_event(backend):
    assert registry.surviving_ids([9, 5, -1], {9: 6, 6: 5, 5: 5}) == [5, 5, -1]
    with pytest.raises(ValueError, match="cyclic"):
        registry.surviving_ids([1], {1: 2, 2: 1})
    obj = make_object(1, "chair", [0., 0., 1., 1., 1., 2.])
    first = (obj.track, 2.)
    second = (object(), 2.)
    previous = {(1, "front"): first, (2, "front"): second, (7, "left"): (object(), 3.)}
    hints = {("front", 11): (1, 2.), ("front", 13): (2, 1.), ("left", 11): (7, 3.)}
    tracks, sources = registry.reconcile_tracks(
        {1: obj}, previous, hints, {1: 2}, {2: 1}, [1], [SimpleNamespace(track_id=0)], "rear", 5.)
    assert list(tracks) == [(1, "front"), (1, "rear")]
    assert tracks[(1, "front")] is first
    assert tracks[(1, "rear")][0] is obj.track
    assert list(sources.items()) == [(("front", 11), (1, 2.)), (("rear", 0), (1, 5.))]
    assert len(previous) == len(hints) == 3


def test_native_registry_matches_both_reference_paths(monkeypatch):
    if native.registry_kernels is None:
        pytest.skip("native registry unavailable")
    rng = np.random.default_rng(240)
    objects = {i: make_object(i, "chair", np.zeros(6)) for i in range(1, 17)}
    objects[5].status = ObjectStatus.DISAPPEARED
    for iteration in range(100):
        merged = {19: 17, 17: 12, 18: 9} if iteration % 2 else {}
        reconciled = {12: 4} if iteration % 3 else {}
        previous = {(int(i), c): (object(), float(rng.integers(0, 6)))
                    for i in rng.permutation(20) for c in ("left", "right") if rng.random() < .65}
        hints = {(c, i): (i, entry[1]) for (i, c), entry in previous.items()}
        ids = rng.integers(-1, 17, size=6).tolist()
        detections = [SimpleNamespace(track_id=i if i % 2 else None) for i in ids]
        args = objects, previous, hints, merged, reconciled, ids, detections, "left", 5.
        tracks, sources = registry.reconcile_tracks(*args)
        with monkeypatch.context() as reference:
            reference.setattr(native, "registry_kernels", None)
            ref_tracks, ref_sources = registry.reconcile_tracks(*args)
        assert list(tracks) == list(ref_tracks)
        for key, (track, stamp) in tracks.items():
            assert ref_tracks[key][0] is track and ref_tracks[key][1] == stamp
        assert list(sources.items()) == list(ref_sources.items())
