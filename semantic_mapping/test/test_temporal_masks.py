import numpy as np

from semantic_mapping.temporal_masks import TemporalMaskConfig, TemporalMaskStabilizer
from semantic_mapping.types import Detection2D


def detection(label="car", score=.8, region=(20,20,55,60), shape=(96,128)):
    mask = np.zeros(shape,bool)
    x1,y1,x2,y2 = region
    mask[y1:y2,x1:x2] = True
    return Detection2D(np.array(region,float),label,score,mask)


def test_hysteresis_motion_hold_and_expiry():
    image = np.random.default_rng(4).integers(0,256,(96,128,3),dtype=np.uint8)
    tracker = TemporalMaskStabilizer(TemporalMaskConfig(flow_width=128,max_hold_s=.2))
    first = tracker.update(image,1.,[detection()])[0]
    weak = tracker.update(image,1.03,[detection(score=.17)])[0]
    assert weak.track_id == first.track_id and weak.observed
    held = tracker.update(image,1.06,[])[0]
    assert held.track_id == first.track_id and not held.observed
    assert held.temporal_age > 0 and held.mask.any()
    assert tracker.update(image,1.25,[]) == []
    # A weak candidate cannot start a new track.
    assert tracker.update(image,1.28,[detection(score=.17)]) == []


def test_scene_cut_and_clock_reset_remove_stale_masks():
    tracker = TemporalMaskStabilizer(TemporalMaskConfig(flow_width=128))
    dark = np.zeros((96,128,3),np.uint8)
    assert tracker.update(dark,1.,[detection()])
    assert tracker.update(np.full_like(dark,200),1.03,[]) == []
    assert tracker.update(dark,1.06,[detection()])
    assert tracker.update(dark,.5,[]) == []


def test_specific_object_wins_over_overlapping_scene_mask():
    image = np.zeros((96,128,3),np.uint8)
    tracker = TemporalMaskStabilizer()
    terrain = detection("terrain",.9,(0,0,128,96))
    car = detection("car",.5)
    output = tracker.update(image,1.,[terrain,car])
    labels = {d.label:d for d in output}
    assert labels["car"].mask.sum() == car.mask.sum()
    assert not (labels["terrain"].mask & labels["car"].mask).any()
    assert labels["terrain"].mask.sum()+labels["car"].mask.sum() == 96*128


def test_track_numbers_are_not_reused_after_capture_cut():
    tracker = TemporalMaskStabilizer()
    image = np.zeros((96,128,3),np.uint8)
    a = tracker.update(image,1.,[detection()])[0]
    b = tracker.update(image,3.,[detection()])[0]
    assert b.track_id > a.track_id
