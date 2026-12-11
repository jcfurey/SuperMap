import numpy as np
import pytest

from semantic_mapping import native, tracking


def test_bbox_measurement_round_trip():
    bbox = np.array([10.0, 20.0, 30.0, 60.0])
    measurement = tracking.bbox_to_measurement(bbox)
    assert np.allclose(measurement, [20.0, 40.0, 20.0, 40.0])
    assert np.allclose(tracking.measurement_to_bbox(measurement), bbox)


def test_init_track_matches_first_detection():
    bbox = np.array([0.0, 0.0, 10.0, 20.0])
    track = tracking.init_track(bbox)
    assert np.allclose(tracking.current_bbox(track), bbox, atol=1e-6)
    assert np.allclose(tracking.current_velocity(track), [0.0, 0.0])


def test_update_moves_state_toward_measurement():
    track = tracking.init_track(np.array([0.0, 0.0, 10.0, 10.0]))
    measurement_bbox = np.array([20.0, 20.0, 30.0, 30.0])
    updated = tracking.update(track, measurement_bbox)
    # Should move substantially toward the new measurement, not stay put.
    assert updated.state[0] > track.state[0]
    assert updated.state[1] > track.state[1]


def test_predict_uses_projection_prior_over_linear_motion():
    track = tracking.init_track(np.array([0.0, 0.0, 10.0, 10.0]))
    # Give the track some velocity so a pure linear-motion prediction would
    # move it away from the projected pixel.
    track.state[4] = 100.0
    track.state[5] = 100.0

    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    T_world_from_cam = np.eye(4)
    object_centroid_world = np.array([0.0, 0.0, 2.0])  # projects to (50, 40)

    predicted = tracking.predict(
        track, dt=0.1, K=K, T_world_from_cam=T_world_from_cam,
        object_centroid_world=object_centroid_world, projection_prior_weight=1.0,
    )
    assert np.allclose(predicted.state[:2], [50.0, 40.0], atol=1e-6)


def test_predict_without_pose_falls_back_to_linear_motion():
    track = tracking.init_track(np.array([0.0, 0.0, 10.0, 10.0]))
    track.state[4] = 10.0  # vx
    track.state[5] = 0.0
    predicted = tracking.predict(track, dt=1.0)
    assert np.isclose(predicted.state[0], track.state[0] + 10.0)


def test_mahalanobis_gate_accepts_close_and_rejects_far():
    track = tracking.init_track(np.array([0.0, 0.0, 10.0, 10.0]))
    close_measurement = np.array([1.0, 1.0, 11.0, 11.0])
    far_measurement = np.array([500.0, 500.0, 510.0, 510.0])
    assert tracking.mahalanobis_gate(track, close_measurement) is True
    assert tracking.mahalanobis_gate(track, far_measurement) is False


def test_batched_mahalanobis_gates_match_the_quadratic_form_for_correlated_uncertainty():
    rng = np.random.default_rng(43)
    track = tracking.init_track(np.array([0., 0., 100., 100.]))
    factor = rng.normal(size=(6, 6)) * 4
    track.covariance = factor @ factor.T
    boxes = np.tile([0., 0., 100., 100.], (100, 1)) + rng.normal(size=(100, 4)) * 20
    covariance = tracking.H @ track.covariance @ tracking.H.T + tracking.measurement_noise()
    expected = []
    for box in boxes:
        innovation = tracking.bbox_to_measurement(box) - tracking.H @ track.state
        expected.append(innovation @ np.linalg.inv(covariance) @ innovation <= 9.4877)
    np.testing.assert_array_equal(tracking.mahalanobis_gates(track, boxes), expected)
    assert tracking.mahalanobis_gates(track, []).shape == (0,)


@pytest.mark.parametrize("use_native", (False, True))
def test_filter_conditions_high_variance_and_rank_one_priors(monkeypatch, use_native):
    if not use_native:
        monkeypatch.setattr(native, "tracking_kernels", None)
    elif native.tracking_kernels is None:
        pytest.skip("native tracking unavailable")
    box = np.array([0., 0., 2., 2.])
    other = box + [25, 0, 25, 0]
    prior = tracking.init_track(box)
    prior.covariance = np.eye(6) * 1.e18
    result = tracking.update(prior, box)
    np.testing.assert_array_equal(result.covariance, np.diag([25.]*4 + [1.e18]*2))
    prior.state[0] = 1.e18
    assert tracking.update(prior, box).state[0] == pytest.approx(26.)
    prior.state[0] = 1.
    # All state components share one uncertain offset. The variance after
    # four independent observations is 1/(1/1e18 + 4/25).
    prior.covariance.fill(1.e18)
    result = tracking.update(prior, other)
    np.testing.assert_allclose(result.covariance, 6.25, rtol=1.e-15)
    np.testing.assert_allclose(result.state, prior.state + 6.25, rtol=1.e-15)
    np.testing.assert_array_equal(tracking.mahalanobis_gates(prior, [box, other]), [True, False])
    np.testing.assert_array_equal(prior.covariance, 1.e18)
    # Unequal multiples of the same latent variable. Rounding the two
    # nearly equal products independently can make velocity variance negative.
    vector = np.array([6., 4., 4., 14., 5., 13.])
    prior.covariance = np.outer(vector * 1.e9, vector * 1.e9)
    result = tracking.update(prior, box)
    expected = np.outer(vector, vector) * 25. / (vector[:4] @ vector[:4])
    np.testing.assert_allclose(result.covariance, expected, rtol=5.e-14)


def test_native_tracking_matches_joint_linear_solve_and_reference(monkeypatch):
    kernels = native.tracking_kernels
    if kernels is None:
        pytest.skip("native tracking unavailable")
    rng = np.random.default_rng(263)
    for dt in [0., 0.1, 1., 14.]:
        for _ in range(30):
            prior = tracking.init_track(np.array([0., 0., 2., 2.]))
            prior.state = rng.normal(size=6)
            factor = rng.normal(size=(6, 6)) * 5.
            prior.covariance = factor @ factor.T
            boxes = rng.normal(size=(30, 4)) * 23
            predicted = tracking.predict(prior, dt)
            f = tracking.transition_matrix(dt)
            expected = f @ prior.covariance @ f.T + tracking.process_noise(max(dt, .001))
            np.testing.assert_allclose(predicted.state, f @ prior.state, atol=1.e-13)
            np.testing.assert_allclose(predicted.covariance, expected, rtol=2.e-14, atol=1.e-12)
            result = tracking.update(prior, boxes[0])
            p = prior.covariance
            r = tracking.measurement_noise()
            gain = np.linalg.solve(p[:4, :4] + r, p[:4, :]).T
            residual = tracking.bbox_to_measurement(boxes[0]) - prior.state[:4]
            np.testing.assert_allclose(result.state, prior.state + gain @ residual, atol=2.e-13)
            np.testing.assert_allclose(result.covariance, p - gain @ p[:4], atol=2.e-13)
            np.testing.assert_array_equal(result.covariance, result.covariance.T)
            assert np.linalg.eigvalsh(result.covariance).min() >= -1.e-12
            gates = tracking.mahalanobis_gates(prior, boxes)
            with monkeypatch.context() as reference:
                reference.setattr(native, "tracking_kernels", None)
                ref_prediction = tracking.predict(prior, dt)
                np.testing.assert_array_equal(predicted.state, ref_prediction.state)
                np.testing.assert_array_equal(predicted.covariance, ref_prediction.covariance)
                ref = tracking.update(prior, boxes[0])
                np.testing.assert_array_equal(result.state, ref.state)
                np.testing.assert_array_equal(result.covariance, ref.covariance)
                np.testing.assert_array_equal(gates, tracking.mahalanobis_gates(prior, boxes))
    with pytest.raises(ValueError):
        kernels.predict_track(np.zeros(5), np.eye(6), 0.1, 640, 250, 200)
    with pytest.raises(ValueError):
        kernels.track_gates(np.zeros(6), np.eye(6), np.zeros(5), 25., 9.4877)


def test_predict_centers_on_visible_part_of_object_cut_by_image_border():
    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    # A 1 m wide box centred 0.6 m left of the optical axis at 2 m depth: its
    # centroid projects to u = 20 but its left half is outside the 100 px image.
    bbox3d = np.array([-1.6, -0.2, 1.5, -0.4, 0.2, 2.5])
    track = tracking.init_track(np.array([0.0, 0.0, 10.0, 10.0]))

    centroid_only = tracking.predict(track, 0.1, K=K, T_world_from_cam=np.eye(4),
                                     object_centroid_world=np.array([-1.0, 0.0, 2.0]))
    with_box = tracking.predict(track, 0.1, K=K, T_world_from_cam=np.eye(4),
                                object_bbox3d_world=bbox3d, image_size=(100, 80))
    assert centroid_only.state[0] < 25.0
    right_edge = 100.0 * (-0.4 / 2.5) + 50.0  # the box's right face, seen at its far end, is its rightmost pixel
    assert np.isclose(with_box.state[0], 0.5 * (0.0 + right_edge), atol=1e-6)  # midpoint of the visible part
    assert np.allclose(with_box.state[2:4], track.state[2:4])  # size untouched by default

    sized = tracking.predict(track, 0.1, K=K, T_world_from_cam=np.eye(4),
                             object_bbox3d_world=bbox3d, image_size=(100, 80), size_prior_weight=1.0)
    assert np.isclose(sized.state[2], right_edge, atol=1e-6)  # visible width


def test_predict_falls_back_to_centroid_when_box_is_behind_camera_or_out_of_view():
    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    track = tracking.init_track(np.array([0.0, 0.0, 10.0, 10.0]))
    straddling = np.array([-0.5, -0.5, -1.0, 0.5, 0.5, 3.0])  # corners on both sides of the camera
    predicted = tracking.predict(track, 0.1, K=K, T_world_from_cam=np.eye(4),
                                 object_bbox3d_world=straddling, image_size=(100, 80))
    assert np.allclose(predicted.state[:2], [50.0, 40.0])  # centroid (0, 0, 1) projects to the principal point

    outside = np.array([5.0, -0.5, 1.0, 6.0, 0.5, 2.0])  # entirely right of the image
    predicted = tracking.predict(track, 0.1, K=K, T_world_from_cam=np.eye(4),
                                 object_bbox3d_world=outside, image_size=(100, 80))
    assert predicted.state[0] > 100.0  # off-screen prior, so nothing in-frame can associate
