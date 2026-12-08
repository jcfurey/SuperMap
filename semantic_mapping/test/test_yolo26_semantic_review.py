"""Tests for the semantic review contract, without model or GPU dependencies."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from semantic_mapping.detectors.yolo26_semantic_review import YOLO26SemanticReview


def _stub(monkeypatch, ids, task='semantic'):
    calls = {}

    def predict(**kwargs):
        calls.update(kwargs)
        return [SimpleNamespace(semantic_mask=SimpleNamespace(data=ids))]

    backend = SimpleNamespace(task=task, names={0: 'road', 1: 'tree', 2: 'sky', 3: 'building', 4: 'other'},
                              predict=predict)
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=lambda path: backend))
    return calls


def test_renders_original_resolution_and_does_not_change_input(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'model.pt'
    checkpoint.touch()
    calls = _stub(monkeypatch, np.array([[0, 1], [2, 4]], dtype=np.uint8))
    model = YOLO26SemanticReview(checkpoint, device='cpu', alpha=1.0)
    image = np.full((4, 6, 3), 123, dtype=np.uint8)
    result = model.render(image)
    assert result.overlay.shape == result.colors.shape == image.shape
    np.testing.assert_array_equal(result.colors[0, 0], [125, 105, 189])
    np.testing.assert_array_equal(result.colors[0, -1], [59, 104, 31])
    np.testing.assert_array_equal(result.colors[-1, 0], [168, 171, 35])
    np.testing.assert_array_equal(result.colors[-1, -1], [32, 32, 32])
    np.testing.assert_array_equal(result.overlay[-1, -1], [123, 123, 123])
    assert np.all(image == 123)
    assert calls['device'] == 'cpu' and calls['save'] is False


def test_requires_local_checkpoint_and_semantic_task(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'model.pt'
    with pytest.raises(ValueError, match='local'):
        YOLO26SemanticReview(checkpoint)
    checkpoint.touch()
    _stub(monkeypatch, np.zeros((1, 1), np.uint8), task='segment')
    with pytest.raises(ValueError, match='semantic'):
        YOLO26SemanticReview(checkpoint)


def test_independent_config(tmp_path, monkeypatch):
    (tmp_path / 'model.pt').touch()
    config = tmp_path / 'review.yaml'
    config.write_text('checkpoint: model.pt\ndevice: cpu\nalpha: 0.5\n')
    _stub(monkeypatch, np.zeros((2, 2), np.uint8))
    result = YOLO26SemanticReview.from_config(config).render(np.zeros((2, 2, 3), np.uint8))
    assert result.overlay.shape == (2, 2, 3)


def test_compact_group_mask_matches_full_render_and_unknown_classes(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'model.pt'
    checkpoint.touch()
    ids = np.array([[0, 1, 255], [2, 3, 4]], dtype=np.uint8)
    _stub(monkeypatch, ids)
    model = YOLO26SemanticReview(checkpoint, device='cpu')
    image = np.zeros((4, 6, 3), np.uint8)
    groups = model.group_mask(image)
    expected = np.repeat(np.repeat(np.array([[1, 2, 0], [3, 4, 0]], np.uint8), 2, 0), 2, 1)
    np.testing.assert_array_equal(groups, expected)
    assert groups.dtype == np.uint8
    np.testing.assert_array_equal(model.render(image).colors[0, -1], [32, 32, 32])
