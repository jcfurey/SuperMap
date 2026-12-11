"""Dense semantic scene visualization for recorded images.

Unlike the instance detector interface, this review adapter returns images, not
Detection2D objects. Semantic regions are not individual object identities.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


_PALETTE = np.array([
    (32, 32, 32),    # other / unshown
    (125, 105, 189),  # ground
    (59, 104, 31),   # vegetation
    (168, 171, 35),  # sky
    (94, 142, 190),  # buildings
], dtype=np.uint8)
_GROUPS = {
    1: {'road', 'sidewalk', 'earth', 'field', 'rock', 'sand', 'path', 'dirt track', 'floor', 'water'},
    2: {'tree', 'grass', 'plant', 'flower'},
    3: {'sky'},
    4: {'building', 'wall', 'skyscraper'},
}


@dataclass(frozen=True)
class SceneReview:
    """Two BGR visualization images at the original image resolution."""

    overlay: np.ndarray
    colors: np.ndarray


class YOLO26SemanticReview:
    """Render broad outdoor scene categories from a local semantic checkpoint."""

    def __init__(self, checkpoint: str | Path, device: str = 'cuda', alpha: float = 0.45):
        """Load an existing local checkpoint; never download weights implicitly."""
        path = Path(checkpoint).expanduser()
        if not path.is_file():
            raise ValueError('A local YOLO26 semantic checkpoint is required')
        if not 0.0 <= alpha <= 1.0:
            raise ValueError('alpha must be between zero and one')
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError('A semantic-capable Ultralytics installation is required') from exc
        self._model = YOLO(str(path))
        if getattr(self._model, 'task', None) != 'semantic':
            raise ValueError('Expected a dense semantic segmentation checkpoint')
        self._device = device
        self._alpha = float(alpha)
        vocab = self._model.names
        names = vocab.items() if isinstance(vocab, dict) else enumerate(vocab)
        self._groups = {
            int(index): group
            for index, name in names
            for group, labels in _GROUPS.items()
            if str(name).strip().lower() in labels
        }

    @classmethod
    def from_config(cls, config: str | Path, checkpoint: str | Path | None = None):
        """Load the independent offline-review configuration."""
        path = Path(config).expanduser()
        settings = yaml.safe_load(path.read_text())
        if not isinstance(settings, dict):
            raise ValueError('Expected a YAML mapping for the review configuration')
        model = checkpoint if checkpoint is not None else settings.get('checkpoint')
        if not model:
            raise ValueError('Specify a local semantic checkpoint')
        model = Path(model).expanduser()
        if checkpoint is None and not model.is_absolute():
            model = path.parent / model
        return cls(model, device=settings.get('device', 'cuda'), alpha=float(settings.get('alpha', 0.45)))

    def group_mask(self, bgr_image: np.ndarray) -> np.ndarray:
        """Infer compact scene-group IDs at the original calibrated resolution.

        Keep the same model logits and class mapping without materializing two
        full-size BGR diagnostic images when only labels are needed.
        """
        if bgr_image.dtype != np.uint8 or bgr_image.ndim != 3 or bgr_image.shape[2] != 3 or not bgr_image.size:
            raise ValueError('Expected a nonempty uint8 BGR image')
        results = self._model.predict(source=bgr_image, device=self._device, verbose=False, save=False)
        dense = getattr(results[0], 'semantic_mask', None) if results else None
        if dense is None:
            raise RuntimeError('The model returned no semantic mask')
        ids = dense.data
        if hasattr(ids, 'detach'):
            ids = ids.detach()
        if hasattr(ids, 'cpu'):
            ids = ids.cpu()
        if hasattr(ids, 'numpy'):
            ids = ids.numpy()
        ids = np.asarray(ids)
        if ids.ndim != 2 or not ids.size:
            raise RuntimeError('Expected a 2D dense semantic class image')
        if ids.dtype == np.uint8 and all(0 <= index < 256 for index in self._groups):
            lut = np.zeros(256, np.uint8)
            for index, group in self._groups.items():
                lut[index] = group
            groups = cv2.LUT(ids, lut)
        else:
            groups = np.zeros(ids.shape, np.uint8)
            for index, group in self._groups.items():
                groups[ids == index] = group
        h, w = bgr_image.shape[:2]
        if groups.shape != (h, w):
            groups = cv2.resize(groups, (w, h), interpolation=cv2.INTER_NEAREST)
        return groups

    def render(self, bgr_image: np.ndarray) -> SceneReview:
        """Render broad-scene overlay and colors for one previously recorded image."""
        groups = self.group_mask(bgr_image)
        colors = _PALETTE[groups]
        overlay = bgr_image.copy()
        blended = cv2.addWeighted(bgr_image, 1.0 - self._alpha, colors, self._alpha, 0)
        overlay[groups != 0] = blended[groups != 0]
        return SceneReview(overlay=overlay, colors=colors)
