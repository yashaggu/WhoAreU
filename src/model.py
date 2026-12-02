"""Serializable forensic model: fusion weights, block sizes and thresholds."""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Union

from detectors import METHODS, DetectorConfig

IMAGE_SCORE_NAME = 'fraction_pixels_above_pixel_threshold'
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'casia_model.json')
JSON_INDENT = 2


@dataclass
class ForensicModel:
    """Learned configuration of the forensic pipeline.

    ``image_score`` for an image is the fraction of pixels whose fused map value
    is >= ``pixel_threshold``; the image is flagged FORGED when that score is
    >= ``image_threshold``.
    """

    weights: Dict[str, float]
    block_size: int
    noise_block_size: int
    pixel_threshold: float
    image_threshold: float
    image_score_name: str = IMAGE_SCORE_NAME
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = set(self.weights) - set(METHODS)
        if unknown:
            raise ValueError(f"Weights reference unknown methods: {sorted(unknown)}")
        if any(v < 0 for v in self.weights.values()):
            raise ValueError("Fusion weights must be non-negative")
        if self.block_size % 2 != 0:
            raise ValueError(f"block_size must be even, got {self.block_size}")
        for name, value in (('pixel_threshold', self.pixel_threshold),
                            ('image_threshold', self.image_threshold)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")

    def detector_config(self, base: DetectorConfig = DetectorConfig()) -> DetectorConfig:
        """Detector config with this model's block sizes applied."""
        return dataclasses.replace(base, block_size=self.block_size,
                                   noise_block_size=self.noise_block_size)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ForensicModel":
        return cls(**dict(data))

    def save(self, path: Union[str, os.PathLike] = DEFAULT_MODEL_PATH) -> str:
        """Write the model as JSON, creating parent directories. Returns the path."""
        path = os.fspath(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(self.to_dict(), fh, indent=JSON_INDENT, sort_keys=True)
            fh.write('\n')
        return path

    @classmethod
    def load(cls, path: Union[str, os.PathLike] = DEFAULT_MODEL_PATH) -> "ForensicModel":
        with open(os.fspath(path), 'r', encoding='utf-8') as fh:
            return cls.from_dict(json.load(fh))
