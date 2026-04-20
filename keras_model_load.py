"""
Load legacy Keras .h5 models on Keras 3 / TensorFlow 2.x.

Saved models may include config keys that Keras 3 no longer passes to layer constructors
(``renorm*`` on BatchNormalization, ``quantization_config`` on Dense/Conv, etc.).
We deserialize with thin subclasses that strip those keys in ``from_config``.
"""

from __future__ import annotations

from typing import Any

from pathlib import Path

from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    MaxPooling2D,
)
from tensorflow.keras.models import load_model as _keras_load_model


def _strip_legacy_layer_config(config: dict[str, Any]) -> dict[str, Any]:
    c = dict(config)
    c.pop("quantization_config", None)
    for key in ("renorm", "renorm_clipping", "renorm_momentum"):
        c.pop(key, None)
    return c


def _compat_layer(base: type):
    class Compat(base):  # type: ignore[misc,valid-type]
        @classmethod
        def from_config(cls, config):
            return super().from_config(_strip_legacy_layer_config(config))

    Compat.__name__ = base.__name__ + "Compat"
    Compat.__qualname__ = base.__name__ + "Compat"
    return Compat


_CUSTOM_OBJECTS: dict[str, type] = {
    "Conv2D": _compat_layer(Conv2D),
    "BatchNormalization": _compat_layer(BatchNormalization),
    "MaxPooling2D": _compat_layer(MaxPooling2D),
    "Flatten": _compat_layer(Flatten),
    "Dense": _compat_layer(Dense),
    "Dropout": _compat_layer(Dropout),
}


def load_mask_model(path: str | Path, **kwargs: Any):
    """
    Load ``mask_detector.h5`` with layer configs compatible with current Keras.

    Extra ``custom_objects`` are merged (override if you need custom layers).
    """
    co = {**_CUSTOM_OBJECTS, **kwargs.pop("custom_objects", {})}
    return _keras_load_model(str(path), custom_objects=co, **kwargs)
