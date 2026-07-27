# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from __future__ import annotations

from typing import Any

from .onnx_model import (
    ATTRIBUTE_NAMES,
    INPUT_SIZE,
    FaceAttributeResult,
    FaceAttribute,
    crop_face,
    resize_pad,
    to_blob,
)

__all__ = [
    'ATTRIBUTE_NAMES',
    'INPUT_SIZE',
    'FaceAttribNet',
    'FaceAttribute',
    'FaceAttributeResult',
    'crop_face',
    'get_model',
    'resize_pad',
    'to_blob',
]

# The ONNX path above is intentionally torch-free. Only the reference PyTorch
# implementation and the exporter need torch, so it stays an optional import.
try:
    from .model import FaceAttribNet, get_model

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

    def _requires_torch(name: str) -> Any:
        raise ImportError(f"'{name}' requires PyTorch. Install with: pip install torch")

    class FaceAttribNet:  # type: ignore[no-redef]
        """Stub for FaceAttribNet when PyTorch is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _requires_torch('FaceAttribNet')

    def get_model(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        """Stub for get_model when PyTorch is not installed."""
        return _requires_torch('get_model')
