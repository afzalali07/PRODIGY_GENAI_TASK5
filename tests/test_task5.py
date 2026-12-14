"""Unit tests for Task 5 Neural Style Transfer (Gram matrices, TV loss, VGG19 extractor)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

TASK_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = TASK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from style_transfer import (  # noqa: E402
    DEFAULT_CONTENT_LAYERS,
    DEFAULT_STYLE_LAYERS,
    VGG19FeatureExtractor,
    gram_matrix,
    tensor_to_pil,
    total_variation_loss,
)


class TestNeuralStyleTransfer(unittest.TestCase):
    """Verify Gram matrix math, TV regularization, and VGG19 feature extraction."""

    def test_gram_matrix_is_symmetric_and_scaled(self) -> None:
        feat = torch.randn(1, 8, 16, 16)
        gram = gram_matrix(feat)
        self.assertEqual(tuple(gram.shape), (8, 8))
        self.assertTrue(torch.allclose(gram, gram.t(), atol=1e-6))

    def test_total_variation_loss_zero_on_constant_image(self) -> None:
        const_img = torch.full((1, 3, 32, 32), 0.5)
        self.assertAlmostEqual(float(total_variation_loss(const_img)), 0.0, places=6)

        noisy_img = torch.rand(1, 3, 32, 32)
        self.assertGreater(float(total_variation_loss(noisy_img)), 0.0)

    def test_vgg19_extractor_outputs_expected_layers(self) -> None:
        extractor = VGG19FeatureExtractor(pretrained=False)
        x = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            feats = extractor(x)
        expected = set(DEFAULT_CONTENT_LAYERS) | set(DEFAULT_STYLE_LAYERS)
        self.assertEqual(set(feats.keys()), expected)

    def test_tensor_to_pil_roundtrip_shape(self) -> None:
        t = torch.rand(1, 3, 48, 64)
        pil_img = tensor_to_pil(t)
        self.assertEqual(pil_img.size, (64, 48))


if __name__ == "__main__":
    unittest.main()
