import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

import colortrans


np.random.seed(0)


class TestColorTrans(unittest.TestCase):
    """colortrans tests"""
    def test_reinhard_scaled_reference(self):
        content = np.array([[[20, 30, 40], [35, 50, 65]],
                            [[50, 25, 80], [90, 105, 70]]], dtype=np.uint8)
        reference = content * 2
        self._check_reinhard_cli(content, reference, reference)

    def test_reinhard_constant_content(self):
        content = np.full((3, 3, 3), 50, dtype=np.uint8)
        reference = np.full((2, 2, 3), (80, 120, 160), dtype=np.uint8)
        expected = np.full_like(content, (80, 120, 160))
        self._check_reinhard_cli(content, reference, expected)

    def test_reinhard_grayscale_has_consistent_chromaticity(self):
        content = np.array([[[32, 32, 32], [64, 64, 64],
                             [128, 128, 128], [192, 192, 192]]], dtype=np.uint8)
        reference = np.array([[[180, 80, 90], [60, 140, 110]]], dtype=np.uint8)
        self._check_grayscale_cli(content, reference)

    def test_reinhard_black_and_dark_grayscale(self):
        reference = np.array([[[128, 100, 80], [90, 110, 120]]], dtype=np.uint8)
        for levels in ([0, 85, 170, 255], [0, 1, 2, 85, 170, 255]):
            with self.subTest(levels=levels):
                content = np.repeat(np.array(levels, dtype=np.uint8)[None, :, None],
                                    3, axis=2)
                self._check_grayscale_cli(content, reference)

    def test_reinhard_dark_grayscale_reference(self):
        content = np.array([[[10, 20, 30], [35, 50, 65], [80, 70, 100],
                             [180, 160, 200]]], dtype=np.uint8)
        reference = np.repeat(np.array([0, 1, 2, 85, 170, 255],
                                       dtype=np.uint8)[None, :, None], 3, axis=2)
        self._check_grayscale_cli(content, reference)

    def test_reinhard_tiling_does_not_change_colors(self):
        content = np.array([[[80, 40, 20], [160, 80, 40]]], dtype=np.uint8)
        reference = np.array([[[100, 120, 180], [140, 120, 60]]], dtype=np.uint8)
        for precision in (False, True):
            expected = colortrans.transfer_reinhard(content, reference, precision)
            for size in (128, 512, 1024):
                with self.subTest(precision=precision, size=size):
                    tiled_content = np.tile(content, (size, size // 2, 1))
                    tiled_reference = np.tile(reference, (size, size // 2, 1))
                    np.testing.assert_array_equal(
                        colortrans.transfer_reinhard(tiled_content, reference, precision),
                        np.tile(expected, (size, size // 2, 1)))
                    np.testing.assert_array_equal(
                        colortrans.transfer_reinhard(content, tiled_reference, precision),
                        expected)
                    np.testing.assert_array_equal(
                        colortrans.transfer_reinhard(tiled_content, tiled_reference, precision),
                        np.tile(expected, (size, size // 2, 1)))

    def test_reinhard_large_constant_images(self):
        content = np.full((512, 512, 3), (64, 32, 16), dtype=np.uint8)
        reference = np.array([[[128, 100, 80], [90, 110, 120]]], dtype=np.uint8)
        constant_reference = np.full((512, 512, 3), (80, 120, 160), dtype=np.uint8)
        for precision in (False, True):
            with self.subTest(precision=precision):
                result = colortrans.transfer_reinhard(content, reference, precision)
                np.testing.assert_array_equal(
                    result, np.broadcast_to(result[0, 0], result.shape))
                expected = np.full(reference.shape, (80, 120, 160), dtype=np.uint8)
                np.testing.assert_allclose(
                    colortrans.transfer_reinhard(reference, constant_reference, precision),
                    expected, atol=2, rtol=0)
                np.testing.assert_allclose(
                    colortrans.transfer_reinhard(content, constant_reference, precision),
                    constant_reference, atol=2, rtol=0)

    def test_reinhard_dark_color_self_reference(self):
        content = np.array([[[1, 0, 0], [40, 50, 60], [90, 80, 75],
                             [160, 180, 200]]], dtype=np.uint8)
        self._check_reinhard_cli(content, content, content)

    def test_reinhard_fully_clipped_pixels_share_chroma(self):
        content = np.array([[[0, 0, 0], [1, 0, 0], [80, 80, 80],
                             [160, 160, 160]]], dtype=np.uint8)
        reference = np.array([[[160, 100, 80], [80, 140, 160]]], dtype=np.uint8)
        for precision in (False, True):
            with self.subTest(precision=precision):
                result = colortrans.transfer_reinhard(content, reference, precision)
                np.testing.assert_array_equal(result[0, 0], result[0, 1])
                # Channels that are all below the LMS floor also contribute
                # identically to reference statistics.
                clipped_ref = content.copy()
                clipped_ref[0, 1] = (0, 0, 0)
                np.testing.assert_array_equal(
                    colortrans.transfer_reinhard(reference, content, precision),
                    colortrans.transfer_reinhard(reference, clipped_ref, precision))

    def test_reinhard_constant_reference(self):
        content = np.array([[[0, 0, 0], [1, 2, 3], [20, 100, 150],
                             [250, 200, 150]]], dtype=np.uint8)
        reference = np.full((2, 2, 3), (80, 120, 160), dtype=np.uint8)
        expected = np.full_like(content, (80, 120, 160))
        self._check_reinhard_cli(content, reference, expected)

    def _check_grayscale_cli(self, content, reference):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [os.path.join(tmp, name) for name in
                     ('content.png', 'reference.png', 'output.png')]
            Image.fromarray(content).save(paths[0])
            Image.fromarray(reference).save(paths[1])
            for flags in ([], ['--single-precision']):
                with self.subTest(flags=flags):
                    subprocess.run(
                        [sys.executable, '-m', 'colortrans', *paths,
                         '--method', 'reinhard', *flags], check=True)
                    with Image.open(paths[2]) as img:
                        pixels = np.array(img, dtype=float).reshape(-1, 3)
                    # A grayscale gradient has constant chromaticity. Transferring
                    # color statistics should not introduce different hues at
                    # different brightness levels.
                    self.assertTrue(np.all(np.diff(pixels, axis=0) >= 0), pixels)
                    visible = pixels[pixels.sum(axis=1) > 0]
                    self.assertGreaterEqual(len(visible), 2)
                    chromaticities = visible / visible.sum(axis=1, keepdims=True)
                    np.testing.assert_allclose(
                        chromaticities, np.broadcast_to(chromaticities[0], chromaticities.shape),
                        atol=0.01, rtol=0)

    def _check_reinhard_cli(self, content, reference, expected):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [os.path.join(tmp, name) for name in
                     ('content.png', 'reference.png', 'output.png')]
            Image.fromarray(content).save(paths[0])
            Image.fromarray(reference).save(paths[1])
            for flags in ([], ['--single-precision']):
                with self.subTest(flags=flags):
                    subprocess.run(
                        [sys.executable, '-m', 'colortrans', *paths,
                         '--method', 'reinhard', *flags], check=True)
                    with Image.open(paths[2]) as img:
                        np.testing.assert_allclose(
                            np.array(img).astype(float), expected, atol=2, rtol=0)

    def test_colortrans(self):
        content = np.random.randint(256, size=(20, 30, 3), dtype=np.uint8)
        reference = np.random.randint(256, size=(40, 50, 3), dtype=np.uint8)

        for method in colortrans.METHODS:
            func = getattr(colortrans, f'transfer_{method}')
            output = func(content, reference)
            self.assertEqual(output.shape, content.shape)
            self.assertEqual(output.dtype, np.uint8)

            with tempfile.TemporaryDirectory() as tmp:
                content_path = os.path.join(tmp, 'content.png')
                reference_path = os.path.join(tmp, 'reference.png')
                output_path = os.path.join(tmp, 'output.png')
                Image.fromarray(content).save(content_path)
                Image.fromarray(reference).save(reference_path)
                argv = ['colortrans', content_path, reference_path, output_path, '--method', method]
                colortrans.colortrans._main(argv)
                with Image.open(output_path) as img:
                    self.assertTrue(np.array_equal(np.array(img), output))
                argv = ['colortrans', content_path, reference_path, output_path]
                colortrans.colortrans._main(argv)
                assert_func = self.assertTrue if method == 'lhm' else self.assertFalse
                with Image.open(output_path) as img:
                    assert_func(np.array_equal(np.array(img), output))


if __name__ == '__main__':
    unittest.main()
