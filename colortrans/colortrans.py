import argparse
import sys

import numpy as np
import os
from PIL import Image


METHODS = ('lhm', 'pccm', 'reinhard')

version_txt = os.path.join(os.path.dirname(__file__), 'version.txt')
with open(version_txt, 'r') as f:
    __version__ = f.read().strip()


def transfer_lhm(content, reference, single_precision=False):
    """Transfers colors from a reference image to a content image using the
    Linear Histogram Matching.

    content: NumPy array (HxWxC)
    reference: NumPy array (HxWxC)
    single_precision: boolean specifying whether to use 32-bit floats instead of 64-bit floats
      (defaults to False)
    """
    # Convert HxWxC image to a (H*W)xC matrix.
    shape = content.shape
    assert len(shape) == 3
    dtype = np.float32 if single_precision else np.float64
    content = content.reshape(-1, shape[-1]).astype(dtype)
    reference = reference.reshape(-1, shape[-1]).astype(dtype)

    def matrix_sqrt(X):
        eig_val, eig_vec = np.linalg.eig(X)
        return eig_vec.dot(np.diag(np.sqrt(eig_val))).dot(eig_vec.T)

    mu_content = np.mean(content, axis=0)
    mu_reference = np.mean(reference, axis=0)

    cov_content = np.cov(content, rowvar=False)
    cov_reference = np.cov(reference, rowvar=False)

    result = matrix_sqrt(cov_reference)
    result = result.dot(np.linalg.inv(matrix_sqrt(cov_content)))
    result = result.dot((content - mu_content).T).T
    result = result + mu_reference
    # Restore image dimensions.
    result = result.reshape(shape).clip(0, 255).round().astype(np.uint8)

    return result


def transfer_pccm(content, reference, single_precision=False):
    """Transfers colors from a reference image to a content image using
    Principal Component Color Matching.

    content: NumPy array (HxWxC)
    reference: NumPy array (HxWxC)
    single_precision: boolean specifying whether to use 32-bit floats instead of 64-bit floats
      (defaults to False)
    """
    # Convert HxWxC image to a (H*W)xC matrix.
    shape = content.shape
    assert len(shape) == 3
    dtype = np.float32 if single_precision else np.float64
    content = content.reshape(-1, shape[-1]).astype(dtype)
    reference = reference.reshape(-1, shape[-1]).astype(dtype)

    mu_content = np.mean(content, axis=0)
    mu_reference = np.mean(reference, axis=0)

    cov_content = np.cov(content, rowvar=False)
    cov_reference = np.cov(reference, rowvar=False)

    eigval_content, eigvec_content = np.linalg.eig(cov_content)
    eigval_reference, eigvec_reference = np.linalg.eig(cov_reference)

    scaling = np.diag(np.sqrt(eigval_reference / eigval_content))
    transform = eigvec_reference.dot(scaling).dot(eigvec_content.T)
    result = (content - mu_content).dot(transform.T) + mu_reference
    # Restore image dimensions.
    result = result.reshape(shape).clip(0, 255).round().astype(np.uint8)

    return result


def transfer_reinhard(content, reference, single_precision=False):
    """Transfers colors from a reference image to a content image using the
    technique from Reinhard et al.

    content: NumPy array (HxWxC)
    reference: NumPy array (HxWxC)
    single_precision: boolean specifying whether to use 32-bit floats instead of 64-bit floats
      (defaults to False)
    """
    # Convert HxWxC image to a (H*W)xC matrix.
    shape = content.shape
    assert len(shape) == 3
    dtype = np.float32 if single_precision else np.float64
    content = content.reshape(-1, shape[-1]).astype(dtype)
    reference = reference.reshape(-1, shape[-1]).astype(dtype)

    m1 = np.array([
        [0.3811, 0.1967, 0.0241],
        [0.5783, 0.7244, 0.1288],
        [0.0402, 0.0782, 0.8444],
    ])

    # Use the orthonormal l-alpha-beta basis, rather than rounded coefficients
    # whose nonzero row sums create spurious chroma variation in gray gradients.
    m2 = np.array([
        [1, 1, 1],
        [1, 1, -1],
        [1, -2, 0],
    ]) / np.sqrt([3, 6, 2])
    m3 = m2.T

    m4 = np.array([
        [4.4679, -1.2186, 0.0497],
        [-3.5873, 2.3809, -0.2439],
        [0.1193, -0.1624, 1.2045],
    ])

    # Avoid log of 0. Clipping is used instead of adding epsilon, to avoid
    # taking a log of a small number whose very low output distorts the results.
    # WARN: This differs from the Reinhard paper, where no adjustment is made.
    def to_lab(rgb):
        lms = rgb.dot(m1)
        lab = np.log10(np.maximum(1.0, lms)).dot(m2)
        # Preserve achromatic chroma through the original lightness floor.
        # All fully clipped LMS pixels have the same floor and therefore must
        # share one neutral chroma, including colored near-black pixels.
        low_gray = np.any(lms < 1.0, axis=1) & np.all(rgb == rgb[:, :1], axis=1)
        fully_clipped = np.all(lms <= 1.0, axis=1)
        neutral_chroma = np.log10(m1.sum(axis=0)).dot(m2[:, 1:])
        lab[low_gray | fully_clipped, 1:] = neutral_chroma
        return lab

    lab_content = to_lab(content)
    lab_reference = to_lab(reference)

    # Center on the first pixel before accumulating means and variances:
    # summing a large constant channel directly can create artificial variance.
    centered_content = lab_content - lab_content[0]
    centered_reference = lab_reference - lab_reference[0]
    mu_content = centered_content.mean(axis=0)
    mu_reference = centered_reference.mean(axis=0) + lab_reference[0]
    std_source = np.std(centered_content, axis=0)
    std_target = np.std(centered_reference, axis=0)

    result = centered_content - mu_content
    # Ignore variation at floating-point roundoff scale so nearly constant
    # channels do not amplify numerical noise into visible color differences.
    tolerance = 16 * np.finfo(lab_content.dtype).eps * np.maximum(
        1, np.max(np.abs(lab_content), axis=0))
    scale = np.divide(std_target, std_source, out=np.zeros_like(std_source),
                      where=std_source > tolerance)
    result *= scale
    result += mu_reference
    result = (10 ** result.dot(m3)).dot(m4)
    # Restore image dimensions.
    result = result.reshape(shape).clip(0, 255).round().astype(np.uint8)

    return result


# ************************************************************
# * Command Line Interface
# ************************************************************

def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog='colortrans',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Optional arguments
    parser.add_argument(
        '--method', default='lhm', choices=METHODS,
        help='Algorithm to use for color transfer.')
    parser.add_argument(
        '--single-precision', action='store_true', help='Use 32-bit floats instead of 64-bit floats.'
    )
    parser.add_argument(
        '--max-image-pixels', type=int, default=Image.MAX_IMAGE_PIXELS,
        help='Maximum number of pixels for Python Imaging Library (PIL.Image.MAX_IMAGE_PIXELS).'
             ' Set to -1 for no limit.'
    )

    # Required arguments
    parser.add_argument('content', help='Path to content image (qualitative appearance).')
    parser.add_argument('reference', help='Path to reference image (desired colors).')
    parser.add_argument('output', help='Path to output image.')

    args = parser.parse_args(argv[1:])

    return args


def _main(argv=sys.argv):
    args = parse_args(argv)
    Image.MAX_IMAGE_PIXELS = args.max_image_pixels if args.max_image_pixels > -1 else None
    content_img = Image.open(args.content).convert('RGB')
    # The slicing is to remove transparency channels if they exist.
    content = np.array(content_img)[:, :, :3]
    reference_img = Image.open(args.reference).convert('RGB')
    reference = np.array(reference_img)[:, :, :3]
    transfer = globals()[f'transfer_{args.method}']
    output = transfer(content, reference, single_precision=args.single_precision)
    Image.fromarray(output).save(args.output)


if __name__ == '__main__':
    sys.exit(_main(sys.argv))
