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
        eig_val, eig_vec = np.linalg.eigh(X)
        # Floating-point imprecision can make zero eigenvalues slightly negative.
        eig_val = np.maximum(0, eig_val)
        return eig_vec.dot(np.diag(np.sqrt(eig_val))).dot(eig_vec.T)

    mu_content = np.mean(content, axis=0)
    mu_reference = np.mean(reference, axis=0)

    cov_content = np.cov(content, rowvar=False)
    cov_reference = np.cov(reference, rowvar=False)

    result = matrix_sqrt(cov_reference)
    # Use the pseudo-inverse to skip scaling for directions with little or no variation (e.g., as
    # with grayscale images), to avoid dividing by zero or amplifying tiny differences.
    # WARN: This differs from the LHM formula, which uses the inverse.
    result = result.dot(np.linalg.pinv(matrix_sqrt(cov_content), rcond=1e-3))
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

    # The eigenvalues from eigh are sorted, so components are matched by their amount of variation.
    eigval_content, eigvec_content = np.linalg.eigh(cov_content)
    eigval_reference, eigvec_reference = np.linalg.eigh(cov_reference)
    # Floating-point imprecision can make zero eigenvalues slightly negative.
    eigval_reference = np.maximum(0, eigval_reference)

    # The sign of an eigenvector is arbitrary. Flip the reference eigenvectors that point away
    # from their content counterparts, which could otherwise swap light and dark.
    flip = np.sum(eigvec_content * eigvec_reference, axis=0) < 0
    eigvec_reference[:, flip] *= -1

    # Skip scaling for components with little or no variation (e.g., as with grayscale images),
    # to avoid dividing by zero or amplifying tiny differences.
    # WARN: This differs from the PCCM formula, where no adjustment is made.
    varies = eigval_content > 1e-6 * eigval_content.max()
    scaling = np.zeros_like(eigval_content)
    scaling[varies] = np.sqrt(eigval_reference[varies] / eigval_content[varies])
    scaling = np.diag(scaling)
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

    m2 = np.array([
        [0.5774, 0.4082, 0.7071],
        [0.5774, 0.4082, -0.7071],
        [0.5774, -0.8165, 0.0000],
    ])

    m3 = np.array([
        [0.5774, 0.5774, 0.5774],
        [0.4082, 0.4082, -0.8165],
        [0.7071, -0.7071, 0.0000],
    ])

    m4 = np.array([
        [4.4679, -1.2186, 0.0497],
        [-3.5873, 2.3809, -0.2439],
        [0.1193, -0.1624, 1.2045],
    ])

    # Avoid log of 0. Clipping is used instead of adding epsilon, to avoid
    # taking a log of a small number whose very low output distorts the results.
    # WARN: This differs from the Reinhard paper, where no adjustment is made.
    lab_content = np.log10(np.maximum(1.0, content.dot(m1))).dot(m2)
    lab_reference = np.log10(np.maximum(1.0, reference.dot(m1))).dot(m2)

    mu_content = lab_content.mean(axis=0)
    mu_reference = lab_reference.mean(axis=0)

    std_source = np.std(lab_content, axis=0)
    std_target = np.std(lab_reference, axis=0)

    result = lab_content - mu_content
    # Skip scaling for channels with little or no variation (e.g., alpha and beta for grayscale
    # images), to avoid dividing by zero or amplifying tiny differences.
    # WARN: This differs from the Reinhard paper, where no adjustment is made.
    varies = std_source > 1e-3
    result[:, varies] *= std_target[varies]
    result[:, varies] /= std_source[varies]
    result[:, ~varies] = 0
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
