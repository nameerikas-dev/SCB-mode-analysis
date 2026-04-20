#This file is for analyzing results
import math

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

try:
    from .preprocess import custom_image
except ImportError:
    from preprocess import custom_image

def _extract_pixel_values(image_or_array):
    """
    Return flattened pixel values without custom_image padding.
    """
    if isinstance(image_or_array, custom_image):
        values = np.asarray(image_or_array.array[:image_or_array.height * image_or_array.width])
    else:
        values = np.asarray(image_or_array)

    values = values.reshape(-1)

    if values.size == 0:
        raise ValueError("Image data is empty")
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError("Pixel values must be integers")

    return values.astype(np.int64, copy=False)

def _validate_uniform_test_values(values, value_count):
    if value_count <= 0:
        raise ValueError("value_count must be positive")
    if np.any(values < 0) or np.any(values >= value_count):
        raise ValueError(f"Pixel values must be between 0 and {value_count - 1}")

def chi_square_uniform_test(image_or_array, alpha=0.05, value_count=256):
    """
    Test whether pixel values match a discrete uniform distribution
    using the chi-square goodness-of-fit test.
    """
    values = _extract_pixel_values(image_or_array)
    _validate_uniform_test_values(values, value_count)

    observed_counts = np.bincount(values, minlength=value_count)[:value_count]
    expected_counts = np.full(value_count, values.size / value_count, dtype=np.float64)
    result = stats.chisquare(f_obs=observed_counts, f_exp=expected_counts)

    return {
        "test": "chi-square",
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "alpha": float(alpha),
        "reject_null": bool(result.pvalue < alpha),
        "is_uniform": bool(result.pvalue >= alpha),
        "observed_counts": observed_counts,
        "expected_counts": expected_counts,
    }

def kolmogorov_smirnov_uniform_test(image_or_array, alpha=0.05, value_count=256):
    """
    Test whether pixel values match a uniform distribution using the
    one-sample Kolmogorov-Smirnov test.

    Note: this compares discrete pixel values to a continuous uniform
    distribution, so it should be treated as an approximation.
    """
    values = _extract_pixel_values(image_or_array)
    _validate_uniform_test_values(values, value_count)

    scaled_values = (values + 0.5) / value_count
    uniform_cdf = stats.uniform(loc=0.0, scale=1.0).cdf
    result = stats.kstest(scaled_values, uniform_cdf)

    return {
        "test": "kolmogorov-smirnov",
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "alpha": float(alpha),
        "reject_null": bool(result.pvalue < alpha),
        "is_uniform": bool(result.pvalue >= alpha),
        "note": "KS test uses a continuous uniform reference and is approximate for discrete pixel values.",
    }

def show_images_in_subplots(images, titles=None, columns=3, figure_size=None):
    """
    Show multiple custom_image objects in a single figure using subplots.
    """
    if titles is not None and len(titles) != len(images):
        raise ValueError("titles should have the same length as images")

    rows = math.ceil(len(images) / columns)

    if figure_size is None:
        figure_size = (4 * columns, 4 * rows)

    fig, axes = plt.subplots(rows, columns, figsize=figure_size)
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for index, image in enumerate(images):
        axes[index].imshow(image.return_image_as_matrix(), cmap="gray", vmin=0, vmax=1)

        if titles is not None:
            axes[index].set_title(titles[index])
        else:
            axes[index].set_title(f"Image {index + 1}")

        axes[index].axis("off")

    for index in range(len(images), len(axes)):
        axes[index].axis("off")

    plt.tight_layout()
    plt.show()
