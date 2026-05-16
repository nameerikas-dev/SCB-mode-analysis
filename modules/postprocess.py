#This file is for analyzing results
import copy
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

try:
    from .preprocess import custom_image
except ImportError:
    from preprocess import custom_image

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "Output"

def _extract_pixel_values(image_or_array):
    """
    Return flattened pixel values without custom_image padding.
    """
    if isinstance(image_or_array, custom_image):
        values = np.asarray(image_or_array.array[:image_or_array.height * image_or_array.width])
    else:
        values = np.asarray(image_or_array)

    values = values.reshape(-1)

    return values.astype(np.int64, copy=False)

def _extract_image_matrix_uint8(image_object):
    if not isinstance(image_object, custom_image):
        raise TypeError("image_object should be a custom_image instance")

    pixel_count = image_object.height * image_object.width
    values = np.asarray(image_object.array[:pixel_count], dtype=np.uint8)
    return values.reshape(image_object.height, image_object.width)

def _material_to_hex(value):
    if value is None:
        return None

    if isinstance(value, np.ndarray):
        value = np.asarray(value, dtype=np.uint8).reshape(-1).tobytes()
    elif isinstance(value, bytearray):
        value = bytes(value)
    elif isinstance(value, (list, tuple)):
        value = bytes(value)

    if not isinstance(value, bytes):
        raise TypeError("Key material should be bytes-like")

    return value.hex()

def _get_input_name(image_object):
    input_name = getattr(image_object, "input_name", None)
    if input_name:
        return str(input_name)

    image_path = getattr(image_object, "path", None)
    if image_path:
        return Path(image_path).stem

    width = getattr(image_object, "width", None)
    height = getattr(image_object, "height", None)
    if width is not None and height is not None:
        return f"generated_{width}x{height}"

    return "image"

def _build_metadata(image_object, image_file_name):
    metadata = {
        "encryption_mode": str(getattr(image_object, "encryption_mode", "image")),
        "input_name": _get_input_name(image_object),
        "saved_image": image_file_name,
    }

    image_path = getattr(image_object, "path", None)
    if image_path is not None:
        metadata["input_path"] = str(image_path)

    key_length = getattr(image_object, "key_length", None)
    if key_length is not None:
        metadata["key_length"] = int(key_length)

    key1 = getattr(image_object, "key1", None)
    key2 = getattr(image_object, "key2", None)
    iv = getattr(image_object, "iv", None)

    if key1 is not None:
        metadata["key1"] = _material_to_hex(key1)
    if key2 is not None:
        metadata["key2"] = _material_to_hex(key2)
    if iv is not None:
        metadata["iv"] = _material_to_hex(iv)

    has_crypto_metadata = any(material is not None for material in (key1, key2, iv))
    return metadata if has_crypto_metadata else None

def change_random_pixel_value(image_object, rng=None):
    """
    Return a copy of image_object where one random pixel value is changed
    to a different value. Padding is preserved.
    """
    if not isinstance(image_object, custom_image):
        raise TypeError("image_object should be a custom_image instance")

    pixel_count = image_object.height * image_object.width
    if pixel_count <= 0:
        raise ValueError("Image should contain at least one pixel")

    if rng is None:
        generator = np.random.default_rng()
    elif isinstance(rng, (int, np.integer)):
        generator = np.random.default_rng(int(rng))
    else:
        generator = rng

    modified_image = copy.copy(image_object)
    modified_image.array = np.array(image_object.array, copy=True)

    pixel_index = int(generator.integers(0, pixel_count))
    original_value = int(modified_image.array[pixel_index])
    offset = int(generator.integers(1, 256))
    new_value = (original_value + offset) % 256
    modified_image.array[pixel_index] = new_value

    modified_image.changed_pixel_index = pixel_index
    modified_image.changed_pixel_coordinates = (
        pixel_index // image_object.width,
        pixel_index % image_object.width,
    )
    modified_image.original_pixel_value = original_value
    modified_image.changed_pixel_value = int(new_value)

    return modified_image

def save_image(image_object, saving_path=None):
    """
    Save a custom_image object using the naming pattern
    {encryption_mode}_{input_name}.png. When encryption metadata is present,
    also save a sidecar JSON file with key1, key2, and IV.
    """
    output_dir = DEFAULT_OUTPUT_DIR if saving_path is None else Path(saving_path)

    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"Saving path should be a directory: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    encryption_mode = str(getattr(image_object, "encryption_mode", "image"))
    input_name = _get_input_name(image_object)
    base_name = f"{encryption_mode}_{input_name}"

    image_path = output_dir / f"{base_name}.png"
    image_matrix = _extract_image_matrix_uint8(image_object)
    Image.fromarray(image_matrix).save(image_path)

    metadata_path = None
    metadata = _build_metadata(image_object, image_path.name)
    if metadata is not None:
        metadata_path = output_dir / f"{base_name}_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "image_path": str(image_path),
        "metadata_path": str(metadata_path) if metadata_path is not None else None,
    }

def chi_square_uniform_test(image_or_array, alpha=0.05, value_count=256):
    """
    Test whether pixel values match a discrete uniform distribution
    using the chi-square goodness-of-fit test.
    """
    values = _extract_pixel_values(image_or_array)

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

def plot_group_value_occurrences(images, titles=None, figure_title=None, columns=5, minimum_value_count=256):
    if len(images) == 0:
        raise ValueError("images should not be empty")
    if titles is not None and len(titles) != len(images):
        raise ValueError("titles should have the same length as images")

    rows = math.ceil(len(images) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3 * rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for index, image in enumerate(images):
        counts = image.count_value_occurrences(minimum_value_count=minimum_value_count)
        values = np.arange(len(counts))
        axes[index].bar(values, counts, width=1.0, color="steelblue")
        axes[index].set_xlim(-0.5, len(counts) - 0.5)
        axes[index].set_xlabel("Value")
        axes[index].set_ylabel("Count")
        if titles is not None:
            axes[index].set_title(titles[index])
        else:
            axes[index].set_title(f"Paveikslas {index + 1}")

    for index in range(len(images), len(axes)):
        axes[index].axis("off")

    if figure_title is not None:
        fig.suptitle(figure_title)
        plt.tight_layout(rect=(0, 0, 1, 0.97))
    else:
        plt.tight_layout()
    plt.show()
    
def kolmogorov_smirnov_uniform_test(image_or_array, alpha=0.05):
    """
    Test whether pixel values match a uniform distribution using the
    one-sample Kolmogorov-Smirnov test.

    Note: this compares discrete pixel values to a continuous uniform
    distribution, so it should be treated as an approximation.
    """
    values = _extract_pixel_values(image_or_array)

    scaled_values = (values + 0.5) / 256
    uniform_cdf = stats.uniform(loc=0.0, scale=1.0).cdf
    result = stats.kstest(scaled_values, uniform_cdf)

    return {
        "test": "kolmogorov-smirnov",
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "alpha": float(alpha),
        "reject_null": bool(result.pvalue < alpha),
        "is_uniform": bool(result.pvalue >= alpha),
    }

def calculate_pixel_correlation_coefficient(original_image_or_array, encrypted_image_or_array):
    """
    Calculate the Pearson correlation coefficient between original and encrypted
    pixel values. Returns NaN when either image has zero variance.
    """
    original_values = _extract_pixel_values(original_image_or_array).astype(np.float64, copy=False)
    encrypted_values = _extract_pixel_values(encrypted_image_or_array).astype(np.float64, copy=False)

    if original_values.size != encrypted_values.size:
        raise ValueError("Original and encrypted images should contain the same number of pixels")
    if original_values.size == 0:
        raise ValueError("Image data is empty")

    if np.all(original_values == original_values[0]) or np.all(encrypted_values == encrypted_values[0]):
        return float("nan")

    correlation_matrix = np.corrcoef(original_values, encrypted_values)
    return float(correlation_matrix[0, 1])

def calculate_image_entropy(image_or_array, value_count=256):
    """
    Calculate Shannon entropy in bits for image pixel values.
    """
    values = _extract_pixel_values(image_or_array)
    if values.size == 0:
        raise ValueError("Image data is empty")

    counts = np.bincount(values, minlength=value_count)[:value_count].astype(np.float64)
    probabilities = counts[counts > 0] / values.size
    entropy = -np.sum(probabilities * np.log2(probabilities))
    return float(entropy)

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
            axes[index].set_title(f"Paveikslas {index + 1}")

        axes[index].axis("off")

    for index in range(len(images), len(axes)):
        axes[index].axis("off")

    plt.tight_layout()
    plt.show()

def evaluate_uniformity(entries, image_labels, counter_length = 64, hash_length = 64):
    results = []
    for image_label, encrypted_image in zip(image_labels, entries):
        chi_result = chi_square_uniform_test(encrypted_image)
        ks_result = kolmogorov_smirnov_uniform_test(encrypted_image)
        results.append({
            "image": image_label,
            "counter_length": counter_length,
            "hash_length": hash_length,
            "chi_square_p_value": float(chi_result["p_value"]),
            "kolmogorov_smirnov_p_value": float(ks_result["p_value"]),
        })
    return results

def results_to_pass_matrix(results, row_key, value_key, row_values, image_labels):
    matrix = []
    for row_value in row_values:
        row = []
        for image_label in image_labels:
            matching_result = next(
                result for result in results
                if result[row_key] == row_value and result["image"] == image_label
            )
            row.append(matching_result[value_key])
        matrix.append(row)

    pass_matrix = pd.DataFrame(matrix, index=row_values, columns=image_labels)
    pass_matrix.index.name = row_key
    pass_matrix.columns.name = "image"
    return pass_matrix
