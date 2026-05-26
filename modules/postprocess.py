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

def flip_random_bit(image_object, rng=None):
    """
    Return a copy of image_object where one random plaintext bit is flipped.
    The bit is chosen only from the unpadded image region.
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
    bit_offset = int(generator.integers(0, 8))
    bit_mask = 1 << (7 - bit_offset)

    original_value = int(modified_image.array[pixel_index])
    new_value = original_value ^ bit_mask
    modified_image.array[pixel_index] = new_value

    modified_image.changed_pixel_index = pixel_index
    modified_image.changed_pixel_coordinates = (
        pixel_index // image_object.width,
        pixel_index % image_object.width,
    )
    modified_image.changed_bit_offset = bit_offset
    modified_image.changed_bit_index = pixel_index * 8 + bit_offset
    modified_image.original_pixel_value = original_value
    modified_image.changed_pixel_value = int(new_value)

    return modified_image

def _normalize_avalanche_vectors(avalanche_vectors):
    matrix = np.asarray(avalanche_vectors, dtype=np.uint8)

    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    elif matrix.ndim != 2:
        raise ValueError("avalanche_vectors should be a 1D vector or a 2D matrix")

    if matrix.size == 0:
        raise ValueError("avalanche_vectors should not be empty")

    if np.any((matrix != 0) & (matrix != 1)):
        raise ValueError("avalanche_vectors should contain only binary values")

    return matrix

def _safe_binary_correlation(left_values, right_values):
    left = np.asarray(left_values, dtype=np.float64).reshape(-1)
    right = np.asarray(right_values, dtype=np.float64).reshape(-1)

    if left.size != right.size:
        raise ValueError("Binary vectors should have the same length")

    if left.size == 0:
        raise ValueError("Binary vectors should not be empty")

    if np.all(left == left[0]) or np.all(right == right[0]):
        return 0.0

    correlation_matrix = np.corrcoef(left, right)
    return float(correlation_matrix[0, 1])

def _encode_avalanche_column_patterns(avalanche_vectors):
    matrix = _normalize_avalanche_vectors(avalanche_vectors)
    sample_size = matrix.shape[0]

    if sample_size > 63:
        raise ValueError("Encoding avalanche column patterns supports up to 63 samples")

    weights = (1 << np.arange(sample_size, dtype=np.uint64)).reshape(-1, 1)
    return np.sum(matrix.astype(np.uint64) * weights, axis=0, dtype=np.uint64)

def _decode_avalanche_pattern(pattern, sample_size):
    pattern = int(pattern)
    bits = [(pattern >> bit_index) & 1 for bit_index in range(sample_size)]
    return np.asarray(bits, dtype=np.uint8)

def calculate_avalanche_vector(original_ciphertext, modified_ciphertext):
    """
    Calculate the avalanche vector from Eq. (1) by XORing the two ciphertexts.
    """
    original_values = _extract_pixel_values(original_ciphertext).astype(np.uint8, copy=False)
    modified_values = _extract_pixel_values(modified_ciphertext).astype(np.uint8, copy=False)

    if original_values.size != modified_values.size:
        raise ValueError("Ciphertexts should contain the same number of bytes")

    changed_bytes = np.bitwise_xor(original_values, modified_values)
    return np.unpackbits(changed_bytes).astype(np.uint8, copy=False)

def calculate_avalanche_effect(avalanche_vectors):
    """
    Calculate the sample-based analogue of Eq. (2) from one or more avalanche vectors.
    When multiple vectors are supplied, each row is treated as one observed trial.
    """
    matrix = _normalize_avalanche_vectors(avalanche_vectors)
    sample_size, output_bit_count = matrix.shape
    bit_change_counts = matrix.sum(axis=0, dtype=np.int64)

    return {
        "sample_size": int(sample_size),
        "output_bit_count": int(output_bit_count),
        "bit_change_counts": bit_change_counts,
        "avalanche_effect": float(bit_change_counts.sum() / (sample_size * output_bit_count)),
    }

def calculate_avalanche_effect_from_counts(bit_change_counts, sample_size):
    """
    Calculate the sample-based analogue of Eq. (2) from accumulated bit-change counts.
    """
    counts = np.asarray(bit_change_counts, dtype=np.int64).reshape(-1)

    if counts.size == 0:
        raise ValueError("bit_change_counts should not be empty")
    if sample_size <= 0:
        raise ValueError("sample_size should be positive")

    return {
        "sample_size": int(sample_size),
        "output_bit_count": int(counts.size),
        "bit_change_counts": counts,
        "avalanche_effect": float(counts.sum() / (sample_size * counts.size)),
    }

def calculate_pairwise_bit_independence(avalanche_vectors, left_bit_index, right_bit_index):
    """
    Calculate the sample-based analogue of Eq. (3) for one pair of output bits.
    """
    matrix = _normalize_avalanche_vectors(avalanche_vectors)
    output_bit_count = matrix.shape[1]

    if not 0 <= left_bit_index < output_bit_count:
        raise IndexError("left_bit_index is out of range")
    if not 0 <= right_bit_index < output_bit_count:
        raise IndexError("right_bit_index is out of range")

    correlation = _safe_binary_correlation(
        matrix[:, left_bit_index],
        matrix[:, right_bit_index],
    )

    return {
        "left_bit_index": int(left_bit_index),
        "right_bit_index": int(right_bit_index),
        "correlation": float(correlation),
        "bit_independence": float(abs(correlation)),
    }

def calculate_pairwise_bit_independence_from_patterns(left_pattern, right_pattern, sample_size):
    """
    Calculate the sample-based analogue of Eq. (3) for one pair of encoded
    output-bit patterns collected across multiple trials.
    """
    left_values = _decode_avalanche_pattern(left_pattern, sample_size)
    right_values = _decode_avalanche_pattern(right_pattern, sample_size)
    correlation = _safe_binary_correlation(left_values, right_values)

    return {
        "correlation": float(correlation),
        "bit_independence": float(abs(correlation)),
    }

def calculate_overall_bit_independence(avalanche_vectors):
    """
    Calculate the sample-based analogue of Eq. (4) as the maximal absolute
    correlation across distinct output-bit pairs.
    """
    matrix = _normalize_avalanche_vectors(avalanche_vectors)
    sample_size = matrix.shape[0]
    column_patterns = _encode_avalanche_column_patterns(matrix)
    return calculate_overall_bit_independence_from_patterns(column_patterns, sample_size)

def calculate_overall_bit_independence_from_patterns(column_patterns, sample_size):
    """
    Calculate the sample-based analogue of Eq. (4) from encoded output-bit
    patterns collected across multiple trials.
    """
    patterns = np.asarray(column_patterns, dtype=np.uint64).reshape(-1)

    if patterns.size == 0:
        raise ValueError("column_patterns should not be empty")
    if sample_size <= 0:
        raise ValueError("sample_size should be positive")

    unique_patterns, first_indices = np.unique(patterns, return_index=True)

    if unique_patterns.size < 2:
        return {
            "bit_independence": 0.0,
            "left_bit_index": None,
            "right_bit_index": None,
            "unique_pattern_count": int(unique_patterns.size),
        }

    decoded_patterns = [
        _decode_avalanche_pattern(pattern, sample_size)
        for pattern in unique_patterns
    ]

    best_value = -1.0
    best_pair = (None, None)

    for left_index in range(len(decoded_patterns)):
        for right_index in range(left_index + 1, len(decoded_patterns)):
            correlation = abs(
                _safe_binary_correlation(
                    decoded_patterns[left_index],
                    decoded_patterns[right_index],
                )
            )
            if correlation > best_value:
                best_value = correlation
                best_pair = (
                    int(first_indices[left_index]),
                    int(first_indices[right_index]),
                )

    return {
        "bit_independence": float(best_value),
        "left_bit_index": best_pair[0],
        "right_bit_index": best_pair[1],
        "unique_pattern_count": int(unique_patterns.size),
    }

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
