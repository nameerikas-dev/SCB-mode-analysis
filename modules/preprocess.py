#This file for picture information/preprocess for encoding
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

AES_BLOCK_BYTES = 16
SUPPORTED_AES_KEY_BITS = {128, 192, 256}
SUPPORTED_IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}

def resolve_padding_length(length):
    if length is None:
        return AES_BLOCK_BYTES
    if length in SUPPORTED_AES_KEY_BITS:
        return AES_BLOCK_BYTES
    return length

class custom_image:
    #padaryti RGB?
    def __init__ (self, path, length = AES_BLOCK_BYTES):
        length = resolve_padding_length(length)
        self.path = str(path)
        #Download image
        img = Image.open(path)
        #Image to greyscale
        gray_img = img.convert("L")
        #Image to matrix
        img_matrix = np.array(gray_img, dtype=np.uint8)
        # Save original shape for fixing image shape
        self.height, self.width = img_matrix.shape
        # Flatten matrix for AES
        flat_data = img_matrix.flatten()
        # padding
        pad_len = length - (len(flat_data) % length)
        self.array = np.append(flat_data, [0]*pad_len)

    def return_image_as_matrix(self):
        """
        Returns image as matrix without padding
        """
        # Remove padding
        array = self.array[:self.height*self.width]
        # Reshape back
        matrix = array.reshape(self.height, self.width).astype(np.float32) / 255.0
        return matrix

    def show_image(self, title = "image"):
        new_image = self.return_image_as_matrix()
        plt.imshow(new_image, cmap='gray', vmin=0, vmax=1)
        plt.title(title)
        plt.axis('off')
        return

    def _extract_values(self):
        values = np.asarray(self.array).reshape(-1)

        if values.size == 0:
            raise ValueError("Image data is empty")
        if not np.issubdtype(values.dtype, np.integer):
            raise TypeError("Image values must be integers")
        if np.any(values < 0):
            raise ValueError("Image values must be non-negative")

        return values.astype(np.int64, copy=False)

    def count_value_occurrences(self, minimum_value_count=256):
        """
        Count how many times each non-negative value appears in the image array.
        Returns a numpy array where the index is the value and the element is the count.
        """
        values = self._extract_values()
        value_count = max(minimum_value_count, int(values.max()) + 1)
        return np.bincount(values, minlength=value_count)

    def plot_value_occurrences(self, title="Value frequency", ax=None, minimum_value_count=256):
        """
        Plot a bar chart showing how many times each value appears in the image array.
        """
        counts = self.count_value_occurrences(minimum_value_count=minimum_value_count)
        values = np.arange(len(counts))

        if ax is None:
            _, ax = plt.subplots()

        ax.bar(values, counts, width=1.0, color="steelblue")
        ax.set_title(title)
        ax.set_xlabel("Value")
        ax.set_ylabel("Count")
        ax.set_xlim(-0.5, len(counts) - 0.5)

        #return counts, ax

def load_images_from_folder(folder_path, key_length=AES_BLOCK_BYTES):
    """
    Load every supported image in a folder as a custom_image object.
    Returns a list of custom_image objects sorted by file name.
    """
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Path is not a folder: {folder}")

    image_paths = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )

    return [custom_image(path, key_length) for path in image_paths]

def generate_white_image(width, height, length=AES_BLOCK_BYTES):
    """
    Generate a white image of specified width and height, and return it as a custom_image object.
    The image will be padded to the specified length.
    """
    length = resolve_padding_length(length)
    # Create a white image (255 for each pixel)
    img_matrix = np.full((height, width), 255, dtype=np.uint8)
    # Flatten matrix for AES
    flat_data = img_matrix.flatten()
    # padding
    pad_len = length - (len(flat_data) % length)
    array = np.append(flat_data, [0]*pad_len)

    # Create a custom_image object without loading from a file
    white_image = custom_image.__new__(custom_image)  # Create an uninitialized instance
    white_image.path = None
    white_image.height = height
    white_image.width = width
    white_image.array = array

    return white_image

def generate_checkered_image(width, height, block_length = 64, key_length=AES_BLOCK_BYTES):
    """
    Generate a checkered image of specified width and height, and return it as a custom_image object.
    The image will be padded to the specified length.
    """
    length = resolve_padding_length(key_length)
    # Creates colored blocks of specified block_length
    white_block = np.full((block_length, block_length), 255, dtype=np.uint8)
    black_block = np.zeros((block_length, block_length), dtype=np.uint8)

    # Create a checkered image (0 and 255 for each pixel)
    img_matrix = np.zeros((height, width), dtype=np.uint8)
    for i in range(0, height, block_length):
        for j in range(0, width, block_length):
            if (i // block_length + j // block_length) % 2 == 0:
                img_matrix[i:i+block_length, j:j+block_length] = white_block
            else:
                img_matrix[i:i+block_length, j:j+block_length] = black_block

    img_matrix = img_matrix.astype(np.uint8)
    # Flatten matrix for AES
    flat_data = img_matrix.flatten()
    # padding
    pad_len = length - (len(flat_data) % length)
    array = np.append(flat_data, [0]*pad_len)

    # Create a custom_image object without loading from a file
    checkered_image = custom_image.__new__(custom_image)  # Create an uninitialized instance
    checkered_image.path = None
    checkered_image.height = height
    checkered_image.width = width
    checkered_image.array = array

    return checkered_image

'''
def get_bytes(path, length = 16):
    """
    Input: image path, length (by default 16)
    Output: height of original picture, width of original picture and flattened and padded matrix converted into bytes for future processing
    """
    length = resolve_padding_length(length)
    #Download image
    img = Image.open(path)
    #Image to greyscale
    gray_img = img.convert("L")
    #Image to matrix
    img_matrix = np.array(gray_img, dtype=np.uint8)
    # Save original shape for fixing image shape
    self.height, self.width = img_matrix.shape
    # Flatten matrix for AES
    flat_data = img_matrix.flatten()
    # padding
    pad_len = length - (len(flat_data) % length)
    self.array = np.append(flat_data, [0]*pad_len)
    return
'''
