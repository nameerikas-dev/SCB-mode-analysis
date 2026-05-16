#This file for decoding results
import numpy as np
import copy
import hashlib

from modules.encoder import AES_apply_rounds, generate_counter_array

try:
    from .preprocess import custom_image
    from .encoder import (
        LookUpTable,
        AES_BLOCK_BITS,
        ExpandRoundKeys,
        prepare_round_keys,
        resolve_block_length,
        resolve_requested_key_length,
        bits_to_bytes,
        get_counter_modulus,
        get_round_count,
        normalize_block_bytes,
    )
except ImportError:
    from preprocess import custom_image
    from encoder import (
        LookUpTable,
        AES_BLOCK_BITS,
        ExpandRoundKeys,
        prepare_round_keys,
        resolve_block_length,
        resolve_requested_key_length,
        bits_to_bytes,
        get_counter_modulus,
        get_round_count,
        normalize_block_bytes,
    )

INV_S_BOX = np.array([
    0x52,0x09,0x6A,0xD5,0x30,0x36,0xA5,0x38,0xBF,0x40,0xA3,0x9E,0x81,0xF3,0xD7,0xFB,
    0x7C,0xE3,0x39,0x82,0x9B,0x2F,0xFF,0x87,0x34,0x8E,0x43,0x44,0xC4,0xDE,0xE9,0xCB,
    0x54,0x7B,0x94,0x32,0xA6,0xC2,0x23,0x3D,0xEE,0x4C,0x95,0x0B,0x42,0xFA,0xC3,0x4E,
    0x08,0x2E,0xA1,0x66,0x28,0xD9,0x24,0xB2,0x76,0x5B,0xA2,0x49,0x6D,0x8B,0xD1,0x25,
    0x72,0xF8,0xF6,0x64,0x86,0x68,0x98,0x16,0xD4,0xA4,0x5C,0xCC,0x5D,0x65,0xB6,0x92,
    0x6C,0x70,0x48,0x50,0xFD,0xED,0xB9,0xDA,0x5E,0x15,0x46,0x57,0xA7,0x8D,0x9D,0x84,
    0x90,0xD8,0xAB,0x00,0x8C,0xBC,0xD3,0x0A,0xF7,0xE4,0x58,0x05,0xB8,0xB3,0x45,0x06,
    0xD0,0x2C,0x1E,0x8F,0xCA,0x3F,0x0F,0x02,0xC1,0xAF,0xBD,0x03,0x01,0x13,0x8A,0x6B,
    0x3A,0x91,0x11,0x41,0x4F,0x67,0xDC,0xEA,0x97,0xF2,0xCF,0xCE,0xF0,0xB4,0xE6,0x73,
    0x96,0xAC,0x74,0x22,0xE7,0xAD,0x35,0x85,0xE2,0xF9,0x37,0xE8,0x1C,0x75,0xDF,0x6E,
    0x47,0xF1,0x1A,0x71,0x1D,0x29,0xC5,0x89,0x6F,0xB7,0x62,0x0E,0xAA,0x18,0xBE,0x1B,
    0xFC,0x56,0x3E,0x4B,0xC6,0xD2,0x79,0x20,0x9A,0xDB,0xC0,0xFE,0x78,0xCD,0x5A,0xF4,
    0x1F,0xDD,0xA8,0x33,0x88,0x07,0xC7,0x31,0xB1,0x12,0x10,0x59,0x27,0x80,0xEC,0x5F,
    0x60,0x51,0x7F,0xA9,0x19,0xB5,0x4A,0x0D,0x2D,0xE5,0x7A,0x9F,0x93,0xC9,0x9C,0xEF,
    0xA0,0xE0,0x3B,0x4D,0xAE,0x2A,0xF5,0xB0,0xC8,0xEB,0xBB,0x3C,0x83,0x53,0x99,0x61,
    0x17,0x2B,0x04,0x7E,0xBA,0x77,0xD6,0x26,0xE1,0x69,0x14,0x63,0x55,0x21,0x0C,0x7D
], dtype=np.uint8)

class GF256:
    """
    Precompute multiplication tables for AES GF(2^8) operations.
    Provides fast lookups for MixColumns and inverse MixColumns.
    """
    def __init__(self):
        self.GMUL2  = np.array([self.gmul_byte(i, 2)  for i in range(256)], dtype=np.uint8)
        self.GMUL3  = np.array([self.gmul_byte(i, 3)  for i in range(256)], dtype=np.uint8)
        self.GMUL9  = np.array([self.gmul_byte(i, 9)  for i in range(256)], dtype=np.uint8)
        self.GMUL11 = np.array([self.gmul_byte(i, 11) for i in range(256)], dtype=np.uint8)
        self.GMUL13 = np.array([self.gmul_byte(i, 13) for i in range(256)], dtype=np.uint8)
        self.GMUL14 = np.array([self.gmul_byte(i, 14) for i in range(256)], dtype=np.uint8)

    @staticmethod
    def gmul_byte(a, b):
        """
        Multiply byte a by b in GF(2^8) (AES finite field)
        """
        p = 0
        for _ in range(8):
            if b & 1:
                p ^= a
            hi = a & 0x80
            a = (a << 1) & 0xFF
            if hi:
                a ^= 0x1b
            b >>= 1
        return p

GF = GF256()

'''
##############################################################################
Basic functions
##############################################################################
'''
def normalize_decryption_key_material(key, name):
    if isinstance(key, bytes):
        return key
    if isinstance(key, bytearray):
        return bytes(key)
    if isinstance(key, np.ndarray):
        return np.asarray(key, dtype=np.uint8)

    key_array = np.asarray(key)
    if key_array.ndim in (1, 2):
        return np.asarray(key, dtype=np.uint8)

    raise TypeError(f"{name} should be the key returned by encryption, not a seed")

def multiple_decryption(images, keys = None, length = None, key_length = None, mode_encryption = "ECB", keys2 = None, key2 = None, counter_length = 0, hash_length = None, ivs = None, iv = None):
    if keys2 is None and key2 is not None:
        keys2 = key2
    if ivs is None and iv is not None:
        ivs = iv

    if isinstance(images, dict):
        if keys is None:
            keys = images.get("keys")
        if keys2 is None:
            keys2 = images.get("keys2")
        if ivs is None:
            ivs = images.get("ivs")
        images = images.get("entries")

    if not isinstance(images, list) or any(not isinstance(image, custom_image) for image in images):
        raise TypeError("multiple_decryption expects a list of custom_image objects or the dictionary returned by multiple_encryption. Use decryption() for a single encrypted array.")

    if keys is None:
        raise ValueError("keys should be provided for multiple_decryption")
    if not isinstance(keys, list):
        keys = [keys] * len(images)
    if len(keys) != len(images):
        raise ValueError("keys should have the same length as images")

    if isinstance(keys2, list) and len(keys2) != len(images):
        raise ValueError("keys2 should have the same length as images")
    if isinstance(ivs, list) and len(ivs) != len(images):
        raise ValueError("ivs should have the same length as images")

    entries = []
    for index, image in enumerate(images):
        current_key2 = keys2[index] if isinstance(keys2, list) else keys2
        current_iv = ivs[index] if isinstance(ivs, list) else ivs
        new_image = copy.copy(image)
        entry = decryption(
            image.array,
            keys[index],
            length = length,
            key_length = key_length,
            mode_encryption = mode_encryption,
            key2 = current_key2,
            counter_length = counter_length,
            hash_length = hash_length,
            iv = current_iv,
        )
        new_image.array = entry
        entries.append(new_image)
    return entries

def decryption(array, key, length = None, key_length = None, mode_encryption = "ECB", key2 = None, counter_length = None, hash_length = None, iv = None):
    """
    input: array with bytes and the key returned by encryption
    mode_encryption: "ECB", "SCB", "CBC", "CTR". Default input is "ECB"
    key_length: AES key length in bits, supported values are 128, 192, and 256
    output: transformed flattened matrix
    """
    try:
        key = normalize_decryption_key_material(key, "key")
        length_bits = resolve_requested_key_length(length = length, key_length = key_length, key = key)
    except (TypeError, ValueError) as exc:
        return print(exc)

    if mode_encryption == "SCB":
        if key2 is None:
            return print("Second key should be provided in decryption")
        try:
            key2 = normalize_decryption_key_material(key2, "key2")
        except TypeError as exc:
            return print(exc)
        if counter_length == None:
            return print("Counter length should be provided in decryption")
    elif mode_encryption == "CBC":
        if iv is None:
            return print("IV should be provided in decryption")
    elif mode_encryption == "CTR":
        pass
    return decrypt(array, key, length = length_bits, mode = mode_encryption, key2 = key2, counter_length = counter_length, hash_length = hash_length, iv = iv)

def decrypt(array, key, **kwargs):
    """
    Input: array, key, key length
    Optional input: mode ("AES", "SCB", "CBC", default = AES)
    Output: decrypted array
    """
    length = kwargs.get("length")
    key_length = kwargs.get("key_length")
    mode = kwargs.get("mode", "ECB")
    key2 = kwargs.get("key2")
    counter_length = kwargs.get("counter_length", None)
    hash_length = kwargs.get("hash_length")
    iv = kwargs.get("iv")

    length_bits = resolve_requested_key_length(length = length, key_length = key_length, key = key)
    block_length = resolve_block_length(length_bits)

    if mode in ("ECB", "AES"):
        decrypted = AES_inverse(array, key, block_length)
    elif mode == "SCB":
        if key2 is None:
            return print("Second key should be provided in decrypt")
        if counter_length == None:
            return print("Counter length should be provided in decrypt")
        decrypted = SCB_inverse(array, key, key2, block_length, counter_length, hash_length=hash_length)
    elif mode == "CBC":
        if iv is None:
            return print("IV should be provided in decrypt")
        decrypted = CBC_inverse(array, key, block_length, iv)
    elif mode == "CTR":
        decrypted = CTR_inverse(array, key, block_length)
    else:
        return print("Incorrect mode")
    dec_array = np.frombuffer(decrypted, dtype=np.uint8)
    return dec_array
    
'''
##############################################################################
AES decryption
##############################################################################
'''

def AES_inverse(array, key, length):
    block_length = resolve_block_length(length)
    array = np.asarray(array, dtype=np.uint8).reshape(-1)

    if len(array) % block_length != 0:
        raise ValueError(f"Array needs to be a multiple of {block_length} bytes")

    round_keys = ExpandRoundKeys(key)
    blocks = array.reshape(-1, block_length)
    decrypted_blocks = AES_apply_inverse_rounds(blocks, round_keys)
    return decrypted_blocks.reshape(-1).tobytes()

def AES_single_block_inverse(block, key, length):
    block_length = resolve_block_length(length)
    block = np.asarray(block, dtype=np.uint8).reshape(-1)

    if block.size != block_length:
        raise ValueError(f"Block should be exactly {block_length} bytes long")

    round_keys = prepare_round_keys(key)
    return AES_apply_inverse_rounds(block, round_keys)

def CTR_inverse(array, key, length):
    block_length = resolve_block_length(length)
    array = np.asarray(array, dtype=np.uint8).reshape(-1)
    round_keys = ExpandRoundKeys(key)
    num_of_blocks = len(array) // block_length
    counter_array = generate_counter_array(num_of_blocks, block_length)
    encrypted_counter_array = AES_apply_rounds(counter_array.reshape(-1, block_length), round_keys).reshape(-1)
    decrypted_blocks = np.bitwise_xor(array, encrypted_counter_array)
    return decrypted_blocks.reshape(-1).tobytes()

def CBC_inverse(array, key, length, iv):
    block_length = resolve_block_length(length)
    array = np.asarray(array, dtype=np.uint8).reshape(-1)
    iv = np.frombuffer(normalize_block_bytes(iv, block_length, "IV"), dtype=np.uint8)

    if len(array) % block_length != 0:
        raise ValueError(f"Array needs to be a multiple of {block_length} bytes")

    round_keys = ExpandRoundKeys(key)
    blocks = array.reshape(-1, block_length)
    decrypted_blocks = np.empty_like(blocks)
    previous_block = iv

    for block_index, block in enumerate(blocks):
        decrypted_candidate = AES_apply_inverse_rounds(block, round_keys)
        decrypted_block = np.bitwise_xor(decrypted_candidate, previous_block)
        decrypted_blocks[block_index] = decrypted_block
        previous_block = block

    return decrypted_blocks.reshape(-1).tobytes()

def AES_apply_inverse_rounds(state, round_keys):
    total_rounds = get_round_count(round_keys)
    state = np.bitwise_xor(state, round_keys[total_rounds])
    state = ShiftRows_inverse(state)
    state = SubBytes_inverse(state)

    for round_number in range(total_rounds - 1, 0, -1):
        state = np.bitwise_xor(state, round_keys[round_number])
        state = MixColumns_inverse(state)
        state = ShiftRows_inverse(state)
        state = SubBytes_inverse(state)

    state = np.bitwise_xor(state, round_keys[0])
    return state
'''
##############################################################################
SCB exclusive
##############################################################################
'''

def SCB_inverse(array, key1, key2, block_length=AES_BLOCK_BITS, counter_length=32, hash_length=None):
    block_length = resolve_block_length(block_length)
    counter_bytes_length = bits_to_bytes(counter_length, "counter_length")
    counter_modulus = get_counter_modulus(counter_length)
    max_hash_bytes = block_length - counter_bytes_length

    if max_hash_bytes <= 0:
        raise ValueError("counter_length leaves no room for the block hash")

    hash_length_bytes = None
    if hash_length is not None:
        hash_length_bytes = bits_to_bytes(hash_length, "hash_length")
        if hash_length_bytes > max_hash_bytes:
            raise ValueError("hash_length and counter_length do not fit in one AES block")

    round_keys = ExpandRoundKeys(key1)
    array = np.asarray(array, dtype=np.uint8).reshape(-1)
    key2 = np.frombuffer(key2, dtype=np.uint8)

    hash_tables = {}
    decrypted = np.empty(len(array), dtype=np.uint8)

    for i in range(0, len(array), block_length):
        Ci = array[i:i+block_length]

        candidate = AES_apply_inverse_rounds(Ci, round_keys)
        combined = np.bitwise_xor(candidate, key2)

        repetition_block = decode_repetition_signal(
            combined,
            hash_tables,
            counter_bytes_length,
            block_length,
            counter_modulus,
            hash_length_bytes,
        )

        if repetition_block is None:
            Mi = np.asarray(candidate, dtype=np.uint8).copy()
            store_plaintext_block(hash_tables, Mi, max_hash_bytes, hash_length_bytes)
        else:
            Mi = repetition_block

        decrypted[i:i+block_length] = Mi

    return decrypted.tobytes()

def decode_repetition_signal(combined, hash_tables, counter_bytes_length, block_length, counter_modulus, hash_length_bytes=None):
    combined = np.asarray(combined, dtype=np.uint8).reshape(-1)

    if hash_length_bytes is not None:
        hash_lengths = [hash_length_bytes]
    else:
        hash_lengths = sorted(hash_tables.keys(), reverse=True)

    for current_hash_length in hash_lengths:
        table = hash_tables.get(current_hash_length)
        if not table:
            continue

        padding_length = block_length - counter_bytes_length - current_hash_length
        if padding_length < 0:
            continue
        if not np.all(combined[:padding_length] == 0):
            continue

        counter_start = padding_length
        counter_end = counter_start + counter_bytes_length
        counter = int.from_bytes(combined[counter_start:counter_end].tobytes(), byteorder="big")
        hash_key = combined[counter_end:].tobytes()

        entry = table.get(hash_key)
        if entry is None:
            continue

        expected_counter, block = entry
        if counter != expected_counter:
            continue

        table[hash_key] = ((expected_counter + 1) % counter_modulus, block)
        return np.asarray(block, dtype=np.uint8).copy()

    return None

def store_plaintext_block(hash_tables, block, max_hash_bytes, hash_length_bytes=None):
    digest = hashlib.sha256(np.asarray(block, dtype=np.uint8).tobytes()).digest()

    if hash_length_bytes is not None:
        hash_lengths = [hash_length_bytes]
    else:
        hash_lengths = range(1, max_hash_bytes + 1)

    for current_hash_length in hash_lengths:
        table = hash_tables.setdefault(current_hash_length, {})
        hash_key = digest[:current_hash_length]
        if hash_key not in table:
            table[hash_key] = (0, np.asarray(block, dtype=np.uint8).copy())

def is_repetition_signal(candidate, table, counter_length):
    padding = candidate[:-counter_length]
    last_bytes_hex = candidate[-counter_length:].tobytes().hex()
    return np.all(padding == 0) and table.lookup(last_bytes_hex)

'''
##############################################################################
Basic inverse functions
##############################################################################
'''
def ShiftRows_inverse(block, length=None):
    block = np.asarray(block, dtype=np.uint8)
    original_shape = block.shape
    state = block.reshape(-1, 4, 4)
    shifted = np.empty_like(state)

    for row_index in range(4):
        shifted[:, row_index, :] = np.roll(state[:, row_index, :], -row_index, axis=1)

    return shifted.reshape(original_shape)

def SubBytes_inverse(block, length=None):
    block = np.asarray(block, dtype=np.uint8)
    return INV_S_BOX[block]

def MixColumns_inverse(block):
    block = np.asarray(block, dtype=np.uint8)
    original_shape = block.shape
    state = block.reshape(-1, 4, 4)

    a0 = state[:, 0, :]
    a1 = state[:, 1, :]
    a2 = state[:, 2, :]
    a3 = state[:, 3, :]

    mixed = np.empty_like(state)
    mixed[:, 0, :] = GF.GMUL14[a0] ^ GF.GMUL11[a1] ^ GF.GMUL13[a2] ^ GF.GMUL9[a3]
    mixed[:, 1, :] = GF.GMUL9[a0]  ^ GF.GMUL14[a1] ^ GF.GMUL11[a2] ^ GF.GMUL13[a3]
    mixed[:, 2, :] = GF.GMUL13[a0] ^ GF.GMUL9[a1]  ^ GF.GMUL14[a2] ^ GF.GMUL11[a3]
    mixed[:, 3, :] = GF.GMUL11[a0] ^ GF.GMUL13[a1] ^ GF.GMUL9[a2]  ^ GF.GMUL14[a3]

    return mixed.reshape(original_shape)

def XOR_single_block_decryption(block, key):
    return np.bitwise_xor(block, key)

def convert_to_binary(number, length):
    num_bytes = bits_to_bytes(length, "length")

    if isinstance(number, int):
        return number.to_bytes(num_bytes, byteorder='big')

    if isinstance(number, np.ndarray):
        number = np.asarray(number, dtype=np.uint8).tobytes()
    elif isinstance(number, bytearray):
        number = bytes(number)

    if isinstance(number, bytes):
        if len(number) != num_bytes:
            raise ValueError(f"Key needs to be {num_bytes} bytes ({length} bits)")
        return number

    raise TypeError("Key should be provided as an int, bytes, bytearray, or numpy array")
