#This file for encoding picture
import numpy as np
import hashlib
import copy
import time
try:
    from .preprocess import custom_image
except ImportError:
    from preprocess import custom_image

#remake it so it's all in the same class so there would be less funky wunky stuff with new functions and new parameters?
AES_BLOCK_BITS = 128
AES_BLOCK_BYTES = AES_BLOCK_BITS // 8

AES_KEY_SPECS = {
    128: {"key_bytes": 16, "Nk": 4, "Nr": 10},
    192: {"key_bytes": 24, "Nk": 6, "Nr": 12},
    256: {"key_bytes": 32, "Nk": 8, "Nr": 14},
}
AES_KEY_SPECS_BY_BYTES = {
    spec["key_bytes"]: {"bits": bits, **spec}
    for bits, spec in AES_KEY_SPECS.items()
}
SUPPORTED_AES_ROUND_COUNTS = {spec["Nr"] for spec in AES_KEY_SPECS.values()}

S_BOX = np.array([
0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
], dtype=np.uint8)

RCON = np.array([
    0x00,
    0x01,0x02,0x04,0x08,0x10,
    0x20,0x40,0x80,0x1B,0x36
], dtype=np.uint8)

class GF256:
    @staticmethod
    def gmul_byte(a, b):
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

GMUL2_TABLE = np.array([GF256.gmul_byte(i, 2) for i in range(256)], dtype=np.uint8)
GMUL3_TABLE = np.array([GF256.gmul_byte(i, 3) for i in range(256)], dtype=np.uint8)

class EncryptedResults():
    def __init__(self, encrypted_array, key, key2 = None, iv = None, key_length = None):
        self.encrypted_array = encrypted_array
        self.key = key
        if key2 is not None:
            self.key2 = key2
        if iv is not None:
            self.iv = iv
        if key_length is not None:
            self.key_length = key_length

class LookUpTable:
    def __init__(self):
        self.dict = {}
        
    def lookup(self, value):
        return value in self.dict

    def increase_counter(self, value, modulus=None):
        counter, block = self.dict.get(value, (0, None))
        next_counter = counter + 1
        if modulus is not None:
            next_counter %= modulus
        self.dict[value] = (next_counter, block)
        return counter

    def save_to_table(self, hash_key, block):
        # hash_key may be bytes or a string
        self.dict[hash_key] = (0, block)
        return

    def get_block(self, hash_key):
        return self.dict[hash_key][1]
'''
##############################################################################
Basic functions
##############################################################################
'''

def bits_to_bytes(length_bits, name):
    if length_bits is None:
        raise ValueError(f"{name} should be provided")
    if length_bits % 8 != 0:
        raise ValueError(f"{name} must be a multiple of 8 bits")
    return length_bits // 8

def get_counter_modulus(counter_length):
    counter_bytes_length = bits_to_bytes(counter_length, "counter_length")
    return 1 << (counter_bytes_length * 8)

def normalize_aes_length(length_bits):
    if length_bits not in AES_KEY_SPECS:
        raise ValueError("Supported AES key lengths are 128, 192, or 256 bits")
    return length_bits

def get_aes_key_spec_from_length(length_bits):
    normalize_aes_length(length_bits)
    return AES_KEY_SPECS[length_bits]

def get_aes_key_spec_from_size(key_size):
    spec = AES_KEY_SPECS_BY_BYTES.get(key_size)
    if spec is None:
        raise ValueError("Key should be 16, 24, or 32 bytes long (128, 192, or 256 bits)")
    return spec

def resolve_block_length(length):
    if length == AES_BLOCK_BYTES:
        return length
    normalize_aes_length(length)
    return AES_BLOCK_BYTES

def resolve_requested_key_length(length=None, key_length=None, key=None):
    if key_length is not None:
        if length is not None and key_length != length:
            raise ValueError("length and key_length should match when both are provided")
        requested_length = key_length
    elif length is not None:
        requested_length = length
    elif key is not None:
        if isinstance(key, (int, np.integer)):
            raise ValueError("key_length should be provided when key is given as an integer")
        requested_length = infer_aes_key_length_bits(key)
    else:
        requested_length = AES_BLOCK_BITS

    normalize_aes_length(requested_length)
    return requested_length

def key_generation_from_seed(seed, length_bits):
    np.random.seed(seed)
    num_bytes = bits_to_bytes(length_bits, "length")
    key = np.random.randint(0,256,num_bytes,dtype=np.uint8)
    return key.tobytes()

def generate_random_block(block_length):
    rng = np.random.default_rng()
    return rng.integers(0, 256, block_length, dtype=np.uint8).tobytes()

def normalize_block_bytes(value, block_length, name):
    if isinstance(value, int):
        return value.to_bytes(block_length, byteorder='big')

    if isinstance(value, np.ndarray):
        value = np.asarray(value, dtype=np.uint8).tobytes()
    elif isinstance(value, bytearray):
        value = bytes(value)

    if isinstance(value, bytes):
        if len(value) != block_length:
            raise ValueError(f"{name} needs to be {block_length} bytes")
        return value

    raise TypeError(f"{name} should be provided as an int, bytes, bytearray, or numpy array")

def multiple_encryption(images: list[custom_image], key, length = None, key_length = None, mode_key = "Seed", mode_encryption = "ECB", key2 = None, mode_key2 = "Seed", counter_length = None, hash_length = None, iv = None):
    entries = []
    keys = []
    keys2 = None
    ivs = None
    times = []

    if mode_encryption == "SCB":
        keys2 = []
    if mode_encryption == "CBC":
        ivs = []

    for image in images:
        start_time = time.perf_counter()
        entry = encryption(image.array, key, length = length, key_length = key_length, mode_key = mode_key, mode_encryption = mode_encryption, key2 = key2, mode_key2 = mode_key2, counter_length = counter_length, hash_length = hash_length, iv = iv)
        elapsed_time = time.perf_counter() - start_time
        new_image = copy.copy(image)
        new_image.array = entry.encrypted_array
        new_image.encryption_mode = mode_encryption
        new_image.key1 = entry.key
        new_image.key2 = getattr(entry, "key2", None)
        new_image.iv = getattr(entry, "iv", None)
        if hasattr(entry, "key_length"):
            new_image.key_length = entry.key_length
        keys.append(entry.key)
        if isinstance(keys2, list):
            keys2.append(getattr(entry, "key2", None))
        if isinstance(ivs, list):
            ivs.append(getattr(entry, "iv", None))
        entries.append(new_image)
        times.append(elapsed_time)

    dictionary = {
        "entries": entries,
        "keys": keys,
        "keys2": keys2,
        "ivs": ivs,
        "times": times,
    }
    return dictionary

def encryption(array, key, length = None, key_length = None, mode_key = "Seed", mode_encryption = "ECB", key2 = None, mode_key2 = "Seed", counter_length = None, hash_length = None, iv = None):
    """
    input: array with bytes, mode and opt input, key length
    mode_key: "Seed", "Key". Default input is "Seed"
    mode_encryption: "ECB", "SCB", "CBC", "CTR". Default input is "ECB"
    key_length: AES key length in bits, supported values are 128, 192, and 256
    output: class EncryptedResults object
    """
    try:
        key_input = key if mode_key == "Key" else None
        length_bits = resolve_requested_key_length(length = length, key_length = key_length, key = key_input)
        block_length = resolve_block_length(length_bits)
    except ValueError as exc:
        return print(exc)

    #Check image parameters
    if len(array) % block_length != 0:
        return print(f"Array needs to be a multiple of {block_length} bytes ({length_bits} bits)")

    #Check key parameters
    if mode_key == "Seed":
        key = key_generation_from_seed(key, length_bits)
    elif mode_key == "Key":
        key = convert_to_binary(key, length_bits)
    else:
        return print("Incorrect inputs")

    #Check encryption parameters
    if mode_encryption in ("ECB", "AES"):
        pass
    elif mode_encryption == "SCB":
        if key2 is None:
            return print("Second key should be provided in encryption")
        elif mode_key2 == "Seed":
            key2 = key_generation_from_seed(key2, AES_BLOCK_BITS)
        elif mode_key2 == "Key":
            key2 = convert_to_binary(key2, AES_BLOCK_BITS)
        else:
            return print("Incorrect inputs")
        if counter_length is None:
            return print("counter_length should be provided in encryption")
        if hash_length is None:
            return print("hash_length should be provided in encryption")
    elif mode_encryption == "CBC":
        if iv is None:
            iv = generate_random_block(block_length)
        else:
            iv = normalize_block_bytes(iv, block_length, "IV")
    elif mode_encryption == "CTR":
        pass

    #Encrypt
    encrypted_array = encrypt(array, key, length = length_bits, mode = mode_encryption, key2 = key2, counter_length = counter_length, hash_length = hash_length, iv = iv)
    return EncryptedResults(encrypted_array, key, key2, iv, key_length = length_bits)

def encrypt(array, key, **kwargs):
    """
    Input: array, key, key length
    Optional input: mode ("ECB", "SCB", "CBC", "CTR", default = ECB)
    Output: encrypted array
    """
    allowed_kwargs = {"length", "key_length", "mode", "key2", "counter_length", "hash_length", "iv"}
    unexpected_kwargs = set(kwargs) - allowed_kwargs
    if unexpected_kwargs:
        unexpected_list = ", ".join(sorted(unexpected_kwargs))
        raise TypeError(f"encrypt() got unexpected keyword argument(s): {unexpected_list}")

    length = kwargs.get("length")
    key_length = kwargs.get("key_length")
    mode = kwargs.get("mode", "ECB")
    key2 = kwargs.get("key2")
    counter_length = kwargs.get("counter_length")
    hash_length = kwargs.get("hash_length")
    iv = kwargs.get("iv")

    length_bits = resolve_requested_key_length(length = length, key_length = key_length, key = key)
    block_length = resolve_block_length(length_bits)

    if mode in ("ECB", "AES"):
        encrypted = AES(array, key, block_length)
    elif mode == "SCB":
        if key2 is None:
            return print("Second key should be provided in encrypt")
        if counter_length is None:
            return print("counter_length should be provided in encrypt")
        encrypted = SCB(array, key, key2, block_length, counter_length, hash_length = hash_length)
    elif mode == "CBC":
        if iv is None:
            return print("IV should be provided in encrypt")
        encrypted = CBC(array, key, block_length, iv)
    elif mode == "CTR":
        encrypted = CTR(array, key, block_length)
    else:
        return print("Incorrect mode for encrypt")
    enc_array = np.frombuffer(encrypted, dtype=np.uint8)
    return enc_array
    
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

'''
##############################################################################
AES encryption
##############################################################################
'''
def AES(array, key, length):
    block_length = resolve_block_length(length)
    array = np.asarray(array, dtype=np.uint8).reshape(-1)
    round_keys = ExpandRoundKeys(key)
    blocks = array.reshape(-1, block_length)
    encrypted_blocks = AES_apply_rounds(blocks, round_keys)
    return encrypted_blocks.reshape(-1).tobytes()

def CTR(array, key, length):
    block_length = resolve_block_length(length)
    array = np.asarray(array, dtype=np.uint8).reshape(-1)
    round_keys = ExpandRoundKeys(key)
    num_of_blocks = len(array) // block_length
    counter_array = generate_counter_array(num_of_blocks, block_length)
    blocks = counter_array.reshape(-1, block_length)
    encrypted_counter_array = AES_apply_rounds(blocks, round_keys)
    encrypted_counter_array = encrypted_counter_array.reshape(-1)
    encrypted_blocks = np.bitwise_xor(array, encrypted_counter_array)
    return encrypted_blocks

def CBC(array, key, length, iv):
    block_length = resolve_block_length(length)
    array = np.asarray(array, dtype=np.uint8).reshape(-1)
    iv = np.frombuffer(normalize_block_bytes(iv, block_length, "IV"), dtype=np.uint8)
    round_keys = ExpandRoundKeys(key)
    blocks = array.reshape(-1, block_length)
    encrypted_blocks = np.empty_like(blocks)
    previous_block = iv

    for block_index, block in enumerate(blocks):
        chained_block = np.bitwise_xor(block, previous_block)
        encrypted_block = AES_apply_rounds(chained_block, round_keys)
        encrypted_blocks[block_index] = encrypted_block
        previous_block = encrypted_block

    return encrypted_blocks.reshape(-1).tobytes()

def AES_single_block(block, key, length):
    block_length = resolve_block_length(length)
    block = np.asarray(block, dtype=np.uint8).reshape(-1)
    round_keys = prepare_round_keys(key)
    return AES_apply_rounds(block, round_keys)

def AES_apply_rounds(state, round_keys):
    total_rounds = get_round_count(round_keys)
    state = np.bitwise_xor(state, round_keys[0])
    for round_number in range(1, total_rounds):
        state = SubBytes(state)
        state = ShiftRows(state)
        state = MixColumns(state)
        state = np.bitwise_xor(state, round_keys[round_number])
    state = SubBytes(state)
    state = ShiftRows(state)
    state = np.bitwise_xor(state, round_keys[total_rounds])
    return state

'''
##############################################################################
SCB exclusive
##############################################################################
'''
def SCB(array, key1, key2, block_length=AES_BLOCK_BITS, counter_length=32, hash_length = None):
    block_length = resolve_block_length(block_length)
    array = np.asarray(array, dtype=np.uint8).reshape(-1)
    round_keys = ExpandRoundKeys(key1)
    key2 = np.frombuffer(key2, dtype=np.uint8)
    counter_modulus = get_counter_modulus(counter_length)
    table = LookUpTable()
    encrypted = np.empty(len(array), dtype=np.uint8)

    for i in range(0, len(array), block_length):
        Mi = array[i:i+block_length]
        h = hash_block(Mi, hash_length)

        if table.lookup(h):
            counter = table.increase_counter(h, counter_modulus)
            new_block = generate_new_block(key2, counter, h, block_length, counter_length)
            Ci = AES_apply_rounds(new_block, round_keys)
        else:
            Ci = AES_apply_rounds(Mi, round_keys)
            table.save_to_table(h, Mi)

        encrypted[i:i+block_length] = Ci

    return encrypted.tobytes()

def hash_block(block, hash_length):
    # Ensure block is bytes
    if isinstance(block, np.ndarray):
        block_bytes = block.tobytes()
    elif isinstance(block, bytes):
        block_bytes = block
    else:
        raise TypeError("block must be numpy array or bytes")
    digest = hashlib.sha256(block_bytes).digest()
    num_bytes = bits_to_bytes(hash_length, "hash_length")
    if num_bytes > len(digest):
        raise ValueError("hash_length cannot exceed 256 bits for SHA-256")
    return digest[:num_bytes]

def _build_zero_padding(padding_length):
    return b'\x00' * padding_length

def _build_random_padding(padding_length):
    if padding_length <= 0:
        return b''
    return np.random.randint(0, 256, size=padding_length, dtype=np.uint8).tobytes()

def generate_new_block(key2, counter, block_hash, block_length, counter_length, random_padding=False):
    """Generate repetition block as in the encryption pseudo-code."""
    block_length = resolve_block_length(block_length)
    key2_bytes = normalize_block_bytes(key2, block_length, "Second key")
    key2 = np.frombuffer(key2_bytes, dtype=np.uint8)

    if isinstance(block_hash, bytes):
        block_hash_bytes = block_hash
    elif isinstance(block_hash, str):
        block_hash_bytes = bytes.fromhex(block_hash)
    else:
        raise TypeError("block_hash must be bytes or a hex string")

    counter_bytes_length = bits_to_bytes(counter_length, "counter_length")
    max_counter_value = get_counter_modulus(counter_length)
    counter %= max_counter_value
    counter_bytes = counter.to_bytes(counter_bytes_length, byteorder='big')

    padding_length = block_length - len(counter_bytes) - len(block_hash_bytes)
    if padding_length < 0:
        raise ValueError("counter_length and hash_length do not fit in one AES block")

    if random_padding:
        padding = _build_random_padding(padding_length)
    else:
        padding = _build_zero_padding(padding_length)

    combined = padding + counter_bytes + block_hash_bytes
    combined_array = np.frombuffer(combined, dtype=np.uint8)
    return np.bitwise_xor(combined_array, key2)

'''
##############################################################################
Basic encoding functions
##############################################################################
'''
def RotWord(word):
    return np.roll(word, -1)

def SubWord(word):
    return S_BOX[word]

def KeyExpansion(key):
    key = normalize_key_array(key).reshape(-1)
    spec = get_aes_key_spec_from_size(key.size)

    Nk = spec["Nk"]
    Nb = 4   # block size
    Nr = spec["Nr"]

    w = np.zeros((Nb * (Nr + 1), 4), dtype=np.uint8)

    for i in range(Nk):
        w[i] = key[4*i:4*(i+1)]

    for i in range(Nk, Nb * (Nr + 1)):
        temp = w[i - 1].copy()

        if i % Nk == 0:
            temp = SubWord(RotWord(temp))
            temp[0] ^= RCON[i // Nk]
        elif Nk > 6 and i % Nk == 4:
            temp = SubWord(temp)

        w[i] = w[i - Nk] ^ temp

    return w

def normalize_key_array(key):
    if isinstance(key, bytes):
        return np.frombuffer(key, dtype=np.uint8)
    return np.asarray(key, dtype=np.uint8)

def ExpandRoundKeys(key):
    key_array = normalize_key_array(key).reshape(-1)
    spec = get_aes_key_spec_from_size(key_array.size)
    expanded_words = KeyExpansion(key_array)
    return expanded_words.reshape(spec["Nr"] + 1, AES_BLOCK_BYTES)

def prepare_round_keys(key):
    key_array = normalize_key_array(key)

    if key_array.ndim == 2 and key_array.shape[1] == AES_BLOCK_BYTES:
        get_round_count(key_array)
        return key_array

    return ExpandRoundKeys(key_array)

def get_round_count(round_keys):
    round_keys = np.asarray(round_keys, dtype=np.uint8)

    if round_keys.ndim != 2 or round_keys.shape[1] != AES_BLOCK_BYTES:
        raise ValueError(f"Round keys should have shape (Nr + 1, {AES_BLOCK_BYTES})")

    total_rounds = round_keys.shape[0] - 1
    if total_rounds not in SUPPORTED_AES_ROUND_COUNTS:
        raise ValueError("Round keys should contain 11, 13, or 15 round keys")

    return total_rounds

def infer_aes_key_length_bits(key):
    key_array = normalize_key_array(key)

    if key_array.ndim == 2 and key_array.shape[1] == AES_BLOCK_BYTES:
        total_rounds = get_round_count(key_array)
        for bits, spec in AES_KEY_SPECS.items():
            if spec["Nr"] == total_rounds:
                return bits
        raise ValueError("Could not infer AES key length from round keys")

    key_array = key_array.reshape(-1)
    spec = get_aes_key_spec_from_size(key_array.size)
    return spec["bits"]
    
def get_round_key(w, round_number):
    return w[round_number*4:(round_number+1)*4].flatten()
    
def AddRoundKey(state, key, round_number):
    round_keys = prepare_round_keys(key)
    round_key = round_keys[round_number]
    return np.bitwise_xor(state, round_key)
    
def XOR_single_block_encryption(block, key):
    block = np.asarray(block, dtype=np.uint8)
    key = np.asarray(key, dtype=np.uint8)
    if block.shape != key.shape:
        raise ValueError(f"Shape mismatch: {block.shape} vs {key.shape}")
    return np.bitwise_xor(block, key)
    
def ShiftRows(block):
    block = np.asarray(block, dtype=np.uint8)
    original_shape = block.shape
    state = block.reshape(-1, 4, 4)
    shifted = np.empty_like(state)

    for row_index in range(4):
        shifted[:, row_index, :] = np.roll(state[:, row_index, :], row_index, axis=1)

    return shifted.reshape(original_shape)

def gmul2(x):
    """Multiply by 2 in GF(2^8)"""
    return ((x << 1) ^ (((x >> 7) & 1) * 0x1b)) & 0xff

def gmul3(x):
    """Multiply by 3 in GF(2^8)"""
    return gmul2(x) ^ x

def MixColumns(block):
    block = np.asarray(block, dtype=np.uint8)
    original_shape = block.shape
    state = block.reshape(-1, 4, 4)

    a0 = state[:, 0, :]
    a1 = state[:, 1, :]
    a2 = state[:, 2, :]
    a3 = state[:, 3, :]

    mixed = np.empty_like(state)
    mixed[:, 0, :] = GMUL2_TABLE[a0] ^ GMUL3_TABLE[a1] ^ a2 ^ a3
    mixed[:, 1, :] = a0 ^ GMUL2_TABLE[a1] ^ GMUL3_TABLE[a2] ^ a3
    mixed[:, 2, :] = a0 ^ a1 ^ GMUL2_TABLE[a2] ^ GMUL3_TABLE[a3]
    mixed[:, 3, :] = GMUL3_TABLE[a0] ^ a1 ^ a2 ^ GMUL2_TABLE[a3]

    return mixed.reshape(original_shape)

def SubBytes(block):
    """
    block : numpy array (dtype=np.uint8)
    length: block length (unused but kept for compatibility)

    Returns substituted block
    """
    block = np.asarray(block, dtype=np.uint8)
    return S_BOX[block]

def generate_counter_array(num_blocks, block_length):
    counter_array = np.zeros(num_blocks * block_length, dtype=np.uint8)
    for i in range(num_blocks):
        counter_value = i.to_bytes(block_length, byteorder='big')
        counter_array[i * block_length:(i + 1) * block_length] = np.frombuffer(counter_value, dtype=np.uint8)
    return counter_array
