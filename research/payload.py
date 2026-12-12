"""Make and check the 56-bit code hidden in each printed copy.

    copy ID (40 bits, random)  +  tag (16 bits)  =  56 bits = 7 bytes

The tag is an HMAC (a keyed "check stamp") of the copy ID, made with a secret key
that only the server knows. A misread or invented code almost never has the right
tag (1 chance in 65,536), so we can tell a correct read from a wrong one.

Usage:
    key = load_key()                       # from the TRACESHEET_SECRET env variable
    payload = make_payload(key)            # 7 bytes
    verify(payload, key)                   # True
    bits = to_bits(payload)                # [0, 1, 1, ...]  56 values, one per word
"""

import hashlib
import hmac
import os
import secrets

ID_BITS = 40
TAG_BITS = 16
PAYLOAD_BITS = ID_BITS + TAG_BITS  # 56
ID_BYTES = ID_BITS // 8  # 5
TAG_BYTES = TAG_BITS // 8  # 2
PAYLOAD_BYTES = PAYLOAD_BITS // 8  # 7

KEY_ENV = "TRACESHEET_SECRET"


def load_key():
    """Read the secret key from the environment. Never hard-code a real key."""
    value = os.environ.get(KEY_ENV)
    if not value:
        raise RuntimeError(f"set the {KEY_ENV} environment variable to a long random string")
    return value.encode()


def new_copy_id():
    """A random 40-bit number. `secrets` is unpredictable, unlike `random`."""
    return secrets.randbits(ID_BITS)


def make_tag(copy_id, key):
    """16-bit tag: HMAC-SHA256 of the ID's 5 bytes, keeping the first 2 bytes."""
    if not 0 <= copy_id < 2**ID_BITS:
        raise ValueError("copy_id must fit in 40 bits")
    digest = hmac.new(key, copy_id.to_bytes(ID_BYTES, "big"), hashlib.sha256).digest()
    return digest[:TAG_BYTES]


def make_payload(key, copy_id=None):
    """Return the 7-byte payload: 5 bytes of copy ID followed by 2 bytes of tag."""
    if copy_id is None:
        copy_id = new_copy_id()
    tag = make_tag(copy_id, key)  # checks the ID fits in 40 bits first
    return copy_id.to_bytes(ID_BYTES, "big") + tag


def split_payload(payload):
    """7 bytes -> (copy_id as int, tag as bytes)."""
    if len(payload) != PAYLOAD_BYTES:
        raise ValueError(f"payload must be {PAYLOAD_BYTES} bytes")
    return int.from_bytes(payload[:ID_BYTES], "big"), payload[ID_BYTES:]


def verify(payload, key):
    """True if the tag matches the copy ID for this key.

    compare_digest takes the same time whether the tags differ early or late,
    so timing can't reveal how close a guess was.
    """
    copy_id, tag = split_payload(payload)
    return hmac.compare_digest(tag, make_tag(copy_id, key))


def to_bits(data):
    """Bytes -> list of 0/1, most significant bit of each byte first."""
    return [(byte >> (7 - i)) & 1 for byte in data for i in range(8)]


def from_bits(bits):
    """List of 0/1 (length a multiple of 8) -> bytes. Inverse of to_bits."""
    if len(bits) % 8:
        raise ValueError("number of bits must be a multiple of 8")
    out = bytearray()
    for i in range(0, len(bits), 8):
        byte = 0
        for bit in bits[i : i + 8]:
            byte = (byte << 1) | (bit & 1)
        out.append(byte)
    return bytes(out)


if __name__ == "__main__":
    # Demo with a throwaway key, so it runs without any setup.
    demo_key = b"demo-key-not-secret"
    p = make_payload(demo_key)
    cid, tag = split_payload(p)
    print(f"copy ID : {cid}")
    print(f"tag     : {int.from_bytes(tag, 'big')}")
    print(f"bits    : {''.join(map(str, to_bits(p)))}  ({len(to_bits(p))} bits)")
    print(f"verifies: {verify(p, demo_key)}")
