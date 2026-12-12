"""Error correction for the payload, using Reed-Solomon.

We add repair bytes to the 7-byte payload, so a few bytes read wrong from a photo
can be fixed instead of losing the whole code.

    7 payload bytes + 7 repair bytes = 14 bytes = 112 bits

With N repair bytes, Reed-Solomon can fix:
  - up to N // 2 wrong bytes anywhere (we don't know where they are), or
  - up to N missing bytes if we know their positions ("erasures"),
  - or a mix: 2 * wrong + missing <= N.

It works on whole bytes: one wrong bit spoils a byte, but many wrong bits inside
the same byte still count as one error.

If the damage is too big, decode() returns None, or (rarely) a wrong payload.
The HMAC tag from payload.py catches those wrong payloads.

Usage:
    data = encode(payload)        # 7 bytes -> 14 bytes
    payload = decode(damaged)     # 14 bytes -> 7 bytes, or None
"""

from reedsolo import ReedSolomonError, RSCodec

REPAIR_BYTES = 7  # "double the size": 7 payload bytes + 7 repair bytes


def encode(payload, repair_bytes=REPAIR_BYTES):
    """Add Reed-Solomon repair bytes to the end of the payload."""
    return bytes(RSCodec(repair_bytes).encode(bytes(payload)))


def decode(data, missing=None, repair_bytes=REPAIR_BYTES):
    """Repair and return the original payload, or None if it can't be repaired.

    missing: positions (byte indexes) known to be unreadable, e.g. words hidden
             by a fold or a thumb. Their values in `data` are ignored.
    """
    try:
        payload, _, _ = RSCodec(repair_bytes).decode(bytes(data), erase_pos=missing or None)
    except ReedSolomonError:
        return None
    return bytes(payload)


if __name__ == "__main__":
    from payload import make_payload, to_bits

    p = make_payload(b"demo-key-not-secret")
    data = encode(p)
    print(f"payload : {p.hex()}  ({len(to_bits(p))} bits)")
    print(f"encoded : {data.hex()}  ({len(to_bits(data))} bits)")

    damaged = bytearray(data)
    for i in (1, 6, 12):  # break 3 bytes
        damaged[i] ^= 0xFF
    print(f"damaged : {bytes(damaged).hex()}  (3 bytes wrong)")
    print(f"repaired: {decode(damaged).hex()}  matches: {decode(damaged) == p}")
