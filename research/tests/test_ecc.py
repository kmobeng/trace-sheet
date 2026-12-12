import random

import pytest

from ecc import REPAIR_BYTES, decode, encode
from payload import from_bits, make_payload, to_bits, verify

KEY = b"test-key-only-for-tests"
TRIALS = 300


def damage_bytes(data, positions, rng):
    """Change the bytes at `positions` to a different random value."""
    out = bytearray(data)
    for i in positions:
        out[i] ^= rng.randrange(1, 256)  # XOR with a non-zero value always changes it
    return bytes(out)


def test_encoded_length_is_payload_plus_repair_bytes():
    assert len(encode(make_payload(KEY))) == 7 + REPAIR_BYTES == 14


def test_undamaged_code_comes_back_unchanged():
    p = make_payload(KEY)
    assert decode(encode(p)) == p


def test_payload_bytes_are_kept_at_the_start():
    # Reed-Solomon here is "systematic": the original bytes are unchanged, repair
    # bytes are added after them. Handy for debugging.
    p = make_payload(KEY)
    assert encode(p)[:7] == p


@pytest.mark.parametrize("n_wrong", [1, 2, 3])
def test_up_to_3_wrong_bytes_are_always_repaired(n_wrong):
    rng = random.Random(n_wrong)
    for _ in range(TRIALS):
        p = make_payload(KEY)
        data = encode(p)
        positions = rng.sample(range(len(data)), n_wrong)
        assert decode(damage_bytes(data, positions, rng)) == p


def test_many_wrong_bits_inside_3_bytes_are_repaired():
    rng = random.Random(7)
    for _ in range(TRIALS):
        p = make_payload(KEY)
        bits = to_bits(encode(p))
        for byte in rng.sample(range(14), 3):
            for b in range(8):  # flip all 8 bits of the byte
                bits[byte * 8 + b] ^= 1
        assert decode(from_bits(bits)) == p


@pytest.mark.parametrize("n_missing", [1, 4, 7])
def test_up_to_7_known_missing_bytes_are_repaired(n_missing):
    rng = random.Random(100 + n_missing)
    for _ in range(TRIALS):
        p = make_payload(KEY)
        data = encode(p)
        missing = rng.sample(range(len(data)), n_missing)
        assert decode(damage_bytes(data, missing, rng), missing=missing) == p


def test_mix_of_wrong_and_missing_within_the_limit():
    # 2 * wrong + missing <= 7: here 2 * 2 + 3 = 7
    rng = random.Random(42)
    for _ in range(TRIALS):
        p = make_payload(KEY)
        data = encode(p)
        positions = rng.sample(range(len(data)), 5)
        missing, wrong = positions[:3], positions[3:]
        assert decode(damage_bytes(data, positions, rng), missing=missing) == p


def test_too_much_damage_never_gives_a_wrong_code_that_passes_the_stamp():
    """Beyond the limit, decode may fail or 'repair' to the wrong code.
    Either way, we must never end up with a wrong payload that verifies."""
    rng = random.Random(99)
    failed = wrong_but_caught = 0
    for _ in range(TRIALS):
        p = make_payload(KEY)
        data = encode(p)
        positions = rng.sample(range(len(data)), 5)  # 5 wrong bytes > limit of 3
        result = decode(damage_bytes(data, positions, rng))
        if result is None:
            failed += 1
        else:
            assert result == p or not verify(result, KEY)
            if result != p:
                wrong_but_caught += 1
    # Most heavy damage should be reported as "can't fix".
    assert failed > TRIALS * 0.9
