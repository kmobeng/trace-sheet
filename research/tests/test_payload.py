import pytest

from payload import (
    ID_BITS,
    PAYLOAD_BITS,
    from_bits,
    load_key,
    make_payload,
    split_payload,
    to_bits,
    verify,
)

KEY = b"test-key-only-for-tests"


def test_payload_is_56_bits():
    p = make_payload(KEY)
    assert len(p) == 7
    assert len(to_bits(p)) == PAYLOAD_BITS == 56


def test_fresh_payload_verifies():
    assert verify(make_payload(KEY), KEY)


def test_same_id_and_key_give_same_payload():
    assert make_payload(KEY, copy_id=123) == make_payload(KEY, copy_id=123)


@pytest.mark.parametrize("bit", range(ID_BITS))
def test_changing_any_id_bit_fails_verification(bit):
    bits = to_bits(make_payload(KEY, copy_id=0xA5A5A5A5A5))
    bits[bit] ^= 1  # flip one bit of the copy ID, keep the old tag
    assert not verify(from_bits(bits), KEY)


def test_changed_tag_fails_verification():
    bits = to_bits(make_payload(KEY))
    bits[-1] ^= 1  # flip the last tag bit
    assert not verify(from_bits(bits), KEY)


def test_wrong_key_fails():
    assert not verify(make_payload(KEY, copy_id=42), b"some-other-key")


def test_bits_round_trip():
    p = make_payload(KEY)
    assert from_bits(to_bits(p)) == p


def test_to_bits_order_is_most_significant_first():
    assert to_bits(b"\x80\x01") == [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]


def test_new_payloads_are_different():
    ids = {split_payload(make_payload(KEY))[0] for _ in range(100)}
    assert len(ids) == 100


def test_id_too_big_is_rejected():
    with pytest.raises(ValueError):
        make_payload(KEY, copy_id=2**ID_BITS)


def test_load_key_needs_the_env_variable(monkeypatch):
    monkeypatch.delenv("TRACESHEET_SECRET", raising=False)
    with pytest.raises(RuntimeError):
        load_key()
    monkeypatch.setenv("TRACESHEET_SECRET", "abc")
    assert load_key() == b"abc"
