#!/usr/bin/env python3
"""Randomized differential checks for the optimized string/bytes decoders."""
import os
import random
import struct
import sys

sys.path.insert(0, "/srv/fb2/feng0732/0629-cbor2-3-0791c266/python")
from cbor2 import CBORDecodeError, CBORDecodeEOF, loads  # noqa: E402

random.seed(20261210)
MODES = ["strict", "replace", "ignore", "backslashreplace", "surrogateescape"]
fails = []
n_cases = 0


def hdr_fixed(major, n):
    base = 0x40 if major == 2 else 0x60
    if n < 24:
        return bytes([base + n])
    if n <= 0xFF:
        return bytes([base + 24, n])  # subtype 24 marker: major|24
    if n <= 0xFFFF:
        return bytes([base + 25]) + struct.pack(">H", n)
    if n <= 0xFFFFFFFF:
        return bytes([base + 26]) + struct.pack(">I", n)
    return bytes([base + 27]) + struct.pack(">Q", n)


def chunk_hdr(major, n):
    return hdr_fixed(major, n)


def build_indef(major, payload: bytes, rng, chunk_sizes=None):
    out = bytearray([0x5F if major == 2 else 0x7F])
    if chunk_sizes is None:
        # random chunk boundaries
        chunk_sizes = []
        pos = 0
        while pos < len(payload):
            step = rng.choice([1, 2, 3, 7, 16, 64, 255, 256, 1000, 1024, rng.randint(1, 3000)])
            chunk_sizes.append(min(step, len(payload) - pos))
            pos += chunk_sizes[-1]
    pos = 0
    for cs in chunk_sizes:
        out += chunk_hdr(major, cs)
        out += payload[pos:pos + cs]
        pos += cs
    out.append(0xFF)
    return bytes(out)


def check_valid_text():
    global n_cases
    alphabet = "abcé€水🦀\u0000ÿࠀ￿"
    for i in range(1500):
        n_cases += 1
        s = "".join(random.choice(alphabet) for _ in range(random.randint(0, 5000)))
        raw = s.encode("utf-8")
        major = 3
        if random.random() < 0.5:
            data = hdr_fixed(major, len(raw)) + raw
            assert loads(data) == s, f"fixed text case {i} len={len(raw)}"
        else:
            data = build_indef(major, raw, random)
            assert loads(data) == s, f"indef text case {i} len={len(raw)} chunks"


def check_bytes():
    global n_cases
    for i in range(1500):
        n_cases += 1
        payload = bytes(random.randrange(256) for _ in range(random.randint(0, 4000)))
        if random.random() < 0.5:
            data = hdr_fixed(2, len(payload)) + payload
            assert loads(data) == payload
        else:
            data = build_indef(2, payload, random)
            assert loads(data) == payload


def check_error_modes():
    global n_cases
    # random byte strings that may be invalid UTF-8
    for i in range(1200):
        n_cases += 1
        raw = bytes(random.randrange(256) for _ in range(random.randint(0, 3000)))
        indef = random.random() < 0.5
        data = (build_indef(3, raw, random) if indef else hdr_fixed(3, len(raw)) + raw)
        for mode in MODES:
            if mode == "strict":
                try:
                    got = loads(data, str_errors=mode)
                except CBORDecodeError as e:
                    assert isinstance(e.__cause__, UnicodeDecodeError), (mode, type(e.__cause__))
                    continue
                # if no error, it was valid utf-8
                assert got == raw.decode("utf-8")
            else:
                got = loads(data, str_errors=mode)
                # Our implementation decodes the whole concatenated stream in one
                # pass for both fixed and indefinite.
                expected = raw.decode("utf-8", mode)
                assert got == expected, (i, mode, indef, len(raw), len(got), len(expected))


def check_truncation():
    global n_cases
    for i in range(600):
        n_cases += 1
        major = random.choice([2, 3])
        declared = random.choice([
            random.randint(0, 100), 255, 256, 65535, 65536, 65537,
            1 << 20, 1 << 30, (1 << 63) - 1, 1 << 56,
        ])
        actual = bytes(random.randrange(256) for _ in range(random.randint(0, 200)))
        if random.random() < 0.5:
            data = hdr_fixed(major, declared) + actual
        else:
            # indefinite outer with one chunk declaring `declared` but short body
            outer = bytearray([0x5F if major == 2 else 0x7F])
            outer += chunk_hdr(major, declared)
            outer += actual
            outer += b"\xff"
            data = bytes(outer)
        try:
            loads(data)
            # If declared <= len(actual) and header fit, decode may succeed; otherwise must raise
            if declared > len(actual):
                fails.append(f"truncation case {i} major={major} decl={declared} actual={len(actual)} did not raise")
        except (CBORDecodeEOF, CBORDecodeError):
            pass
        except Exception as e:  # noqa: BLE001
            fails.append(f"truncation case {i} raised unexpected {type(e).__name__}: {e}")


if __name__ == "__main__":
    check_valid_text()
    check_bytes()
    check_error_modes()
    check_truncation()
    if fails:
        print(f"{len(fails)} FAILURES")
        for f in fails[:20]:
            print(" -", f)
        sys.exit(1)
    print(f"ALL RANDOM CHECKS PASSED ({n_cases} scenario groups)")
