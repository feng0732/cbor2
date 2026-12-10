#!/usr/bin/env python3
"""Acceptance checks for the cbor2 long-string optimization."""
import hashlib
import os
import resource
import struct
import subprocess
import sys
import time
from io import BytesIO

ROOT = "/srv/fb2/feng0732/0629-cbor2-3-0791c266"
sys.path.insert(0, ROOT + "/python")

import cbor2  # noqa: E402
from cbor2 import CBORDecodeEOF, CBORDecodeError, CBORDecoder, load, loads  # noqa: E402

MiB = 1024 * 1024
failures = []


def check(cond, msg):
    print(("PASS" if cond else "FAIL"), "-", msg)
    if not cond:
        failures.append(msg)


def pattern(n, seed=0):
    """Deterministic payload pattern."""
    base = (b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*()_-+=<>?/[]{}"
            + bytes([seed & 255]))
    return (base * (n // len(base) + 1))[:n]


def fixed_payload(n, major):
    """Definite-length CBOR string/bytes header + pattern body."""
    if n < 24:
        hdr = bytes([(0x40 if major == 2 else 0x60) + n])
    elif n <= 0xFF:
        hdr = bytes([0x58 if major == 2 else 0x78, n])
    elif n <= 0xFFFF:
        hdr = bytes([0x59 if major == 2 else 0x79]) + struct.pack(">H", n)
    elif n <= 0xFFFFFFFF:
        hdr = bytes([0x5A if major == 2 else 0x7A]) + struct.pack(">I", n)
    else:
        hdr = bytes([0x5B if major == 2 else 0x7B]) + struct.pack(">Q", n)
    return hdr + pattern(n, major)


def indef_payload(total, chunk, major):
    """Indefinite CBOR string with `chunk`-sized chunks of pattern data.

    Returns (wire_bytes, expected_body); every chunk carries the same
    chunk-length pattern block, so the concatenated body is that block
    repeated total//chunk times.
    """
    assert total % chunk == 0
    block = pattern(chunk, major)
    out = bytearray([0x5F if major == 2 else 0x7F])
    for _ in range(total // chunk):
        if chunk < 24:
            out.append((0x40 if major == 2 else 0x60) + chunk)
        elif chunk <= 0xFF:
            out += bytes([0x58 if major == 2 else 0x78, chunk])
        elif chunk <= 0xFFFF:
            out += bytes([0x59 if major == 2 else 0x79]) + struct.pack(">H", chunk)
        else:
            out += bytes([0x5A if major == 2 else 0x7A]) + struct.pack(">I", chunk)
        out += block
    out.append(0xFF)
    return bytes(out), block * (total // chunk)


def bench(fn, repeats=7, warmup=2):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2], min(ts), ts, r


def main():
    print("== correctness ==")
    for major, name, ctor in [(2, "bytes", fixed_payload), (3, "text", fixed_payload)]:
        for n in [0, 1, 23, 24, 255, 256, 65535, 65536, 65537, 100_000, 4 * MiB]:
            data = ctor(n, major)
            r = loads(data)
            expected = pattern(n, major)
            if major == 3:
                expected = expected.decode("latin-1")  # pattern is all ASCII-ish bytes <128? base includes only ascii
            ok = r == expected
            check(ok, f"fixed {name} n={n} content")
            if not ok:
                print("   got len", len(r), "expected", len(expected))

    for major, name in [(2, "bytes"), (3, "text")]:
        for total, chunk in [(64 * MiB, 1024), (8 * MiB, 1024), (32 * MiB, 1024),
                             (100000, 1000), (131072, 65536), (2048, 1)]:
            data, expected_body = indef_payload(total, chunk, major)
            r = loads(data)
            expected = expected_body if major == 2 else expected_body.decode("ascii")
            check(r == expected, f"indef {name} total={total} chunk={chunk} content")

    print("== performance (loads, bytes input) ==")
    results = {}
    scenarios = [
        ("fixed-bytes", 2, "fixed", 8 * MiB),
        ("fixed-bytes", 2, "fixed", 32 * MiB),
        ("fixed-bytes", 2, "fixed", 256 * MiB),
        ("fixed-text", 3, "fixed", 8 * MiB),
        ("fixed-text", 3, "fixed", 32 * MiB),
        ("indef-bytes-1k", 2, "indef", 8 * MiB, 1024),
        ("indef-bytes-1k", 2, "indef", 32 * MiB, 1024),
        ("indef-bytes-1k", 2, "indef", 64 * MiB, 1024),
        ("indef-text-1k", 3, "indef", 8 * MiB, 1024),
        ("indef-text-1k", 3, "indef", 32 * MiB, 1024),
        ("indef-text-1k", 3, "indef", 64 * MiB, 1024),
    ]
    timings = {}
    for scen in scenarios:
        label, major, kind, n = scen[:4]
        chunk = scen[4] if len(scen) > 4 else 0
        if kind == "fixed":
            data = fixed_payload(n, major)
            expected_body = pattern(n, major)
        else:
            data, expected_body = indef_payload(n, chunk, major)
        med, best, ts, r = bench(lambda: loads(data), repeats=5, warmup=1)
        assert r == (expected_body if major == 2 else expected_body.decode("ascii")), \
            f"content mismatch for {label} {n}"
        timings[(label, n)] = med
        print(f"{label:18s} n={n//MiB:4d}MiB median={med*1000:8.1f}ms best={best*1000:8.1f}ms "
              f"runs={[f'{t*1000:.0f}' for t in ts]}")
        if label in ("indef-bytes-1k", "indef-text-1k") and n == 64 * MiB:
            check(med < 0.5, f"TARGET {label} 64MiB/1KiB median<0.5s (got {med:.3f}s)")
        if label == "fixed-bytes" and n == 256 * MiB:
            check(med < 1.0, f"TARGET fixed-bytes 256MiB median<1s (got {med:.3f}s)")

    for label in ["fixed-bytes", "fixed-text", "indef-bytes-1k", "indef-text-1k"]:
        ratio = timings[(label, 32 * MiB)] / timings[(label, 8 * MiB)]
        print(f"RATIO {label}: t32/t8 = {ratio:.2f}")
        check(ratio <= 5.0, f"RATIO {label} 32/8 <=5 (got {ratio:.2f})")

    print("== performance via load(BytesIO) file path ==")
    for label, major, kind, n, chunk in [
        ("fixed-bytes-file", 2, "fixed", 64 * MiB, 0),
        ("indef-bytes-file-1k", 2, "indef", 64 * MiB, 1024),
        ("indef-text-file-1k", 3, "indef", 64 * MiB, 1024),
    ]:
        if kind == "fixed":
            data = fixed_payload(n, major)
            expected_body = pattern(n, major)
        else:
            data, expected_body = indef_payload(n, chunk, major)
        med, best, ts, r = bench(lambda: load(BytesIO(data)), repeats=3, warmup=1)
        print(f"{label:22s} median={med*1000:8.1f}ms best={best*1000:8.1f}ms")
        expected = expected_body if major == 2 else expected_body.decode("ascii")
        check(r == expected, f"{label} content")

    print("== truncation behavior ==")
    # definite bytes/text declaring 256MiB but only a few bytes present
    for major, nm in [(2, "bytes"), (3, "text")]:
        data = bytes([0x5B if major == 2 else 0x7B]) + struct.pack(">Q", 256 * MiB) + b"short"
        try:
            loads(data)
            check(False, f"truncated fixed {nm} raises")
        except CBORDecodeEOF as e:
            check("premature end of stream" in str(e), f"truncated fixed {nm} -> CBORDecodeEOF: {e}")
        except CBORDecodeError as e:
            check(False, f"truncated fixed {nm} unexpected {type(e).__name__}: {e}")
    # indefinite with a chunk claiming a huge length
    data = b"\x5f" + b"\x5b" + struct.pack(">Q", 256 * MiB) + b"x" + b"\xff"
    try:
        loads(data)
        check(False, "truncated indef bytes chunk raises")
    except CBORDecodeEOF as e:
        check("premature end of stream" in str(e), f"truncated indef bytes -> CBORDecodeEOF")
    except CBORDecodeError:
        pass
    # the exact repo regression shape
    try:
        loads(bytes.fromhex("437879"))
    except CBORDecodeEOF:
        check(True, "repo truncation sample 437879 -> CBORDecodeEOF")
    else:
        check(False, "repo truncation sample raised")

    print("== str_errors compatibility (long + indefinite + split boundaries) ==")
    modes = ["strict", "replace", "ignore", "backslashreplace", "surrogateescape"]
    # craft a long definite text with invalid bytes and split multibyte sequences
    body = b"a" * 70000 + b"\xc3" + b"b" * 70000 + b"\xe2\x82" + b"\xac" + b"z" * 5000
    payload = b"\x7a" + struct.pack(">I", len(body)) + body
    for mode in modes:
        if mode == "strict":
            try:
                loads(payload, str_errors=mode)
                check(False, f"str_errors={mode} invalid raises UnicodeDecodeError cause")
            except CBORDecodeError as e:
                check(isinstance(e.__cause__, UnicodeDecodeError),
                      f"str_errors=strict wraps UnicodeDecodeError (cause={type(e.__cause__)})")
        else:
            got = loads(payload, str_errors=mode)
            expected = body.decode("utf-8", mode)
            check(got == expected, f"long definite text str_errors={mode} matches bytes.decode")
    # indefinite text with per-chunk invalid bytes, all modes
    for mode in modes:
        chunks = [b"hello", b"\xffworld", b"\xc3", b"\xa9tail"]  # split sequence across chunks
        out = bytearray(b"\x7f")
        for c in chunks:
            out += bytes([0x78, len(c)]) + c
        out.append(0xff)
        if mode == "strict":
            try:
                loads(bytes(out), str_errors=mode)
                check(False, f"indef strict raises")
            except CBORDecodeError as e:
                check(isinstance(e.__cause__, UnicodeDecodeError), "indef strict cause UnicodeDecodeError")
        else:
            got = loads(bytes(out), str_errors=mode)
            # whole-stream decode with the handler (our chosen semantics)
            expected = b"".join(chunks).decode("utf-8", mode)
            check(got == expected, f"indef text str_errors={mode} matches whole-stream decode")
    # valid unicode across 64KiB boundaries (issue #264 style) at scale
    n = 200000
    body = ("a" * 100000 + "€" + "b" * 100000).encode()
    payload = b"\x7a" + struct.pack(">I", len(body)) + body
    r = loads(payload)
    check(r == ("a" * 100000 + "€" + "b" * 100000), "long split multibyte text correct")

    print()
    if failures:
        print(f"{len(failures)} FAILURES")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("ALL ACCEPTANCE CHECKS PASSED")


if __name__ == "__main__":
    main()
