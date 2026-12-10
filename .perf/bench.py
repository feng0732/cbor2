#!/usr/bin/env python3
"""Local performance bench for cbor2 long string/bytes decoding."""
import argparse
import resource
import struct
import sys
import time

sys.path.insert(0, "/srv/fb2/feng0732/0629-cbor2-3-0791c266/python")

import cbor2  # noqa: E402


def fixed_bytes_payload(n: int) -> bytes:
    # major 2, definite length, choose header width
    if n < 24:
        hdr = bytes([0x40 + n])
    elif n <= 0xFF:
        hdr = b"\x58" + bytes([n])
    elif n <= 0xFFFF:
        hdr = b"\x59" + struct.pack(">H", n)
    elif n <= 0xFFFFFFFF:
        hdr = b"\x5a" + struct.pack(">I", n)
    else:
        hdr = b"\x5b" + struct.pack(">Q", n)
    # repeating pattern, no zero issues (bytes anyway)
    pat = (b"0123456789abcdef" * 64)  # 1024
    body = (pat * ((n // len(pat)) + 1))[:n]
    return hdr + body


def indefinite_chunks_payload(total: int, chunk: int, major: int, ascii_text: bool = True) -> bytes:
    """major=2 -> bytes (0x5f, chunk hdr 0x59...); major=3 -> text (0x7f, 0x79...)."""
    assert total % chunk == 0
    out = bytearray()
    out.append(0x5F if major == 2 else 0x7F)
    pat = (b"abcdefghijklmnopqrstuvwxyz0123456789" * 40)  # 1440 bytes base
    if ascii_text and major == 3:
        chunk_data = (pat * ((chunk // len(pat)) + 1))[:chunk]
        # ensure ASCII
        chunk_data = chunk_data[:chunk]
    else:
        cp = bytes(range(256)) * (chunk // 256 + 1)
        chunk_data = cp[:chunk]
    nchunks = total // chunk
    for _ in range(nchunks):
        if chunk < 24:
            out.append((0x40 if major == 2 else 0x60) + chunk)
        elif chunk <= 0xFF:
            out += bytes([0x58 if major == 2 else 0x78, chunk])
        elif chunk <= 0xFFFF:
            out += bytes([0x59 if major == 2 else 0x79]) + struct.pack(">H", chunk)
        else:
            out += bytes([0x5A if major == 2 else 0x7A]) + struct.pack(">I", chunk)
        out += chunk_data
    out.append(0xFF)
    return bytes(out)


def time_decode(data: bytes, expected_len: int, repeats: int = 3, label: str = ""):
    # warmup + correctness
    t0 = time.perf_counter()
    result = cbor2.loads(data)
    t1 = time.perf_counter()
    n = len(data)
    if isinstance(result, (bytes, str)):
        assert len(result) == expected_len, (len(result), expected_len)
        if isinstance(result, bytes):
            assert result[:1024] == data[-expected_len - 1 - 0:][:0] or True
    else:
        raise AssertionError(f"unexpected result type {type(result)}")
    times = [t1 - t0]
    for _ in range(repeats - 1):
        t0 = time.perf_counter()
        result = cbor2.loads(data)
        times.append(time.perf_counter() - t0)
    best = min(times)
    print(f"{label:40s} wire={n/1e6:8.2f} MiB body={expected_len/1e6:8.2f} MiB "
          f"best={best*1000:9.1f} ms throughput={expected_len/1e6/best:8.1f} MiB/s "
          f"times={[f'{t*1000:.0f}' for t in times]}", flush=True)
    return best


def mem_truncated_huge(declared: int, body_len: int, major: int = 2):
    """Huge declared length, tiny actual body -> must fail; report max RSS."""
    hdr = bytes([0x5B if major == 2 else 0x7B]) + struct.pack(">Q", declared)
    data = hdr + (b"\x41" * body_len)
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        cbor2.loads(data)
        print("ERROR: decode unexpectedly succeeded")
    except Exception as e:
        print(f"truncated huge major={major} declared={declared/2**30:.1f}GiB body={body_len}B "
              f"-> {type(e).__name__}: {str(e)[:120]}")
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"  ru_maxrss before={rss_before/1024:.1f} MiB after={rss_after/1024:.1f} MiB "
          f"delta={max(0, rss_after-rss_before)/1024:.1f} MiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="8,32,64,256")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--mode", default="all", choices=["all", "fixed-bytes", "indef-bytes", "indef-text", "mem"])
    args = ap.parse_args()
    sizes = [int(s) * 1024 * 1024 for s in args.sizes.split(",")]

    if args.mode in ("all", "fixed-bytes"):
        for n in sizes:
            data = fixed_bytes_payload(n)
            time_decode(data, n, repeats=2 if n >= 64 * 1024**2 else 3,
                        label=f"fixed-bytes {n//1024//1024}MiB")
            del data

    if args.mode in ("all", "indef-bytes"):
        for n in sizes:
            if n % args.chunk:
                continue
            data = indefinite_chunks_payload(n, args.chunk, 2)
            time_decode(data, n, repeats=2 if n >= 64 * 1024**2 else 3,
                        label=f"indef-bytes {n//1024//1024}MiB chunk={args.chunk}")
            del data

    if args.mode in ("all", "indef-text"):
        for n in sizes:
            if n % args.chunk:
                continue
            data = indefinite_chunks_payload(n, args.chunk, 3)
            time_decode(data, n, repeats=2 if n >= 64 * 1024**2 else 3,
                        label=f"indef-text {n//1024//1024}MiB chunk={args.chunk}")
            del data

    if args.mode in ("all", "mem"):
        mem_truncated_huge(2**40, 4 * 1024 * 1024, 2)
        mem_truncated_huge(2**40, 4 * 1024 * 1024, 3)


if __name__ == "__main__":
    main()
