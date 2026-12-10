import struct
import sys
import time

sys.path.insert(0, "/srv/fb2/feng0732/0629-cbor2-3-0791c266/python")
import cbor2

size_mib = int(sys.argv[1])
kind = sys.argv[2]  # fixed-bytes | fixed-text | indef-bytes | indef-text
warmup = int(sys.argv[3]) if len(sys.argv) > 3 else 0
n = size_mib * 1024 * 1024
base = (b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
body = (base * (n // len(base) + 1))[:n]

if kind == "fixed-bytes":
    data = b"\x5a" + struct.pack(">I", n) + body
elif kind == "fixed-text":
    data = b"\x7a" + struct.pack(">I", n) + body
elif kind in ("indef-bytes", "indef-text"):
    major_byte = 0x5F if kind == "indef-bytes" else 0x7F
    chunk = 1024
    block = body[:chunk]
    out = bytearray([major_byte])
    for _ in range(n // chunk):
        out += bytes([0x59 if kind == "indef-bytes" else 0x79]) + struct.pack(">H", chunk) + block
    out.append(0xFF)
    data = bytes(out)

for _ in range(warmup):
    cbor2.loads(data)

# Report individual run times (ms) for `runs` decodes in this process
runs = int(sys.argv[4]) if len(sys.argv) > 4 else 1
ts = []
for _ in range(runs):
    t0 = time.perf_counter_ns()
    r = cbor2.loads(data)
    ts.append((time.perf_counter_ns() - t0) / 1e6)
print(f"{kind} {size_mib}MiB warmup={warmup} runs={runs} ms={[round(t,2) for t in ts]}")
