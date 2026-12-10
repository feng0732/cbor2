#!/usr/bin/env python3
"""Memory probe: huge declared length + tiny actual content must not make the
decoder allocate more than ~16 MiB of additional peak memory.

Run as a fresh subprocess; prints VmHWM (kB) and ru_maxrss (kB).
Set PROBE_SKIP_DECODE=1 to measure the baseline (import + payload build only).
"""
import os
import resource
import struct
import sys

sys.path.insert(0, "/srv/fb2/feng0732/0629-cbor2-3-0791c266/python")

import cbor2  # noqa: E402

decl = int(sys.argv[1])
body_len = int(sys.argv[2])
major = int(sys.argv[3])  # 2 = bytes (0x5b), 3 = text (0x7b)

prefix = 0x5B if major == 2 else 0x7B
payload = bytes([prefix]) + struct.pack(">Q", decl) + (b"\x41" * body_len)

if os.environ.get("PROBE_SKIP_DECODE") != "1":
    try:
        cbor2.loads(payload)
        print("UNEXPECTED_OK")
    except BaseException as e:  # noqa: BLE001
        print(f"RAISED {type(e).__name__}: {str(e)[:80]}")

hwm = 0
try:
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            hwm = int(line.split()[1])
except OSError:
    pass
rss_max = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # kB on Linux
print(f"VmHWM_kB={hwm} ru_maxrss_kB={rss_max}")
