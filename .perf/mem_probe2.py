#!/usr/bin/env python3
"""Memory probe: measure peak RSS growth caused by decoding a payload whose
CBOR-declared length is huge but whose actual body is short.

Prints VmHWM immediately before the decode and after it (VmHWM is monotonic,
so the difference shows whether decode raised the process high-water mark).
"""
import gc
import struct
import sys

sys.path.insert(0, "/srv/fb2/feng0732/0629-cbor2-3-0791c266/python")

import cbor2  # noqa: E402


def vm_hwm_kb() -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return -1


decl = int(sys.argv[1])
body_len = int(sys.argv[2])
major = int(sys.argv[3])

# Build the payload with a single bytearray to avoid large temporary copies.
buf = bytearray()
buf.append(0x5B if major == 2 else 0x7B)
buf += struct.pack(">Q", decl)
buf += b"\x41" * body_len
payload = bytes(buf)
del buf
gc.collect()

hwm_before = vm_hwm_kb()
try:
    cbor2.loads(payload)
    outcome = "UNEXPECTED_OK"
except BaseException as e:  # noqa: BLE001
    outcome = f"RAISED {type(e).__name__}"
hwm_after = vm_hwm_kb()
print(f"decl={decl} body={body_len} major={major} {outcome} "
      f"HWM_before={hwm_before}kB HWM_after={hwm_after}kB "
      f"decode_peak_delta={hwm_after - hwm_before}kB")
