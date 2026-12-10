import sys

sys.path.insert(0, "/srv/fb2/feng0732/0629-cbor2-3-0791c266/python")
from io import BytesIO

from cbor2 import CBORDecoder

total = 1 << 20
out = bytearray(b"\x5f")
for _ in range(total // 1024):
    out += b"\x59\x04\x00" + b"x" * 1024
out += b"\xff" + b"\x2a"
data = bytes(out)
print("stream len", len(data), "tail", data[-4:].hex())
dec = CBORDecoder(BytesIO(data))
r1 = dec.decode()
print("r1 len", len(r1), "all x?", r1 == b"x" * total)
r2 = dec.decode()
print("r2 =", repr(r2), type(r2))
