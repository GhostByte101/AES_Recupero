"""Day-1 sanity check. Run on each desync file:
    python check_data.py --file data/ASCAD.h5
Verifies shapes, the label definition, the key byte, and prints a file checksum
(compare checksums across laptops so everyone has identical data)."""
import argparse, hashlib
import numpy as np
from utils import load_ascad, SBOX

p = argparse.ArgumentParser()
p.add_argument("--file", required=True)
a = p.parse_args()

h = hashlib.sha256()
with open(a.file, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 22), b""):
        h.update(chunk)
print("sha256:", h.hexdigest())

d = load_ascad(a.file)
for k in ("X_train", "X_val", "X_att"):
    print(f"{k}: {d[k].shape}")
assert d["X_train"].shape == (45000, 700) and d["X_val"].shape == (5000, 700)
assert d["X_att"].shape == (10000, 700)

key = d["key_byte"]
print(f"true key byte 2 = {key} ({hex(key)})  (ASCAD fixed key byte 2 should be 0xe0 = 224)")
for name in ("train", "val", "att"):
    pred = SBOX[d[f"pt_{name}"] ^ key]
    ok = np.array_equal(pred, d[f"y_{name}"])
    print(f"label == SBOX[pt ^ key] on {name}: {ok}")
    assert ok, "label definition mismatch -> wrong byte index or key"
print("DATA CHECK PASSED")
