"""Unpack ternary weight matrices of microsoft/bitnet-b1.58-2B-4T (model.safetensors, MIT licence) to raw int8.

The file stores each BitLinear weight [N, K] as uint8 [N/4, K], two bits per entry (0, 1, 2 = -1, 0, +1): bit
field i of the byte at packed row r is the entry of row i * N/4 + r (the layout of transformers'
unpack_weights for BitNet).  A field value of 3 would mean the layout is misread; the script asserts none.

  python -I bitnet_unpack.py MODEL.safetensors OUT_DIR LAYER[,LAYER...]
writes OUT_DIR/L<layer>_<name>_<N>x<K>.i8 (row-major int8) and prints the zero and sign fractions.
Read the file with -I: it is downloaded data."""
import json
import struct
import sys

import numpy as np


def main():
    path, out, layers = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(",")]
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        base = 8 + n
        print("# file N K zero_fraction plus_fraction minus_fraction weight_scale")
        for L in layers:
            for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                t = head[f"model.layers.{L}.{name}.weight"]
                assert t["dtype"] == "U8"
                a, b = t["data_offsets"]
                f.seek(base + a)
                p = np.frombuffer(f.read(b - a), dtype=np.uint8).reshape(t["shape"])
                R, K = p.shape
                w = np.empty((4 * R, K), dtype=np.int8)
                for i in range(4):
                    fld = (p >> (2 * i)) & 3
                    assert fld.max() <= 2, "field value 3: wrong layout"
                    w[i * R:(i + 1) * R] = fld.astype(np.int8) - 1
                s = head[f"model.layers.{L}.{name}.weight_scale"]
                a, b = s["data_offsets"]
                f.seek(base + a)
                raw = np.frombuffer(f.read(b - a), dtype=np.uint16).astype(np.uint32) << 16   # BF16 -> FP32 bits
                scale = float(raw.view(np.float32)[0])
                fn = f"{out}/L{L}_{name.split('.')[1]}_{4 * R}x{K}.i8"
                w.tofile(fn)
                print(f"{fn} {4 * R} {K} {(w == 0).mean():.4f} {(w == 1).mean():.4f} {(w == -1).mean():.4f} "
                      f"{scale:.4f}", flush=True)


if __name__ == "__main__":
    main()
