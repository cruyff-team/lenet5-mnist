"""Reviewer's independent evaluator: does NOT import lenet5.py or torchvision.
Reads raw MNIST IDX files, rebuilds the LeNet-5 forward pass in float64 NumPy from the
checkpoint's tensors, and counts argmin-RBF errors. Usage: python -I indep_eval.py CKPT RAWDIR"""
import sys, struct, numpy as np, torch
from numpy.lib.stride_tricks import sliding_window_view as swv

ckpt, raw = sys.argv[1], sys.argv[2]
sd = {k: v.double().numpy() for k, v in torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"].items()}
print("tensors:", {k: v.shape for k, v in sd.items()})

def idx(path):
    b = open(path, "rb").read()
    magic, = struct.unpack(">I", b[:4]); nd = magic & 0xFF
    dims = struct.unpack(">" + "I" * nd, b[4:4 + 4 * nd])
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(dims)

f = lambda a: 1.7159 * np.tanh(a * 2.0 / 3.0)
def conv(x, w, b):                      # valid cross-correlation, x (N,C,H,W), w (O,C,5,5)
    p = swv(x, (5, 5), axis=(2, 3))     # N,C,H',W',5,5
    return np.einsum("nchwij,ocij->nohw", p, w, optimize=True) + b[None, :, None, None]
def sub(z, c, b):                       # S layer: sum of 2x2, times coefficient, plus bias
    N, C, H, W = z.shape
    s = z.reshape(N, C, H // 2, 2, W // 2, 2).sum((3, 5))
    return s * c[None, :, None, None] + b[None, :, None, None]

w3 = sd["c3_w"] * sd["c3_mask"]
print("C3 weights outside Table I mask that are nonzero:", int(((sd["c3_w"] != 0) & (sd["c3_mask"] == 0)).sum()))
def forward(u8):
    x = u8.astype(np.float64) / 255.0 * (1.175 + 0.1) - 0.1
    x = np.pad(x, ((0, 0), (2, 2), (2, 2)), constant_values=-0.1)[:, None]
    z = f(conv(x, sd["c1_w"], sd["c1_b"]))
    z = f(sub(z, sd["s2_c"], sd["s2_b"]))
    z = f(conv(z, w3, sd["c3_b"]))
    z = f(sub(z, sd["s4_c"], sd["s4_b"]))
    z = f(conv(z, sd["c5_w"], sd["c5_b"])).reshape(len(u8), 120)
    z = f(z @ sd["f6_w"].T + sd["f6_b"])
    return ((z[:, None, :] - sd["rbf"][None]) ** 2).sum(-1)

for name, im, lb in [("test", "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"),
                     ("train", "train-images-idx3-ubyte", "train-labels-idx1-ubyte")]:
    X, Y = idx(f"{raw}/{im}"), idx(f"{raw}/{lb}").astype(np.int64)
    wrong, loss = 0, 0.0
    for i in range(0, len(X), 2000):
        y = forward(X[i:i + 2000]); t = Y[i:i + 2000]
        wrong += int((y.argmin(1) != t).sum()); loss += y[np.arange(len(t)), t].sum()
    print(f"{name}: n={len(X)} misclassified={wrong} error={100 * wrong / len(X):.2f}% mean_yD={loss / len(X):.6f}")
