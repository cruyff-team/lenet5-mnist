"""LeNet-5 as described in LeCun, Bottou, Bengio, Haffner (1998),
"Gradient-Based Learning Applied to Document Recognition", Section II-B,
plus the Gauss-Newton diagonal Hessian estimate of Appendix C (Eq. 25, 27)
used by the Stochastic Diagonal Levenberg-Marquardt (SDLM) update.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.grad import conv2d_weight, conv2d_input

A, S = 1.7159, 2.0 / 3.0          # Eq. 6 and Appendix A: f(a) = A tanh(S a)
BG, FG = -0.1, 1.175              # Section III-A / II-B input levels

# Table I: column j (C3 map) lists the S2 maps it takes input from.
C3_TABLE = [
    [0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5], [0, 4, 5], [0, 1, 5],
    [0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [0, 3, 4, 5], [0, 1, 4, 5], [0, 1, 2, 5],
    [0, 1, 3, 4], [1, 2, 4, 5], [0, 2, 3, 5],
    [0, 1, 2, 3, 4, 5],
]

PROTO_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rbf_prototypes.txt")


def f(a):
    return A * torch.tanh(S * a)


def fprime(a):
    t = torch.tanh(S * a)
    return A * S * (1 - t * t)


def load_prototypes(path=PROTO_FILE):
    """10x84 matrix of +1/-1 from rbf_prototypes.txt (extracted from Fig. 3)."""
    lines = [l.rstrip("\n") for l in open(path)]
    protos = []
    for d in range(10):
        i = lines.index(next(l for l in lines if l.startswith(f"digit {d} ")))
        bm = lines[i + 1:i + 13]
        assert len(bm) == 12 and all(len(r) == 7 for r in bm)
        protos.append([1.0 if c == "#" else -1.0 for r in bm for c in r])
    return torch.tensor(protos)


def preprocess(u8):
    """uint8 MNIST (N,28,28) -> (N,1,32,32): ink 255 -> 1.175, background 0 -> -0.1, pad with background."""
    x = u8.float().div(255.0) * (FG - BG) + BG
    return F.pad(x, (2, 2, 2, 2), value=BG).unsqueeze(1)


def sum2x2(z):
    return F.avg_pool2d(z, 2) * 4.0


def up2(h):
    return h.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)


class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()
        P = lambda *s: nn.Parameter(torch.empty(*s))
        self.c1_w, self.c1_b = P(6, 1, 5, 5), P(6)
        self.s2_c, self.s2_b = P(6), P(6)
        self.c3_w, self.c3_b = P(16, 6, 5, 5), P(16)
        self.s4_c, self.s4_b = P(16), P(16)
        self.c5_w, self.c5_b = P(120, 16, 5, 5), P(120)
        self.f6_w, self.f6_b = P(84, 120), P(84)
        mask = torch.zeros(16, 6, 1, 1)
        for j, ins in enumerate(C3_TABLE):
            mask[j, ins] = 1.0
        self.register_buffer("c3_mask", mask)
        self.register_buffer("rbf", load_prototypes())   # fixed, not trained

    @torch.no_grad()
    def init_weights(self, gen):
        """Appendix A: uniform in [-2.4/F_i, 2.4/F_i], F_i = fan-in of the receiving unit."""
        def u(t, fanin):
            t.copy_((torch.rand(t.shape, generator=gen) * 2 - 1) * 2.4 / fanin)
        u(self.c1_w, 25); u(self.c1_b, 25)
        u(self.s2_c, 4); u(self.s2_b, 4)
        fan3 = torch.tensor([25.0 * len(ins) for ins in C3_TABLE])
        self.c3_w.copy_((torch.rand(self.c3_w.shape, generator=gen) * 2 - 1) * (2.4 / fan3).view(16, 1, 1, 1))
        self.c3_w.mul_(self.c3_mask)
        self.c3_b.copy_((torch.rand(16, generator=gen) * 2 - 1) * 2.4 / fan3)
        u(self.s4_c, 4); u(self.s4_b, 4)
        u(self.c5_w, 400); u(self.c5_b, 400)
        u(self.f6_w, 120); u(self.f6_b, 120)

    def n_free_params(self):
        n = sum(p.numel() for p in self.parameters())
        return n - int((self.c3_mask == 0).sum()) * 25   # masked C3 weights are not parameters

    def forward(self, x, keep=False):
        a1 = F.conv2d(x, self.c1_w, self.c1_b); z1 = f(a1)                      # C1 6@28x28
        p1 = sum2x2(z1)
        a2 = p1 * self.s2_c.view(1, -1, 1, 1) + self.s2_b.view(1, -1, 1, 1); z2 = f(a2)   # S2 6@14x14
        w3 = self.c3_w * self.c3_mask
        a3 = F.conv2d(z2, w3, self.c3_b); z3 = f(a3)                             # C3 16@10x10
        p3 = sum2x2(z3)
        a4 = p3 * self.s4_c.view(1, -1, 1, 1) + self.s4_b.view(1, -1, 1, 1); z4 = f(a4)   # S4 16@5x5
        a5 = F.conv2d(z4, self.c5_w, self.c5_b); z5 = f(a5).flatten(1)          # C5 120
        a6 = z5 @ self.f6_w.t() + self.f6_b; z6 = f(a6)                          # F6 84
        y = ((z6.unsqueeze(1) - self.rbf.unsqueeze(0)) ** 2).sum(-1)             # Eq. 7, RBF 10
        if keep:
            return y, dict(x=x, a1=a1, p1=p1, a2=a2, z2=z2, w3=w3, a3=a3, p3=p3, a4=a4, z4=z4,
                           a5=a5, z5=z5, a6=a6)
        return y

    @torch.no_grad()
    def hessian_diag(self, x):
        """Gauss-Newton diagonal second derivatives h_kk (Appendix C, Eqs. 23-25, 27),
        averaged over the patterns in x, for the per-pattern loss E^p = y_{D^p} (Eq. 8).
        d2E/dz6_j^2 = 2 for every F6 unit regardless of the class, so no labels are needed."""
        _, c = self.forward(x, keep=True)
        B = x.shape[0]
        g2 = lambda a: fprime(a) ** 2
        H = {}
        h_a6 = g2(c["a6"]) * 2.0                                   # (B,84)
        H["f6_w"] = h_a6.t() @ c["z5"] ** 2
        H["f6_b"] = h_a6.sum(0)
        h_z5 = h_a6 @ self.f6_w ** 2                               # (B,120)
        h_a5 = (g2(c["a5"].flatten(1)) * h_z5).view(B, 120, 1, 1)
        H["c5_w"] = conv2d_weight(c["z4"] ** 2, self.c5_w.shape, h_a5)
        H["c5_b"] = h_a5.sum((0, 2, 3))
        h_z4 = conv2d_input(c["z4"].shape, self.c5_w ** 2, h_a5)
        h_a4 = g2(c["a4"]) * h_z4
        H["s4_c"] = (c["p3"] ** 2 * h_a4).sum((0, 2, 3))
        H["s4_b"] = h_a4.sum((0, 2, 3))
        h_z3 = up2(h_a4) * (self.s4_c ** 2).view(1, -1, 1, 1)
        h_a3 = g2(c["a3"]) * h_z3
        H["c3_w"] = conv2d_weight(c["z2"] ** 2, self.c3_w.shape, h_a3) * self.c3_mask
        H["c3_b"] = h_a3.sum((0, 2, 3))
        h_z2 = conv2d_input(c["z2"].shape, c["w3"] ** 2, h_a3)
        h_a2 = g2(c["a2"]) * h_z2
        H["s2_c"] = (c["p1"] ** 2 * h_a2).sum((0, 2, 3))
        H["s2_b"] = h_a2.sum((0, 2, 3))
        h_z1 = up2(h_a2) * (self.s2_c ** 2).view(1, -1, 1, 1)
        h_a1 = g2(c["a1"]) * h_z1
        H["c1_w"] = conv2d_weight(c["x"] ** 2, self.c1_w.shape, h_a1)
        H["c1_b"] = h_a1.sum((0, 2, 3))
        return {k: v / B for k, v in H.items()}


def load_mnist(root, train):
    import torchvision
    ds = torchvision.datasets.MNIST(root, train=train, download=True)
    return ds.data, ds.targets


@torch.no_grad()
def evaluate(model, X, Y, bs=10000):
    """Returns (mean loss y_D, number misclassified). Decision = argmin RBF output."""
    loss, wrong = 0.0, 0
    for i in range(0, len(X), bs):
        y = model(X[i:i + bs])
        t = Y[i:i + bs]
        loss += y.gather(1, t[:, None]).sum().item()
        wrong += (y.argmin(1) != t).sum().item()
    return loss / len(X), wrong
