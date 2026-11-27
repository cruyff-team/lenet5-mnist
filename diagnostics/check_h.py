"""Independent check of LeNet5.hessian_diag: explicit per-connection Gauss-Newton (Eq. 25, 27),
sum over connections sharing a weight (Eq. 23), mean over the 500 patterns (Eq. 24). Float64."""
import sys, torch, torch.nn.functional as F
sys.path.insert(0, '/work')
from lenet5 import *
torch.set_default_dtype(torch.float64)
X, Y = load_mnist('data', True); X = preprocess(X).double()
g = torch.Generator().manual_seed(1998)
m = LeNet5(); m.init_weights(g); m = m.double()
perm = torch.randperm(60000, generator=g); hidx = torch.randperm(60000, generator=g)[:500]
x = X[hidx]; B = 500
H_lib = m.hessian_diag(x)
with torch.no_grad():
    _, c = m.forward(x, keep=True)
    fp2 = lambda a: fprime(a) ** 2
    H = {}
    # F6 / RBF: E = sum_j (z6_j - w_Dj)^2 -> d2E/dz6_j^2 = 2  (Eq. 8, no 1/2)
    ha6 = fp2(c['a6']) * 2
    H['f6_w'] = torch.einsum('bi,bj->ij', ha6, c['z5'] ** 2); H['f6_b'] = ha6.sum(0)
    hz5 = torch.einsum('bi,ij->bj', ha6, m.f6_w ** 2)
    ha5 = fp2(c['a5'].flatten(1)) * hz5                                  # (B,120)
    u4 = F.unfold(c['z4'], 5)                                             # (B,400,1)
    H['c5_w'] = torch.einsum('bo,bk->ok', ha5, u4[:, :, 0] ** 2).view(120, 16, 5, 5); H['c5_b'] = ha5.sum(0)
    hz4 = torch.einsum('bo,ok->bk', ha5, m.c5_w.view(120, -1) ** 2).view(B, 16, 5, 5)
    ha4 = fp2(c['a4']) * hz4
    H['s4_c'] = torch.einsum('bmhw,bmhw->m', ha4, c['p3'] ** 2); H['s4_b'] = ha4.sum((0, 2, 3))
    hz3 = torch.zeros(B, 16, 10, 10)
    for i in range(5):
        for j in range(5):
            hz3[:, :, 2*i:2*i+2, 2*j:2*j+2] = (ha4[:, :, i, j] * m.s4_c ** 2)[:, :, None, None]
    ha3 = fp2(c['a3']) * hz3
    def conv_h(z_in, w, ha, k=5):
        """explicit connection sums for a conv layer: every (output position, kernel offset) is one connection"""
        Bn, Co, Ho, Wo = ha.shape
        U = F.unfold(z_in, k)                                             # (B, Ci*k*k, Ho*Wo)
        hw = torch.einsum('bcl,bol->oc', U ** 2, ha.flatten(2)).view(w.shape)
        hin_cols = torch.einsum('oc,bol->bcl', (w.view(Co, -1)) ** 2, ha.flatten(2))
        hin = F.fold(hin_cols, z_in.shape[2:], k)
        return hw, hin
    hw, hz2 = conv_h(c['z2'], c['w3'], ha3); H['c3_w'] = hw * m.c3_mask; H['c3_b'] = ha3.sum((0, 2, 3))
    ha2 = fp2(c['a2']) * hz2
    H['s2_c'] = torch.einsum('bmhw,bmhw->m', ha2, c['p1'] ** 2); H['s2_b'] = ha2.sum((0, 2, 3))
    hz1 = torch.zeros(B, 6, 28, 28)
    for i in range(14):
        for j in range(14):
            hz1[:, :, 2*i:2*i+2, 2*j:2*j+2] = (ha2[:, :, i, j] * m.s2_c ** 2)[:, :, None, None]
    ha1 = fp2(c['a1']) * hz1
    hw, _ = conv_h(c['x'], m.c1_w, ha1); H['c1_w'] = hw; H['c1_b'] = ha1.sum((0, 2, 3))
    H = {k: v / B for k, v in H.items()}
print(f"{'param':6s} {'rel.diff lib vs explicit':>24s} {'h min':>10s} {'h median':>10s} {'h max':>10s} {'eps max':>9s} {'eps min':>9s}")
eta, mu = 5e-4, 0.02
allh = []
for n in H:
    d = ((H[n] - H_lib[n]).abs().max() / H[n].abs().max()).item()
    v = H[n][m.c3_mask.expand_as(H[n]) > 0] if n == 'c3_w' else H[n].flatten()
    allh.append(v)
    print(f"{n:6s} {d:24.2e} {v.min():10.3e} {v.median():10.3e} {v.max():10.3e} {eta/(mu+v.min()):9.2e} {eta/(mu+v.max()):9.2e}")
a = torch.cat(allh)
print(f"ALL: h in [{a.min():.3e}, {a.max():.3e}] -> eps in [{eta/(mu+a.max()):.2e}, {eta/(mu+a.min()):.2e}]; "
      f"{(a < 1e-3).float().mean()*100:.1f}% of params have h<1e-3 (eps within 5% of eta/mu)")
