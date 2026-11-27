"""Short diagnostic (not a result): eager per-pattern SDLM for 3000 patterns at a given eta; prints h stats
and running loss / error every 1000 patterns. Usage: python diagnostics/dbg.py ETA"""
import torch,sys
sys.path.insert(0,'/work')
from lenet5 import *
dev='cuda'
X,Y=load_mnist('data',True); X=preprocess(X).to(dev); Y=Y.to(dev)
g=torch.Generator().manual_seed(1998)
m=LeNet5(); m.init_weights(g); m=m.to(dev)
names=[n for n,_ in m.named_parameters()]; ps=list(m.parameters())
h=m.hessian_diag(X[:500])
for n in names: print(n, f"h min {h[n].min().item():.3e} max {h[n].max().item():.3e} mean {h[n].mean().item():.3e}")
eta=float(sys.argv[1])
lrs=[eta/(0.02+h[n]) for n in names]
perm=torch.randperm(60000,generator=g)
acc=0;err=0
for k in range(3000):
    i=perm[k]; y=m(X[i:i+1]); l=y[0,Y[i]]
    gr=torch.autograd.grad(l,ps)
    with torch.no_grad():
        for p,lr,gg in zip(ps,lrs,gr): p.sub_(lr*gg)
    acc+=l.item(); err+=int(y.argmin().item()!=Y[i].item())
    if (k+1)%1000==0: print(k+1, acc/1000, err/10); acc=0; err=0
