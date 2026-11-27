"""Train LeNet-5 on MNIST following Section III-B and Appendix C of LeCun et al. 1998:
per-pattern stochastic updates, SDLM step sizes eps_k = eta / (mu + h_kk), h_kk re-estimated
on 500 patterns before each pass, mu = 0.02, 20 passes, the paper's eta schedule.
Per-pattern steps are captured in a CUDA graph for speed (numerically the same step;
checked against eager mode by --check-steps before training)."""
import argparse, json, os, time, platform
import torch
from lenet5 import LeNet5, preprocess, load_mnist, evaluate

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=1998)
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--mu", type=float, default=0.02)
p.add_argument("--eta-scale", type=float, default=0.1,
               help="multiplier on the paper eta schedule; 1.0 = paper, 0.1 = DEVIATIONS.md item 2")
p.add_argument("--hess-samples", type=int, default=500)
p.add_argument("--check-steps", type=int, default=200)
p.add_argument("--data", default="data")
p.add_argument("--logs", default="logs")
p.add_argument("--ckpt", default="checkpoints/lenet5_final.pt")
args = p.parse_args()


def paper_eta(epoch):  # epoch is 0-based; Section III-B schedule
    return 5e-4 if epoch < 2 else 2e-4 if epoch < 5 else 1e-4 if epoch < 8 else 5e-5 if epoch < 12 else 1e-5


def eta_for(epoch):
    return paper_eta(epoch) * args.eta_scale


assert torch.cuda.is_available(), "CUDA not available - refusing to fall back to CPU"
dev = torch.device("cuda")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(args.seed)
os.makedirs(args.logs, exist_ok=True); os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)

print(f"torch {torch.__version__}  cuda {torch.version.cuda}  cudnn {torch.backends.cudnn.version()}  "
      f"gpu {torch.cuda.get_device_name(0)}  seed {args.seed}  eta_scale {args.eta_scale}", flush=True)

Xtr_u8, Ytr = load_mnist(args.data, True)
Xte_u8, Yte = load_mnist(args.data, False)
Xtr, Xte = preprocess(Xtr_u8).to(dev), preprocess(Xte_u8).to(dev)
Ytr, Yte = Ytr.to(dev), Yte.to(dev)
print(f"train {tuple(Xtr.shape)}  test {tuple(Xte.shape)}  input range [{Xtr.min().item():.3f}, {Xtr.max().item():.3f}]")

gen = torch.Generator().manual_seed(args.seed)
model = LeNet5()
model.init_weights(gen)
model = model.to(dev)
names = [n for n, _ in model.named_parameters()]
params = [p for _, p in model.named_parameters()]
print(f"free parameters: {model.n_free_params()} (paper: 156+12+1516+32+48120+10164 = 60000)")
assert model.n_free_params() == 60000

# "The patterns are presented in a constant random order" (Appendix C): one fixed permutation.
perm = torch.randperm(60000, generator=gen).to(dev)
hess_idx = [torch.randperm(60000, generator=gen)[:args.hess_samples].to(dev) for _ in range(args.epochs)]

# ---- one stochastic SDLM step on pattern perm[ptr] ----
lrs = [torch.zeros_like(p) for p in params]
ptr = torch.zeros((), dtype=torch.long, device=dev)
loss_acc = torch.zeros((), device=dev)
err_acc = torch.zeros((), dtype=torch.long, device=dev)


def step():
    i = perm.index_select(0, ptr.view(1))
    x, t = Xtr.index_select(0, i), Ytr.index_select(0, i)
    y = model(x)
    loss = y.gather(1, t[:, None]).sum()                     # E^p = y_{D^p}
    grads = torch.autograd.grad(loss, params)
    with torch.no_grad():
        torch._foreach_addcmul_(params, lrs, grads, value=-1.0)   # w_k <- w_k - eps_k dE^p/dw_k (Eq. 18)
        loss_acc.add_(loss.detach())
        err_acc.add_((y.argmin(1) != t).sum())
        ptr.add_(1)


def set_lrs(eta, h):
    with torch.no_grad():
        for n, l in zip(names, lrs):
            l.copy_(eta / (args.mu + h[n]))                    # Eq. 21
        lrs[names.index("c3_w")].mul_(model.c3_mask)


def snapshot():
    return [p.detach().clone() for p in params]


def restore(s):
    with torch.no_grad():
        for p, v in zip(params, s):
            p.copy_(v)


# ---- check graph replay == eager for a few steps, then build graph ----
init = snapshot()
set_lrs(eta_for(0), model.hessian_diag(Xtr.index_select(0, hess_idx[0])))
for _ in range(args.check_steps):
    step()
eager = snapshot()
restore(init); ptr.zero_()

side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(side):
    for _ in range(3):
        step()
torch.cuda.current_stream().wait_stream(side)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    step()
restore(init); ptr.zero_()
for _ in range(args.check_steps):
    graph.replay()
torch.cuda.synchronize()
maxdiff = max((a - b).abs().max().item() for a, b in zip(snapshot(), eager))
print(f"graph-vs-eager check after {args.check_steps} steps: max |param diff| = {maxdiff:.3e}")
assert maxdiff < 1e-5, "CUDA-graph step does not match eager step"
restore(init); ptr.zero_(); loss_acc.zero_(); err_acc.zero_()

# ---- training ----
log_path = os.path.join(args.logs, "train_log.csv")
fields = ["epoch", "eta", "eff_lr_min", "eff_lr_max", "train_loss_during_pass", "train_error_during_pass_pct",
          "train_loss", "train_error_pct", "train_misclassified", "test_loss", "test_error_pct",
          "test_misclassified", "seconds"]
log = open(log_path, "w")
log.write(",".join(fields) + "\n")


def write_row(r):
    log.write(",".join(str(r[k]) for k in fields) + "\n"); log.flush()
    print("  ".join(f"{k}={r[k]}" for k in fields), flush=True)


trl, trw = evaluate(model, Xtr, Ytr); tel, tew = evaluate(model, Xte, Yte)
write_row(dict(epoch=0, eta="", eff_lr_min="", eff_lr_max="", train_loss_during_pass="", train_error_during_pass_pct="",
               train_loss=f"{trl:.6f}", train_error_pct=f"{trw / 600:.2f}", train_misclassified=trw,
               test_loss=f"{tel:.6f}", test_error_pct=f"{tew / 100:.2f}", test_misclassified=tew, seconds=0))
t_start = time.time()
for ep in range(args.epochs):
    t0 = time.time()
    eta = eta_for(ep)
    h = model.hessian_diag(Xtr.index_select(0, hess_idx[ep]))
    set_lrs(eta, h)
    eff = torch.cat([(eta / (args.mu + h[n]))[h[n] != 0].flatten() if n == "c3_w" else (eta / (args.mu + h[n])).flatten()
                     for n in names])
    ptr.zero_(); loss_acc.zero_(); err_acc.zero_()
    for _ in range(60000):
        graph.replay()
    torch.cuda.synchronize()
    assert ptr.item() == 60000
    run_loss, run_err = loss_acc.item() / 60000, err_acc.item()
    trl, trw = evaluate(model, Xtr, Ytr); tel, tew = evaluate(model, Xte, Yte)
    write_row(dict(epoch=ep + 1, eta=eta, eff_lr_min=f"{eff.min().item():.3e}", eff_lr_max=f"{eff.max().item():.3e}",
                   train_loss_during_pass=f"{run_loss:.6f}", train_error_during_pass_pct=f"{run_err / 600:.2f}",
                   train_loss=f"{trl:.6f}", train_error_pct=f"{trw / 600:.2f}", train_misclassified=trw,
                   test_loss=f"{tel:.6f}", test_error_pct=f"{tew / 100:.2f}", test_misclassified=tew,
                   seconds=f"{time.time() - t0:.1f}"))
log.close()

torch.save({"state_dict": model.state_dict(), "seed": args.seed, "epochs": args.epochs}, args.ckpt)
metrics = {
    "test_error_pct": round(tew / 100, 2),
    "test_misclassified": tew, "test_total": 10000,
    "train_error_pct": round(trw / 600, 4), "train_misclassified": trw, "train_total": 60000,
    "seed": args.seed, "epochs": args.epochs, "mu": args.mu, "eta_scale": args.eta_scale,
    "eta_schedule": [eta_for(e) for e in range(args.epochs)], "hessian_samples": args.hess_samples,
    "optimizer": "SDLM, per-pattern updates (batch size 1)",
    "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
    "cudnn_version": torch.backends.cudnn.version(), "gpu_name": torch.cuda.get_device_name(0),
    "python": platform.python_version(), "checkpoint": args.ckpt,
    "training_seconds": round(time.time() - t_start, 1),
}
json.dump(metrics, open(os.path.join(args.logs, "final_metrics.json"), "w"), indent=2)
print(json.dumps(metrics, indent=2))
