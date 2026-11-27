"""Standalone check: recompute the MNIST test error from the saved checkpoint.
Usage: python eval.py [--ckpt checkpoints/lenet5_final.pt] [--data data]"""
import argparse, json, os
import torch
from lenet5 import LeNet5, preprocess, load_mnist, evaluate

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="checkpoints/lenet5_final.pt")
p.add_argument("--data", default="data")
p.add_argument("--metrics", default="logs/final_metrics.json")
args = p.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(args.ckpt, map_location="cpu")
model = LeNet5()
model.load_state_dict(ck["state_dict"])
model.to(dev).eval()
assert torch.equal(model.rbf.cpu(), LeNet5().rbf), "checkpoint RBF prototypes differ from rbf_prototypes.txt"

X_u8, Y = load_mnist(args.data, False)
X, Y = preprocess(X_u8).to(dev), Y.to(dev)
loss, wrong = evaluate(model, X, Y)
print(f"device: {dev}")
print(f"checkpoint: {args.ckpt} (seed {ck['seed']}, epochs {ck['epochs']})")
print(f"test images: {len(Y)}")
print(f"misclassified: {wrong}")
print(f"test error: {100.0 * wrong / len(Y):.2f}%")
print(f"mean test loss (y_D): {loss:.6f}")
if os.path.exists(args.metrics):
    m = json.load(open(args.metrics))
    ok = m["test_misclassified"] == wrong
    print(f"final_metrics.json says {m['test_misclassified']} misclassified -> {'MATCH' if ok else 'MISMATCH'}")
