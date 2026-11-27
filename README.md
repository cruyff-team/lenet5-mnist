# LeNet-5 on MNIST: reproduction of LeCun et al. 1998

Paper: Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, "Gradient-Based Learning Applied to Document
Recognition", *Proc. IEEE*, Nov. 1998. The PDF I used is `paper_dl/lecun-01a.pdf`, with sha256
`948f557f…2fd7bf4` (full hash in `DEVIATIONS.md`).

## Result (one run, seed 1998, 20 passes, no distortions)

| | Test error | Misclassified / 10,000 | Train error after the last pass |
|---|---|---|---|
| **This run** | **1.84 %** | **184** | 0.87 % (after pass 20) |
| Paper | 0.95 % | (not given for this run) | 0.35 % (after 19 passes) |

**Paper source:** Section III-B "Results", p.10, right column:

> "The resulting effective learning rates during the first pass varied between approximately
> 7 × 10^-5 and 0.016 over the set of parameters. The test error rate stabilizes after around 10
> passes through the training set at 0.95%. The error rate on the training set reaches 0.35% after
> 19 passes."

The same figure appears on p.11 as "(from 0.95% without deformation)", and LeNet-5 is drawn at
0.95 in the bar chart of Fig. 9 (p.12).

**This run doesn't reproduce 0.95%. It got 1.84%, about twice the paper's error.** The likely
reason is deviation 2 in `DEVIATIONS.md`: with the paper's learning-rate schedule, training diverged
in this implementation, so the whole schedule was scaled down by 10.
- Training error ends at 0.87%, against the paper's 0.35%, so the network underfits rather than
  overfits.
- Test error stops improving at about 1.85% from pass 10 on.

This is one run, so I didn't test that explanation further; no extra runs were done. Every number
in this section comes from `logs/final_metrics.json` and `logs/train_log.csv`. `eval.py` recomputes
184 from the checkpoint (`logs/eval_stdout.txt`).

## How to run

Requirements: Docker with the NVIDIA runtime and a GPU. On Windows, use Git Bash.

```bash
cd lenet5
bash run.sh
```

`run.sh` runs the whole pipeline. Everything it prints goes to `logs/run_stdout.txt`.
1. Builds the image `lenet5-lecun98:1` from `Dockerfile`, based on `pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime`.
2. Runs `nvidia-smi` and a torch CUDA check inside the container and writes `logs/gpu_check.txt`. It stops if CUDA isn't available; there is no CPU fallback.
3. Downloads MNIST with torchvision into `data/` and writes `logs/data_checksums.txt` (sha256 and md5).
4. Runs `python train.py --seed 1998 --eta-scale 0.1`, which writes `logs/train_log.csv`, `logs/final_metrics.json` and `checkpoints/lenet5_final.pt`.
5. Runs `python eval.py`, which recomputes the test error from the checkpoint alone and compares it with `final_metrics.json`. The output goes to `logs/eval_stdout.txt`.

To re-check only the test error from the checkpoint:

```bash
MSYS_NO_PATHCONV=1 docker run --rm --gpus all -v "$(pwd -W):/work" -w /work lenet5-lecun98:1 python eval.py
```

## Files

| File | What it is |
|---|---|
| `lenet5.py` | Model (Sec. II-B), input preprocessing, Gauss-Newton diagonal Hessian (Appendix C) |
| `train.py` | SDLM training with one update per pattern, logging, checkpoint and metrics |
| `eval.py` | Standalone test-error check from the checkpoint |
| `rbf_prototypes.txt` | The 10 original 7x12 RBF bitmaps, decoded from Fig. 3 of the PDF by `tools/extract_rbf.py` |
| `DEVIATIONS.md` | Every place this run departs from the paper, and why |
| `diagnostics/` | Independent check of the h_kk code, the 3,000-pattern η probes that justify deviation 2, and their outputs |
| `logs/train_log.csv` | One row per pass: η, smallest/largest effective step, train loss/error during the pass, train loss/error/count after the pass (all 60k), test loss/error/count, seconds. Row 0 is the untrained network. |
| `logs/final_metrics.json` | Final test error (%), misclassified count, seed, epochs, η schedule, torch/CUDA/cuDNN versions, GPU name |
| `logs/gpu_check.txt`, `logs/data_checksums.txt`, `logs/run_stdout.txt`, `logs/eval_stdout.txt` | Evidence from the run |
| `checkpoints/lenet5_final.pt` | Final weights, sha256 `bba28965bf94806bdf18455c60a2eb763de81e7c6fda18474a90ad497bf3000d` |
| `paper_dl/`, `paper_ocr/`, `paper_img/` | The paper PDF, OCR text of every page (page numbers are the paper's), and rendered pages 7-10 used to check quotes |

## Details of the run

- Software: torch 2.9.1+cu126, CUDA 12.6, cuDNN 9.10.2, Python 3.11.14.
- GPU: NVIDIA GeForce RTX 3080 Laptop GPU. The run used float32 with deterministic cuDNN/cuBLAS.
- Training took 574 s, about 19-43 s per pass of 60,000 single-pattern updates.
- Before training, the CUDA-graph training step was checked against eager mode: after 200 steps the largest parameter difference was 0.
