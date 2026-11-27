# Deviations from LeCun et al. 1998

Paper: Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, "Gradient-Based Learning Applied to Document
Recognition", Proc. IEEE, Nov. 1998. PDF: `paper_dl/lecun-01a.pdf`, downloaded from
http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf. Its sha256 is
`948f557fd56bcd276ca7b74feaab1b18108319c13f9818083bebd3bfe2fd7bf4`. The page numbers below are the
paper's printed page numbers, which are the same as the PDF page numbers. The body text can't be
extracted from the PDF because it uses Type-3 fonts, so I made a tesseract OCR copy in
`paper_ocr/p-NN.txt`. Each quote below was checked against the rendered page in `paper_img/`.

## What is faithful (for reference)

| Item | Paper | Here |
|---|---|---|
| Input | 32x32, background -0.1, foreground 1.175 (Sec. II-B, p.7) | `lenet5.preprocess` |
| C1, S2, C3, S4, C5, F6 | Sec. II-B, p.7-8 | `lenet5.LeNet5`. There are 60,000 free parameters, the sum of the paper's per-layer counts 156+12+1516+32+48120+10164 (asserted in `train.py`). |
| S2/S4 | sum of 2x2 inputs × trainable coefficient + trainable bias, then sigmoid | same |
| C3 connections | Table I (p.8) | `C3_TABLE`, checked against the rendered Table I |
| Squashing function | f(a)=A tanh(Sa), A=1.7159, S=2/3 (Eq. 6, Appendix A) | same |
| RBF output | Eq. 7, fixed ±1 prototypes drawn as 7x12 bitmaps (Fig. 3) | **original bitmaps**: `tools/extract_rbf.py` decodes the inline 7x12 images (Flate + PNG predictor) of Fig. 3 straight from the PDF content stream. The result is in `rbf_prototypes.txt`, with dark = +1 and light = -1. |
| Init | uniform ±2.4/F_i, F_i = fan-in (Appendix A, p.41) | same. F_i for C3 depends on how many S2 maps the C3 map takes input from (75, 100 or 150). |
| Optimizer | Stochastic Diagonal Levenberg-Marquardt, one update per pattern, eps_k = η/(μ+h_kk), Gauss-Newton h_kk re-estimated on 500 patterns before each pass, μ = 0.02, constant random presentation order (Appendix C, Sec. III-B) | same; see `LeNet5.hessian_diag` and `train.py` |
| Passes | 20 | 20 |
| Augmentation | none for the 0.95% result | none |

## 1. Loss: Eq. 8 (MSE) rather than Eq. 9 (MAP)

The loss is E^p = y_{D^p}, the RBF output for the correct class (Eq. 8). The MAP term of Eq. 9,
`log(e^-j + Σ_i e^-y_i)`, is not used, for two reasons:
- The paper never gives a value for the constant j.
- Sec. III-B doesn't say which of the two criteria produced the 0.95% result.

Eq. 9 is presented mainly as a way to stop the RBF centres collapsing when they are *learned*
(Sec. II-C, p.9): "This collapsing phenomenon does not occur if the RBF weights are not allowed to
adapt." Here the RBF weights stay fixed, so Eq. 8 has no collapsing solution.

## 2. Learning-rate schedule: the paper's η values × 0.1

**Paper (Sec. III-B, p.10):** "0.0005 for the first two passes, 0.0002 for the next three, 0.0001 for
the next three, 0.00005 for the next 4, and 0.00001 thereafter."

**Used here:** the same five-step shape, with every value × 0.1. That gives 0.00005, 0.00002,
0.00001, 0.000005, then 0.000001. The per-pass values are in `logs/train_log.csv` (column `eta`)
and `logs/final_metrics.json` (`eta_schedule`).

**Why.** With the paper's η = 0.0005, per-pattern SDLM diverges straight away.
`diagnostics/eta_probe_output.txt` shows this. These are short eager runs of 3,000 patterns with
the same seed and init, and they are diagnostics, not results:

| η | mean loss on patterns 1-1000 | 1001-2000 | 2001-3000 | running error on 2001-3000 |
|---|---|---|---|---|
| 0.0005 (paper) | 219.4 | 213.2 | 211.2 | 91.0% |
| 0.00005 (× 0.1) | 44.6 | 25.4 | 20.2 | 15.8% |

The loss starts at about 84. Under η = 0.0005 it rises to about 220 and stays there, because the
F6 outputs saturate at the wrong targets.

**Step sizes compared with the paper's.** The paper says (p.10): "The resulting effective learning
rates during the first pass varied between approximately 7 × 10^-5 and 0.016 over the set of
parameters." With η = 0.0005, mine range from 1.90e-4 to 2.50e-2, as `diagnostics/check_h_output.txt`
shows. The largest value is η/μ, because h_kk ≈ 0 for every C1, S2 and C3 parameter, most S4
parameters, and some C5/F6 weights. 24% of parameters have h < 1e-3. In the real run with the
× 0.1 schedule, the first-pass range was 1.896e-5 to 2.500e-3 (`logs/train_log.csv`, row 1).

**Effect on the result.** Training error after 20 passes is 0.87%, against the paper's 0.35% after
19, and test error is 1.84%, against 0.95%. Under the smaller steps the network underfits. This is
the most likely cause of the gap, but with only one run it hasn't been tested.

**Checks for a bug in h_kk.** All four are in `diagnostics/check_h.py`, and the output is in
`diagnostics/check_h_output.txt`:
1. *Shared weights are summed over connections (Eq. 23).* A separate float64 version builds every
   connection explicitly with `unfold`/`fold` and explicit 2x2 subsampling loops, sums over the
   connections that share each weight, and is compared with `LeNet5.hessian_diag`. The largest
   relative difference over all 12 parameter tensors is 6.3e-15.
2. *Gauss-Newton recursion (Eq. 27).* ∂²E/∂a² = f'(a)² Σ w² ∂²E/∂x², with no f'' term. The loss
   is Eq. 8 as printed, with no ½, so ∂²E/∂x_j² = 2 at F6. That gives h = f'(0)²·2 = 2.617 for the
   F6 biases at init, which is the largest h in the network.
3. *The 500-pattern estimate is a mean, not a sum (Eq. 24).* Both versions divide by 500.
4. *Why h ≈ 0 for the lower layers.* This comes from the Appendix-A initialisation. The
   recursion multiplies by w² at every layer. C5 weights are at most 2.4/400 = 0.006, so
   w² ≤ 3.6e-5, and F6 weights are at most 0.02. As a result h drops from about 4e-2 at C5 to
   about 1e-3 at S4 and about 1e-5 to 1e-6 at C1/S2. Those values are far below μ = 0.02, so
   those parameters get the largest step, η/μ.

Both implementations agree, so I found no bug. My h values are smaller than the paper's implied
values (h_min ≈ η/0.016 − μ ≈ 0.011) by a factor that differs from layer to layer, so no single
constant in the h or loss convention reconciles them. I couldn't find what in the original
implementation produces the larger values. Scaling η by 0.1 was the fallback the PM approved in
thread 1. It's the only change to the optimizer; μ, the 500-pattern re-estimate and the schedule's
shape are as in the paper.

## 3. Engineering details that don't change the maths

- **CUDA graphs.** The per-pattern update (batch size 1) is captured once as a CUDA graph and
  replayed 60,000 times per pass. Before training, `train.py` runs 200 eager steps and 200 replayed
  steps from the same starting weights and asserts that the parameters match. The run printed the
  difference in `logs/run_stdout.txt`.
- **Precision.** float32, with TF32 disabled and deterministic cuDNN/cuBLAS.
- **Order of patterns.** One fixed random permutation is used for every pass ("constant random
  order", Appendix C). Each pass's 500 Hessian patterns are a fresh seeded random subset.
- **Biases.** Biases are initialised with the same ±2.4/F_i rule as the weights. Appendix A only
  says "the weights".
- **Train error.** `train_error_pct` is measured on all 60,000 training images after each pass.
  The running error during the pass is logged separately.
- **Classification.** The predicted class is the RBF unit with the smallest output.
- **Dataset.** The paper's MNIST is the released dataset. This run uses the torchvision copy, whose
  checksums are in `logs/data_checksums.txt`.
