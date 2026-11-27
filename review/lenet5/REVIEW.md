# Review of lenet5/ test error (reviewer, 2026-11-26)

| Number | Claimed | Measured | Command | Log |
|---|---|---|---|---|
| Test errors | 184/10000 (1.84%) | 184/10000 (1.84%) | `docker run --gpus all ... lenet5-lecun98:1 python eval.py` (project eval, GPU, read-only mount) | `eval_rerun_stdout.txt` |
| Test errors (independent) | 184 | 184 | `python -I indep_eval.py <ckpt> <raw>` (float64 NumPy, raw IDX, no project code) | `indep_eval_stdout.txt` |
| Train errors after pass 20 | 524/60000 (0.87%) | 524/60000 (0.87%) | same independent script | `indep_eval_stdout.txt` |
| Final test mean y_D | 2.181152 (train_log.csv) | 2.181152 (float64) | same | `indep_eval_stdout.txt` |
| Data files | logs/data_checksums.txt | sha256 identical | `sha256sum` | `hashes_now.txt` |
| Paper 0.95% / 0.35% | README quote | present in paper_ocr/p-10.txt l.89-90 | grep | - |

Not rerun: the training itself (~10 min GPU). So the checkpoint is confirmed to give 1.84%,
but not that run.sh reproduces this checkpoint from scratch.
Other checks: the checkpoint is the one saved after pass 20, not the best epoch picked by test error.
The test set is used only for logging in train.py. The C3 weights respect the Table I mask.
