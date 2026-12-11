# E1 - Quantization & ONNX: small-scale replication of Jacob et al. (CVPR 2018)

**Track:** E1 "Quantization & ONNX" - IF5152 Computer Vision (ITB), final project.  
**Student:** Dzaky Aurelia Fawwaz (13523065).  
**Repository:** https://github.com/WwzFwz/13523065-if5152-e1-quantization-replication  
**Report:** [`13523065_IF5152_Report_Quantization_E1_EN.pdf`](13523065_IF5152_Report_Quantization_E1_EN.pdf) (English, LaTeX
source `report/main_en.tex`); Indonesian version
[`13523065_IF5152_Laporan_Kuantisasi_E1.pdf`](13523065_IF5152_Laporan_Kuantisasi_E1.pdf) (`report/main.tex`)  
**Paper:** B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, D. Kalenichenko,
*Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018
([arXiv:1712.05877](https://arxiv.org/abs/1712.05877)).

Summary: ResNet-18 and MobileNetV2 (torchvision *quantizable* versions, adapted to 32x32 CIFAR-10) are trained in FP32,
then quantized to INT8 with **PTQ** (post-training static quantization, PyTorch eager and ONNX Runtime
`quantize_static`) and **QAT** (quantization-aware training, PyTorch eager). Every variant is exported to ONNX
(opset 17), verified against PyTorch, and benchmarked on the **ONNX Runtime CPU** (latency, throughput, size,
accuracy). The mandatory ablation (FP32 vs PTQ vs QAT, accuracy and CPU ORT latency) is complemented by a diagnosis of
quantization-sensitive layers (SQNR, one-layer-FP32 ablation, per-channel weight range statistics), a NumPy
replication of the paper's integer-only arithmetic (Sec. 2: conv, linear, and residual addition), a `paper` scheme
with the paper's exact ranges (full uint8 activations, weights in [-127, 127]) together with a measurement of INT8
kernel saturation on an AVX2 CPU, and a weight x activation bit-depth sweep (4-8 bits) to test Tables 4.7/4.8 of the
paper.

> Status: the full run finished on 8 December 2026. Every number in the report comes from `results/`. The
> `results_smoke/` folder only holds quick tests (1 epoch, 4,096 images) that check the code runs; its numbers are
> **not meaningful**.

## Quick start

Every command runs in PowerShell from the repository root.

```powershell
# 0. Install dependencies (pinned versions)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124

# A. Quick check from saved results (a few minutes, no GPU, no training)
python src/make_figures.py --results-dir results
python src/stats.py --results-dir results
python tools/fill_numbers.py --results-dir results
python -m nbconvert --to notebook --execute --inplace notebooks/E1_quantization_replication.ipynb

# B. Full reproduction from scratch (about 2.7 hours on an RTX 3060 Laptop + Ryzen 9 6900HS)
python src/run_all.py --stages train_fp32 --stop-on-fail
python src/run_all.py --resume --stop-on-fail
python tools/fill_numbers.py

# C. Quick test that every stage runs (a few minutes; results to results_smoke/)
python src/run_all.py --smoke
```

English report: `python tools/fill_numbers.py --lang en` (numbers with a decimal point) and
`python tools/make_figures_en.py` (figures with English labels), then compile `report/main_en.tex`.

CIFAR-10 is downloaded automatically to `data/`, and every seed is 42. Trained weights and ONNX files are not stored in
the repository, but are available in the artifact archive
([Google Drive](https://drive.google.com/file/d/1s_ECOix-xo4xwPOIp2_a8qMtOYOJDy2S/view?usp=sharing), see section
2.3c). Extract it in the repository root to rerun the benchmark or export without retraining. Section 2 details every
stage, and section 5 describes every folder and file.

---

## 1. Environment used (verified automatically into `results/env.json`)

| Component | Value |
|---|---|
| OS | Windows 11 (10.0.26300), PowerShell |
| CPU | AMD Ryzen 9 6900HS (Zen 3, 8 cores / 16 threads, **AVX2, no AVX-512/VNNI**) |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU (CUDA 12.4, cuDNN 9.1) - FP32/QAT training only |
| Python | 3.12.4 |
| PyTorch / torchvision | 2.6.0+cu124 / 0.21.0+cu124 |
| PyTorch quantized engine | `x86` (fbgemm/onednn); `qnnpack` is selected automatically on ARM |
| ONNX / ONNX Runtime | 1.22.0 / 1.27.0 (CPU package: only `CPUExecutionProvider`, no CUDA/TensorRT EP) |
| numpy / pandas / matplotlib | 2.0.2 / 3.0.1 / 3.10.8 |

Note: `onnxscript` is not installed, so export uses the TorchScript exporter (`torch.onnx.export(..., dynamo=False)`).
No extra packages are installed (no special `PYTHONPATH` needed).

Installation on another machine:
```powershell
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

## 2. Reproduction (PowerShell, from the project folder)

Every script uses `--seed 42` (default), a fixed CIFAR-10 split of 45k/5k/10k (train/val/test), and downloads CIFAR-10
automatically to `./data` if missing. Validation is used for calibration and model selection; the 10k test set only
for the final numbers.

### 2.1 Smoke test (checks that every stage runs; measured durations in `results_smoke/run_all_timing.json`)
```powershell
python src/run_all.py --smoke
python src/run_all.py --smoke --resume     # every stage must be marked SKIPPED (tests --resume)
# staged-flow test: FP32 is retrained, then --resume reruns every downstream stage of that architecture only
python src/run_all.py --smoke --archs resnet18 --stages train_fp32 --stop-on-fail
python src/run_all.py --smoke --resume --stop-on-fail
```
Results go to `results_smoke/` and `checkpoints_smoke/`. Smoke durations are not representative of the full run
(small subset).

### 2.2 Full run: recommended staged flow
```powershell
# (1) FP32 only (~1 hour), then check results/sanity.json and results/train_fp32_<arch>.json
python src/run_all.py --stages train_fp32 --stop-on-fail
# (2) the rest; the FP32 stage is skipped because its results and configuration match
python src/run_all.py --resume --stop-on-fail
# (3) report numbers (to report/numbers_filled.tex) and the artifact archive
python tools/fill_numbers.py
python tools/pack_artifacts.py
```
`run_all.py` runs the stages below for `resnet18` and then `mobilenet_v2`, saves full logs to `results/logs/` and the
duration of every stage to `results/run_all_timing.json`, then builds the figures, `results/summary_table.csv`,
`results/stats.json`, `results/sanity.json`, and `results/manifest.json`.

* **Sanity check** (`src/sanity_check.py`) runs automatically after every stage and prints
  `!!! SANITY WARN/FAIL ...` lines (never passes silently): plausible FP32 test top-1 (ResNet-18 >= 90 %,
  MobileNetV2 >= 88 %), decreasing non-NaN loss, an INT8 drop > 5 pp ("investigate") or > 20 pp ("likely bug",
  except the known and labelled saturation diagnosis), ONNX vs PyTorch agreement >= 99 % (FAIL < 95 %), INT8 ONNX
  size about 1/4 of FP32, consistent latency statistics, intarith >= 99 % identical, bit sweep 8/8 close to PTQ, every
  result file/key present, and every report placeholder fillable (a `fill_numbers` dry run to a temporary file).
  It can also be run alone: `python src/sanity_check.py --results-dir results`.
* `--stop-on-fail` stops the whole run after a stage that crashes or fails a hard check (NaN, missing file,
  agreement < 95 %). `--stages` selects some stages (names: `train`/`train_fp32`, `ptq`, `qat`, `export`, `bench`,
  `sens`, `intarith`, `sat`, `bitwidth`).
* `--resume` skips a stage when its result JSON exists **and** its provenance matches (same stage arguments and same
  code hash: the stage script + the imported `src/` modules). A stage is also rerun when its upstream stage was rerun
  in this call or has newer saved results (e.g. FP32 retrained with `--stages train_fp32`). Interrupted FP32/QAT
  training resumes from `checkpoints/<arch>_*_last.pth` (model, optimizer, scheduler, scaler, epoch, RNG, DataLoader
  generator). Resumed results are statistically equivalent, but not bit-identical to an uninterrupted run when
  `--num-workers > 0` (augmentation workers are recreated); with `--num-workers 0` they are identical (tested).
  `--resume-ignore-code` compares arguments only. A QAT `*_last.pth` checkpoint is never resumed when its upstream
  stage changed: `run_all` does not pass `--resume` in that case, and `qat.py` itself rejects a `*_last.pth` whose FP32
  checkpoint sha256 differs (`WARN` message, starts from epoch 1).

### 2.3 Per-stage commands (equivalent to the full run)
```powershell
foreach ($a in "resnet18", "mobilenet_v2") {
  python src/train_fp32.py       --arch $a --epochs 60               # FP32 baseline (GPU, AMP); --resume available
  python src/ptq.py              --arch $a --calib-batches 16        # PTQ 4 schemes + calibration ablation 1/4/16/64 batches
  python src/qat.py              --arch $a --scheme perchannel --epochs 10
  python src/qat.py              --arch $a --scheme pertensor  --epochs 10
  python src/qat.py              --arch $a --scheme paper      --epochs 10
  python src/export_onnx.py      --arch $a                           # ONNX + ORT quantize_static + verification
  python src/benchmark.py        --arch $a --threads 1 4             # latency/throughput/size (+ GPU context)
  python src/sensitivity.py      --arch $a --subset 2000             # pertensor, perchannel, paper schemes
  python src/intarith_check.py   --arch $a                           # pure integer: conv, linear, residual add
  python src/saturation_check.py --arch $a --n-images 2000           # kernel saturation: paper vs pertensor
  python src/bitwidth_sweep.py   --arch $a                           # W x A = {4..8} x {4..8} bits, fake-quant PTQ
  python src/sanity_check.py     --arch $a                           # plausibility of every result of this arch
}
python src/make_figures.py                                           # + PDF copies to report/figures/ (non-smoke only)
python src/stats.py                                                  # Clopper-Pearson CIs + McNemar -> results/stats.json
python src/manifest.py                                               # sha256 of every checkpoint/ONNX/result -> results/manifest.json
python tools/build_notebook.py                                       # (re)generate notebooks/E1_quantization_replication.ipynb
```
Options common to every script: `--seed`, `--device`, `--smoke`, `--num-workers` (default 2; 4 is faster if the CPU
is free), `--data-dir`, `--results-dir`, `--ckpt-dir`, `--train-subset/--val-subset/--test-subset`. See
`python src/<script>.py -h`.

### 2.3b Notebook with saved outputs (required for submission)
After the full run, execute the notebook in read-results mode (`RUN_PIPELINE = False`, the default) so that every
table and figure is saved inside the `.ipynb` (a few seconds, no retraining):
```powershell
python -m nbconvert --to notebook --execute --inplace notebooks/E1_quantization_replication.ipynb
```

### 2.3c Model weights and artifact archive (not committed)
`checkpoints/*.pth`, `*.onnx`, and `dist/` are in `.gitignore` (GitHub's 100 MB limit). After the full run:
```powershell
python tools/pack_artifacts.py                 # dist/E1_artifacts_<YYYYMMDD>.zip = checkpoints/ + results/ (+ manifest)
python tools/pack_artifacts.py --results-only  # small archive: results/ only (enough for the report and notebook)
```
The script prints the archive's sha256 (also written to `dist/<zip>.sha256`). Upload the zip manually to Google Drive
or Hugging Face (the script uploads nothing), then fill in this table:

| Archive | Size | sha256 | Link |
|---|---|---|---|
| `E1_artifacts_20261208.zip` | 554.0 MB | `145ff351572e76eaeceda80af818a67b2b69b9c9cc1f3a863b5e51fd07f32291` | [Google Drive](https://drive.google.com/file/d/1s_ECOix-xo4xwPOIp2_a8qMtOYOJDy2S/view?usp=sharing) |

Resumable `*_last.pth` checkpoints (with optimizer state) are not included unless `--include-last`. After
downloading, extract in the project folder (paths inside the zip are relative to the project root) and check against
`results/manifest.json`.

### 2.3d Re-analysis from saved outputs (without running the models)
Every number and figure can be regenerated from `results/` alone, without checkpoints and without a GPU:
```powershell
python src/make_figures.py --results-dir results      # every figure + summary_table.csv
python src/stats.py --results-dir results             # CIs + McNemar from results/preds/
python src/sanity_check.py --results-dir results --results-only   # plausibility; missing checkpoints -> SKIP
python tools/fill_numbers.py --results-dir results    # report numbers (add --lang en for the English report)
python tools/make_figures_en.py                       # English report figures -> report/figures_en/
$env:E1_RESULTS_DIR = "results"; python -m nbconvert --to notebook --execute notebooks/E1_quantization_replication.ipynb --output-dir $env:TEMP
```
(Verified on `results_smoke/` with `checkpoints_smoke/` deliberately renamed: every figure, `stats.py`,
`fill_numbers.py`, and the notebook (35 cells, 0 errors) ran; `sanity_check.py --results-only` 0 FAIL.) Saved raw
material: float16 test logits of every variant (`results/logits/<arch>_<variant>.npy`, labels in
`<arch>_labels.npy`), per-image predictions (`results/preds/`), per-layer quantization parameters of every INT8 model
(`results/qparams/<arch>_<variant>.json` summary + `.npz` full arrays: scale, zero-point, observer range, dtype,
qscheme), per-iteration latencies (`results/latency_raw/`), per-layer CSVs (sensitivity, saturation, bit sweep), and
provenance (command, arguments, code hash, git commit) in every result JSON. Example analyses are in section 11 of the
notebook.

### 2.4 Estimated full-run duration (RTX 3060 Laptop + Ryzen 9 6900HS)
Estimated from throughput measurements (GPU-only training: ResNet-18 ~2,650 images/s, MobileNetV2 ~2,780 images/s
with AMP; DataLoader with 2 workers ~7,300 images/s), from a 3-epoch diagnostic run (QAT ResNet-18 ~60 s/epoch), and
from the stage-duration ratios of the smoke run. Actual durations are recorded in `results/run_all_timing.json`.

| Stage | ResNet-18 | MobileNetV2 |
|---|---|---|
| train_fp32 (60 epochs) | ~25-30 min | ~25-30 min |
| ptq (4 schemes + 3-scheme ablation) | ~5-8 min | ~5-8 min |
| qat (10 epochs) x 3 schemes | ~40-45 min | ~45-60 min |
| export_onnx + verification | ~6-10 min | ~6-10 min |
| benchmark (1 & 4 threads) | ~15-20 min | ~10-15 min |
| sensitivity (3 schemes) | ~4-5 min | ~9-12 min |
| intarith_check | ~1 min | ~1 min |
| saturation_check (2 schemes, 2,000 images) | ~4-6 min | ~3-5 min |
| bitwidth_sweep (65 configurations, GPU) | ~2-4 min | ~2-4 min |
| sanity check + figures + stats + manifest | ~3 min total | |
| **Total (initial estimate)** | | **~4.5-5.5 hours** |

**Measured in the full run of 8 December 2026** (`results/run_all_timing.json`): ResNet-18 78.3 minutes,
MobileNetV2 84.6 minutes, about 2.7 hours in total.

Run the latency benchmark with no other load on the machine.

## 3. Mapping paper claims -> scripts -> result files

| Paper claim / section | Script | Output |
|---|---|---|
| Affine scheme `r = S(q - Z)`, uint8, one scale/zero-point per tensor (Sec. 2.1) | `models.py` (`pertensor`), `ptq.py` | `results/ptq_<arch>.json` |
| Integer-only inference: int32 accumulation, int32 bias (scale S1S2), M = 2^-n M0 fixed-point, fused ReLU as a clamp (Sec. 2.2-2.4, eq. 5-9) | `intarith_check.py` | `results/intarith_check.json` |
| Simulated quantization during training, BN folding, freezing BN/ranges (Sec. 3, 3.2) | `qat.py` | `results/qat_<arch>_<scheme>.json/.csv` |
| QAT narrows the accuracy gap to float, especially for efficient models (MobileNet) (Sec. 4) | `ptq.py`, `qat.py`, `make_figures.py` | `summary_table.csv`, `figures/accuracy_vs_latency.png` |
| INT8 is faster and ~4x smaller on CPU (Sec. 4, ARM latency) | `export_onnx.py`, `benchmark.py` | `benchmark.json/.csv`, `figures/speedup.png`, `figures/model_size.png` |
| ReLU6 vs ReLU (bounded activation range) | `--act relu6` (optional, MobileNetV2) | same, with the tag `mobilenet_v2_relu6` |
| Sensitive layers: depthwise conv under per-tensor (motivation for per-channel in modern practice) | `sensitivity.py` | `sensitivity_<arch>.json/.csv`, `weight_stats_<arch>.csv`, `figures/sensitivity_<arch>.png` |
| Friction: x86 (fbgemm) vs ARM (qnnpack) backend; `reduce_range` on AVX2 without VNNI | `common.set_quant_engine`, `export_onnx.py` (`ptq_ort_perchannel_rr`) | `env.json`, `onnx_verification.json` |
| Overview of every variant (accuracy + latency, no stacked labels) | `make_figures.py` | `figures/variant_overview.png`, `summary_table.csv` |
| The paper's exact scheme: full uint8 activations, weights in [-127, 127] (Sec. 3.1, Appendix B) | `models.py` (`paper`), `ptq.py`, `qat.py` | `ptq_<arch>.json: schemes/paper`, `qat_<arch>_paper.json` |
| SIMD instruction limits (Appendix B) on a modern CPU: int16 saturation of `vpmaddubsw` without `reduce_range` | `saturation_check.py` | `saturation_<arch>.json/.csv`, `figures/saturation.png` |
| Pure-integer addition (residual add) with fixed-point multipliers | `intarith_check.py` | `intarith_check.json: <arch>/residual_add`, `headline_add` |
| Weights are more sensitive to bit depth than activations; 7 vs 8 bits (Tables 4.3, 4.7, 4.8) | `bitwidth_sweep.py` | `bitwidth_<arch>.json/.csv`, `figures/bitwidth_<arch>.png` |
| Friction: INT8 is not faster on GPU without TensorRT | `benchmark.py` (FP32 vs FP16 CUDA, INT8-CUDA probe) | `benchmark.json: <arch>/gpu_context`, `errors/<arch>_cuda_int8_probe.txt` |
| QAT export to ONNX (QuantizeLinear/DequantizeLinear) | `export_onnx.py` | `onnx_verification.json`, `errors/<arch>_qat_fq_raw_*_export.txt` |

Important note: the paper has **no** PTQ experiment; PTQ here is a comparison baseline. The paper's scheme is
asymmetric uint8 with one scale per tensor and weights limited to [-127, 127]; the `paper` scheme reproduces it
(per-tensor affine qint8 weights in [-127, 127], equivalent to uint8 [1, 255]; quint8 activations [0, 255] without
`reduce_range`). The `pertensor` scheme is the same but uses `reduce_range` (7-bit activations) like the PyTorch default
on x86, so `pertensor` vs `paper` isolates the effect of kernel saturation. `perchannel` is the modern PyTorch default.

## 4. Measured variants

| Name | Content |
|---|---|
| `fp32` / `torch_fp32` | FP32 model in ONNX Runtime / PyTorch eager CPU |
| `ptq_ort_perchannel`, `ptq_ort_pertensor` | ORT `quantize_static`, QDQ format, QUInt8 activations (asymmetric), QInt8 weights (symmetric, ORT default), MinMax calibration on 512 val images |
| `ptq_ort_perchannel_rr` | same + `reduce_range=True` (diagnosis of U8S8 `vpmaddubsw` saturation on AVX2) |
| `ptq_torch_<s>` / `torch_ptq_<s>` | PyTorch eager PTQ (fbgemm), exported to ONNX QDQ / run natively; `<s>` = `perchannel`, `pertensor`, `paper` (ONNX/benchmark), plus `pertensor_hist` (only `ptq_<arch>.json`) |
| `qat_torch_<s>` / `torch_qat_<s>` | PyTorch QAT after `convert()`, exported to ONNX QDQ / native; `<s>` = `perchannel`, `pertensor`, `paper` |
| `qat_fakequant_<s>` | QAT fake-quant graph (Q/DQ + float Conv): shows that Q/DQ in the graph is not necessarily INT8 execution (only `perchannel`, `pertensor`) |
| `qat_ort_static_<s>` | *fallback/control*: ORT `quantize_static` on the QAT float weights (QAT ranges discarded; only `perchannel`, `pertensor`) |
| `satcheck_<s>_exact` (only `saturation_<arch>.json`, `logits/`) | PTQ model `<s>` with every Conv/Linear replaced by an exact reference without saturation (first 2,000 test images) |

Quantization schemes (`models.py`):

| Scheme | Activations | Weights | Used in |
|---|---|---|---|
| `perchannel` | HistogramObserver, quint8, `reduce_range` (7-bit) | per-channel symmetric qint8 | PTQ, QAT, ONNX, benchmark |
| `pertensor` | MinMax, quint8, `reduce_range` (7-bit) | per-tensor affine qint8 [-128, 127] | PTQ, QAT, ONNX, benchmark |
| `pertensor_hist` | HistogramObserver, quint8, `reduce_range` | per-tensor affine qint8 | PTQ only |
| `paper` | MinMax, full quint8 [0, 255] | per-tensor affine qint8 [-127, 127] | PTQ, QAT, ONNX, benchmark, saturation |

A naive export of the QAT model from `prepare_qat` is always attempted and always fails
(`aten::fused_moving_avg_obs_fake_quant` is not supported by the exporter); the exact error message is saved in
`results/errors/`.

## 5. Repository structure

```
.
├── 13523065_IF5152_Report_Quantization_E1_EN.pdf   final report, English (copy of report/main_en.pdf)
├── 13523065_IF5152_Laporan_Kuantisasi_E1.pdf       final report, Indonesian (copy of report/main.pdf)
├── README_EN.md         this document: environment, how to run, structure
├── README.md            the same in Indonesian
├── requirements.txt     package versions used
├── .gitignore           excludes data/, checkpoints, *.onnx, *.zip, dist/, LaTeX build files
├── src/                 experiment pipeline (one script per stage)
├── tools/               utilities: fill report numbers, English figures, build notebook, pack artifacts
├── notebooks/           notebook with saved outputs
├── results/             every full-run result (JSON, CSV, figures, logs, raw data)
├── results_smoke/       quick --smoke test results (same format, numbers not meaningful)
├── docs/                paper notes, paper target numbers, result schema, AI audit
└── report/              LaTeX source of the report, figures, pre-registration, reviews
```

The `data/`, `checkpoints/`, `checkpoints_smoke/`, and `dist/` folders are created at run time and not committed.

### 5.1 `src/`: experiment pipeline

| File | Content |
|---|---|
| `run_all.py` | Runs every stage below for both architectures, including `--stages`, `--resume`, `--smoke`, and `--stop-on-fail`. Logs go to `results/logs/`, durations to `results/run_all_timing.json`. |
| `common.py` | Shared helpers: paths, seeds, CLI arguments, JSON read/write, environment and provenance recording (arguments, code hash, commit). |
| `data.py` | CIFAR-10: automatic download, fixed 45k/5k train/val split with seed 42, 10k test, DataLoaders, and evaluation tensors. |
| `models.py` | torchvision *quantizable* ResNet-18 and MobileNetV2 adapted to 32×32, Conv-BN-ReLU fusion, and the `perchannel`, `pertensor`, `pertensor_hist`, `paper` quantization schemes. |
| `train_fp32.py` | Stage 1: trains the FP32 baseline (GPU, AMP, 60 epochs), resumable with `--resume`. |
| `ptq.py` | Stage 2: PyTorch static PTQ for every scheme, plus the calibration-batch ablation (1/4/16/64). |
| `qat.py` | Stage 3: QAT from the FP32 checkpoint (10 epochs, BN frozen after epoch 4, observers after epoch 6). |
| `export_onnx.py` | Stage 4: exports every variant to ONNX (opset 17), ORT PTQ `quantize_static`, verification against PyTorch (logit difference, top-1 agreement, operator histogram). |
| `onnx_utils.py` | ONNX/ORT helpers: sessions, operator counts, accuracy evaluation. |
| `benchmark.py` | Stage 5: latency (median, p90, bootstrap CI), throughput, size, and accuracy of every variant on CPU, plus GPU context. |
| `sensitivity.py` | Stage 6: quantization-sensitive layers (SQNR, one layer back to FP32, per-channel weight ranges). |
| `intarith_check.py` | Stage 7: the paper's pure integer arithmetic (Eqs. 1–11) in NumPy for conv, linear, and residual addition, compared bit by bit with the PyTorch INT8 kernels. |
| `saturation_check.py` | Stage 8: do the CPU INT8 kernels saturate in int16? PyTorch output compared with an exact reference without saturation. |
| `bitwidth_sweep.py` | Stage 9: weight × activation bit-width sweep (4–8 bits) with fake-quant, for Tables 4.7/4.8 of the paper. |
| `qparams.py` | Saves the scale, zero-point, and range of every INT8 model to `results/qparams/`. |
| `make_figures.py` | Builds every figure and `summary_table.csv` from `results/` only, then copies the PDFs to `report/figures/` (Indonesian labels). |
| `stats.py` | Statistical tests from per-image predictions: Clopper-Pearson CIs and McNemar tests, to `results/stats.json`. |
| `sanity_check.py` | Plausibility checks for every stage (accuracy, NaN, ONNX agreement, size, missing files), to `results/sanity.json`. |
| `manifest.py` | sha256 and size of every checkpoint, ONNX, and result file, to `results/manifest.json`. |
| `count_macs.py` | MACs per image (CIFAR vs ImageNet models) for cost estimates, to `results/macs.json`. Not run by `run_all.py`. |

### 5.2 `tools/`

| File | Content |
|---|---|
| `fill_numbers.py` | Reads `report/placeholders.json` and `results/*.json` and writes `report/numbers_filled.tex`, so every report number comes straight from the results. `--lang en` writes `report/numbers_filled_en.tex` (decimal point, yes/no) for the English report. |
| `make_figures_en.py` | Runs the report-figure functions of `src/make_figures.py` with English labels and a decimal point, writing to `report/figures_en/` (leaves `src/` and `report/figures/` unchanged). |
| `build_notebook.py` | Regenerates `notebooks/E1_quantization_replication.ipynb` (does not execute it). |
| `pack_artifacts.py` | Packs `checkpoints/` and `results/` into `dist/E1_artifacts_<date>.zip`, with its sha256. |

### 5.3 `notebooks/`

`E1_quantization_replication.ipynb` is the notebook with saved outputs. By default (`RUN_PIPELINE = False`) it only
reads `results/` and shows tables, figures, and analysis. With `RUN_PIPELINE = True` it runs the `src/` pipeline from
scratch.

### 5.4 `results/`: full-run results

| File / folder | Content |
|---|---|
| `env.json` | Environment: OS, CPU, GPU, package versions, quantization engine. |
| `train_fp32_<arch>.json/.csv` | FP32 results and per-epoch training curves. |
| `ptq_<arch>.json` | PTQ accuracy for every scheme. |
| `ablation_calibration_<arch>.json` | Calibration-batch ablation (scored on the validation set). |
| `qat_<arch>_<scheme>.json/.csv` | QAT results and curves per scheme. |
| `onnx_verification.json` | ONNX export verification: logit difference, top-1 agreement, operator histogram, and whether INT8 kernels really run. |
| `benchmark.json/.csv` | Latency, throughput, size, and accuracy of every variant in ORT and PyTorch CPU. |
| `summary_table.csv` | Summary table of every variant (source of the report's ablation table). |
| `sensitivity_<arch>.json`, `sensitivity_<arch>_<scheme>.csv`, `weight_stats_<arch>.csv` | Sensitive-layer analysis and per-layer weight statistics. |
| `intarith_check.json` | Pure-integer arithmetic test per layer and residual addition. |
| `saturation_<arch>.json/.csv` | Per-layer saturation check and accuracy with exact kernels. |
| `bitwidth_<arch>.json/.csv` | Accuracy of the weight × activation bit-width sweep. |
| `stats.json` | Confidence intervals and McNemar tests between variants. |
| `macs.json` | MACs per image. |
| `sanity.json` | Plausibility-check results (PASS/WARN/FAIL with explanations). |
| `manifest.json` | sha256 of every file and the provenance of every stage. |
| `run_all_timing.json` | Measured duration of every stage. |
| `figures/` | Every figure (PNG and PDF). |
| `logs/` | Full log of every stage. |
| `errors/` | Deliberately recorded error messages (e.g. the failing direct QAT export, the INT8-on-CUDA probe). |
| `preds/` | Per-test-image predictions of every variant (input to the McNemar tests). |
| `logits/` | float16 test logits of every variant. |
| `qparams/` | Per-layer quantization parameters of every INT8 model (`.json` summary, `.npz` full). |
| `latency_raw/` | Time of every benchmark iteration (input to the median, p90, and bootstrap). |

Every JSON key is documented in `docs/RESULTS_SCHEMA.md`.

### 5.5 `docs/`

| File | Content |
|---|---|
| `PAPER_NOTES_E1.md` | Paper reading notes: claims, setup, and unreported details. |
| `paper_targets.json` | Every number of Tables 4.1–4.8 of the paper (matched against the arXiv v1 PDF). |
| `RESULTS_SCHEMA.md` | Schema of every result file and its keys. |
| `AI_AUDIT_LOG.md` | AI usage audit: what was assisted, bugs found, how they were checked, and the student's role. |

### 5.6 `report/`

| File / folder | Content |
|---|---|
| `main_en.tex`, `main_en.pdf` | English LaTeX source and compiled report. |
| `main.tex`, `main.pdf` | Indonesian LaTeX source and compiled report. |
| `numbers.tex`, `numbers_filled.tex`, `numbers_filled_en.tex` | Number macros: placeholder version and versions filled by `tools/fill_numbers.py` (Indonesian / English formatting). |
| `placeholders.json`, `PLACEHOLDERS.md` | Map from every number macro to its source file and key. |
| `references.bib`, `references_en.bib` | Bibliography (Indonesian / English notes). |
| `figures/`, `figures_en/` | PDF figures used by the report (Indonesian labels from `make_figures.py` / English labels from `tools/make_figures_en.py`). |
| `PREREG_2026-12-07.md` | Pre-registration of hypotheses H1–H4 and their criteria before the full run, with dated changes. |
| `reviews/` | Content, logic, language, and final reviews, with their integration log. |

Compile from the `report/` folder: `pdflatex main_en.tex`, `bibtex main_en`, then `pdflatex main_en.tex` twice (the same
with `main` for the Indonesian version).

## 6. Measurement honesty notes

* Latency is measured with `time.perf_counter()` around one `sess.run` / `model(x)` call, 20 warm-up and 200 runs
  (batch 1) and 50 runs (batch 32); median and p90 are reported. Threads are pinned (`intra_op_num_threads`,
  `torch.set_num_threads`). The laptop uses dynamic turbo boost, so run-to-run variation of a few percent is normal.
* ONNX accuracy is computed on the full 10k test set; PyTorch INT8 accuracy also on the test set (CPU).
* GPU training uses deterministic cuDNN and `torch.use_deterministic_algorithms(warn_only=True)`; bit-exact
  reproduction is only guaranteed on the same GPU/driver.
* PyTorch INT8 kernels are CPU-only: moving a quantized model to CUDA crashes the process (access violation
  `0xC0000005`), so that attempt runs in a child process.
