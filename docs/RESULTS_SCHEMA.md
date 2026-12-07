# Results schema (E1 Quantization & ONNX)

All files below are written to `results/` by the full run (`python src/run_all.py`) and to `results_smoke/`
by the smoke run (same schema, numbers not meaningful, every JSON carries `"smoke": true`).
`<arch>` is `resnet18` or `mobilenet_v2` (`mobilenet_v2_relu6` only if `--act relu6` is used).
Key paths are written `a/b/c` (dict keys) and `a[0]` (list index), the same notation as
`report/placeholders.json` and `tools/fill_numbers.py`.

Units: accuracies are **percent (0-100)**, latencies **milliseconds**, sizes **MB = 10^6 bytes**,
throughput **images/s**, times **seconds** unless the key says otherwise. "drop" = FP32 minus INT8
(positive = INT8 is worse).

Data splits used everywhere: train = 45 000 images, val = 5 000 images (fixed split, `torch.randperm`
with seed 42), test = the official 10 000 CIFAR-10 test images. Calibration images are always the first
`k * 32` images of val (val is already shuffled).

---

## env.json  (every stage rewrites it)
`captured_at, os, python, cpu_name, cpu_arch, logical_cores, ram_gb, torch, torchvision, numpy,
torch_cpu_capability` (e.g. `AVX2`), `torch_num_threads_default, quantized_engines_supported,
quantized_engine_used` (`x86`), `cuda_available, cuda_version, cudnn_version, gpu_name, onnx,
onnxruntime, onnxruntime_providers`, and (added 8 Dec 2026, Windows only, `null` elsewhere or on failure)
`power_plan, power_plan_guid` (from `powercfg /getactivescheme`), `ac_power` (true/false from
`GetSystemPowerStatus`, `null` = unknown), `battery_percent`. These are captured each time a stage rewrites
env.json, so they describe the state at the *last* stage (normally benchmark.py when run via run_all.py).
Report: environment table.

## train_fp32_<arch>.json / .csv  (src/train_fp32.py)
| key | meaning |
|---|---|
| `arch, params, epochs, best_epoch, best_val_acc` | `best_val_acc` = val top-1 of the saved checkpoint |
| `test_acc_fp32_cpu` | test top-1 of the best checkpoint, FP32 on CPU |
| `train_time_s` | wall time of all epochs (training + per-epoch validation) |
| `mean_epoch_time_s` | training-loop wall time per epoch incl. data loading, excl. validation |
| `mean_step_time_ms`, `steps_per_epoch` | `mean_epoch_time_s / steps` (351 steps at batch 128, drop_last) |
| `peak_gpu_mem_allocated_mb`, `peak_gpu_mem_reserved_mb`, `max_memory_allocated_gb` | `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` after `reset_peak_memory_stats()` at the start of training |
| `n_train, n_val, n_test, hparams{batch_size, lr, momentum, wd, warmup_epochs, label_smoothing, seed, num_workers}, amp, channels_last, device, checkpoint` | setup |
| `log[i]` | per epoch: `epoch, lr, train_loss, train_acc, val_acc, epoch_time_s, step_time_ms, steps` (same columns in the CSV) |
Report: FP32 baseline table, training-curve figure.

## ptq_<arch>.json  (src/ptq.py)
| key | meaning |
|---|---|
| `engine, calib_batches, calib_batch_size, calib_images, n_val, n_test` | default 16 x 32 = 512 calibration images |
| `fp32/test_top1, fp32/val_top1, fp32/state_dict_mb` | FP32 reference on CPU |
| `schemes/<scheme>/test_top1` | **headline PTQ accuracy** (`<scheme>` = `perchannel`, `pertensor`, `pertensor_hist`) |
| `schemes/<scheme>/val_top1` | full val split (contains the calibration images, see `val_top1_note`) |
| `schemes/<scheme>/drop_vs_fp32` | `fp32/test_top1 - test_top1` |
| `schemes/<scheme>/calib_time_s, test_eval_time_s, state_dict_mb, checkpoint, qconfig` | |

## ablation_calibration_<arch>.json  (src/ptq.py)
| key | meaning |
|---|---|
| `eval_split` | `val` (default) or `test` |
| `eval_desc`, `n_eval` | default: `val[2048:5000]` = **2 952 images, disjoint from every calibration set** (largest = 64 x 32 = 2 048) |
| `fp32_top1` | FP32 top-1 on the same evaluation images |
| `results/<scheme>[i]/{calib_batches, calib_images, top1, calib_time_s}` | `<scheme>` in `perchannel, pertensor`; i = 0..3 for 1, 4, 16, 64 batches of 32 |
Report: calibration-ablation figure `figures/calibration_ablation.png`.

## qat_<arch>_<scheme>.json / .csv  (src/qat.py, `<scheme>` = `perchannel` or `pertensor`)
| key | meaning |
|---|---|
| `test_top1_int8` | **headline QAT accuracy** (converted INT8 model, CPU) |
| `test_top1_fakequant` | the fake-quant (prepared) model, CPU, observers disabled |
| `test_top1_qat_weights_float` | QAT-fine-tuned weights, BN folded, no quantization |
| `fp32_test_top1, drop_vs_fp32, best_epoch, best_val_int8, epochs` | model selection on val INT8 accuracy |
| `train_time_s` | includes per-epoch CPU INT8 conversion + val evaluation (`train_time_note`) |
| `mean_epoch_time_s, mean_step_time_ms, peak_gpu_mem_allocated_mb, max_memory_allocated_gb` | QAT runs in FP32 (no AMP) on GPU |
| `state_dict_mb_int8, hparams{batch_size, lr, wd, freeze_bn_epoch, freeze_observer_epoch, seed}, qconfig, checkpoints{fq,int8}` | |
| `log[i]` | `epoch, lr, train_loss, train_acc, val_acc_fakequant, val_acc_int8, bn_frozen, observers_frozen, epoch_time_s, step_time_ms` |

## onnx_verification.json  (src/export_onnx.py; top level keyed by `<arch>`)
`<arch>/opset, <arch>/engine, <arch>/n_test, <arch>/variants/<variant>/...`

Variants: `fp32`, `ptq_ort_perchannel`, `ptq_ort_pertensor`, `ptq_ort_perchannel_rr`, `ptq_torch_perchannel`,
`ptq_torch_pertensor`, `qat_fq_raw_<s>`, `qat_torch_<s>`, `qat_fakequant_<s>`, `qat_ort_static_<s>` (s = perchannel/pertensor).

| key (under `variants/<variant>/`) | meaning |
|---|---|
| `status` | `ok`, `failed`, or `failed_expected` (only `qat_fq_raw_*`) |
| `error, error_log` | exact exception text and path of the full traceback in `results/errors/` (failed only) |
| `onnx_top1` | test top-1 of the ONNX model in ORT (full test set) |
| `reference, ref_top1` | PyTorch counterpart and its test top-1 (`torch_fp32`, `torch_ptq_<s>`, `torch_qat_<s>`, `torch_qat_fq_<s>`) |
| `max_abs_diff, mean_abs_diff` | logits, ONNX vs reference, over the test set |
| `top1_agreement` | % of test images where ONNX and reference predict the same class |
| `agreement_vs_fp32` | same, vs the FP32 PyTorch model |
| `agreement_vs_torch_ptq_same_scheme` | `ptq_ort_*` only: vs the PyTorch PTQ model of the same weight granularity |
| `ort_optimized_ops` | op histogram after ORT `ORT_ENABLE_ALL` optimisation (what really executes) |
| `int8_kernel_nodes, float_conv_nodes, float_gemm_nodes, qdq_nodes, executes_int8` | derived from the histogram; `executes_int8` = INT8 kernels present and no float `Conv` |
| `size_mb, verify_time_s` | |
| `quantize_time_s, per_channel, reduce_range, calib_method, calib_images` | ORT `quantize_static` variants only (ORT `reduce_range` = 7-bit **weights**) |
| `weight_symmetric, activation_symmetric` | ORT variants: `true`, `false` (ORT defaults; so `ptq_ort_pertensor` has symmetric weights, unlike PyTorch `pertensor`, which is affine) |
| `label` | `qat_ort_static_*` only: "fallback/control" description |
| `preds_path` | per-image predictions of this ONNX variant (see `preds/` below) |

## benchmark.json / benchmark.csv  (src/benchmark.py; JSON keyed by `<arch>`)
`<arch>/config/{threads, warmup, iters_b1, batch, iters_batch, engine, input, timer, bootstrap, smoke}`

`<arch>/variants/<variant>/` where `<variant>` is every ONNX variant with `status == ok` plus
`torch_fp32, torch_ptq_perchannel, torch_ptq_pertensor, torch_qat_perchannel, torch_qat_pertensor`:
| key | meaning |
|---|---|
| `runtime` | `onnxruntime-cpu` or `pytorch-eager-cpu (x86)` |
| `size_mb` | ONNX file size, or serialized `state_dict` size for PyTorch |
| `file_size_mb` | PyTorch only: checkpoint file size |
| `top1` | test top-1 copied from onnx_verification / ptq / qat JSON |
| `executes_int8, int8_kernel_nodes` | |
| `latency/t<T>_b1/{median_ms, p90_ms, mean_ms, std_ms, min_ms, n}` | batch 1, T intra-op threads (default T = 1, 4) |
| `latency/t<T>_b32/{..., throughput_img_s}` | batch 32; throughput = 32 / median |
| `latency/<key>/median_ci95_ms` | [lo, hi] percentile-bootstrap 95% CI of the median (2000 resamples, seed 42) |
| `latency/<key>/raw_path` | per-iteration latencies (ms), `latency_raw/<arch>_<variant>_t<T>_b<B>.npy` |
| `speedup_vs_fp32/<key>/{ratio, ci95, baseline}` | non-FP32 variants: median(FP32) / median(variant) of the same runtime (`baseline` = `fp32` for ONNX, `torch_fp32` for PyTorch); `ci95` = bootstrap of the ratio of medians (both series resampled independently) |

`<arch>/gpu_context/`: `available, device, onnxruntime_providers, tensorrt_available`,
`pytorch_cuda_fp32/{b1,b32}/{median_ms,...,throughput_img_s, median_ci95_ms, raw_path}`, `pytorch_cuda_fp16/...`,
`cuda_int8_probe/{returncode, returncode_hex, crashed, succeeded, stdout_tail, stderr_tail, last_stdout_line, interpretation}`.
On this machine the probe ends with `returncode_hex = 0xc0000005` (access violation), see
`results/errors/<arch>_cuda_int8_probe.txt`.

`benchmark.csv`: one row per (arch, variant, threads, batch): `arch, variant, runtime, threads, batch,
median_ms, p90_ms, mean_ms, std_ms, throughput_img_s, size_mb, top1, executes_int8`.
`summary_table.csv` (make_figures.py): one row per (arch, variant) with `top1, size_mb, executes_int8,
lat_t1_b1_ms, lat_t4_b1_ms, thr_t1_b32_img_s, thr_t4_b32_img_s`.

## sensitivity_<arch>.json / sensitivity_<arch>_<scheme>.csv / weight_stats_<arch>.csv  (src/sensitivity.py)
Setup keys: `n_layers` (21 for ResNet-18, 53 for MobileNetV2), `eval_split` ("val subset disjoint from
calibration"), **`n_eval` = 2000** validation images `val[256:2256]`, **`calib_images` = 256** (`val[0:256]`,
8 batches x 32), `acc_fp32` (BN-folded FP32 on the same 2000 images), `n_ablated_layers`.

Per scheme (`schemes/<scheme>/`, scheme in `pertensor, perchannel`):
| key | meaning |
|---|---|
| `acc_int8_all, drop_pp` | all layers INT8, on the 2000 images |
| `top5_sensitive[i]/{layer, kind, recovery_pp, act_sqnr_db, w_sqnr_pertensor_db, w_sqnr_perchannel_db, levels_median_ch_pertensor, w_range_ratio_tensor_over_median_ch}` | five layers with the largest recovery |
| `spearman_wsqnr_recovery`, `spearman_wsqnr_key` | Spearman rank correlation (pandas average ranks) between weight SQNR and `recovery_pp` over the ablated layers; the weight SQNR matching the scheme is used (`w_sqnr_perchannel_db` for perchannel, `w_sqnr_pertensor_db` otherwise). Negative = low-SQNR layers recover more. `null` if undefined (constant input) |
| `spearman_actsqnr_recovery` | same with activation SQNR |
| `mean_by_kind/<kind>/{n, w_sqnr_pertensor_db, w_sqnr_perchannel_db, levels_median_ch_pertensor, frac_ch_below_8_levels_pertensor}` | means over layers of that kind; kind in `conv, pointwise, depthwise, linear` (weight metrics do not depend on the scheme) |
| `layers[i]/...` | all columns of the CSV (below) |

Flat headline keys (top level; computed for `headline_scheme` = `pertensor`, the paper-style scheme):
| key | meaning |
|---|---|
| `ranked[i]/{layer, kind, fp32_recovery_pp, acc_layer_fp32, sqnr_db, w_sqnr_pertensor_db, w_sqnr_perchannel_db}` | layers sorted by accuracy recovery when that single layer is kept in FP32 (descending); `sqnr_db` = activation SQNR |
| `sqnr_median_db` | median activation SQNR over layers (pertensor) |
| `range_ratio_definition` | text of the definition below |
| `max_channel_range_ratio`, `median_channel_range_ratio` | max / median over layers of **R = (max(W) - min(W)) / median_c (max(W_c) - min(W_c))** on BN-folded weights: whole-tensor range divided by the median per-output-channel range |
| `depthwise_median_channel_range_ratio` | median of R over depthwise layers only (`null` for ResNet-18) |

CSV / `layers[i]` columns: `idx, layer, kind, in_ch, out_ch, groups, n_weights, w_max_abs, w_tensor_range,
w_ch_range_median, w_ch_range_min, w_range_ratio_tensor_over_median_ch` (= R),
`levels_median_ch_pertensor` (= 255 / R: int8 levels the median channel gets under per-tensor quantization),
`frac_ch_below_8_levels_pertensor, w_sqnr_pertensor_db` (per-tensor affine int8),
`w_sqnr_perchannel_db` (per-channel symmetric int8), `act_sqnr_db` (cumulative, FP32 vs INT8 output of the
layer on the first 32 calibration images), `acc_layer_fp32, recovery_pp` (= acc_layer_fp32 - acc_int8_all).
`weight_stats_<arch>.csv` = the weight columns only. Figure: `figures/sensitivity_<arch>.png`.

## intarith_check.json  (src/intarith_check.py; keyed by `<arch>` plus `headline`)
`<arch>/engine, <arch>/n_images` (8 val images), `<arch>/schemes/<scheme>/<layer>/...` with `<scheme>` in
`pertensor, perchannel` and layers = first ConvReLU after the stem (`layer1.0.conv1` for ResNet-18; `features.1.conv.0.0` for MobileNetV2,
which is itself a 3x3 depthwise conv because the first block has expansion t=1), one further depthwise conv
(MobileNetV2 only: `features.2.conv.1.0`), and the final Linear (`fc` / `classifier.1`):
| key | meaning |
|---|---|
| `type, fused_relu, weight_granularity`, shape keys | |
| `S1, Z1, S3, Z3, S2_example, Z2_example` | input / output / weight quantization parameters |
| `M_example, M0_example, n_shift_example, M_range` | M = S1 S2 / S3 = 2^-n M0 2^-31 (first channel) |
| `eq7_expanded_equals_direct` | paper eq. 7-8 expansion is bit-identical to the direct int sum |
| `acc_fits_int32, acc_abs_max, acc_abs_max_frac_of_int32` | |
| `intonly_vs_pytorch_exact_frac, intonly_vs_pytorch_max_lsb, intonly_vs_pytorch_hist_lsb` | pure-integer pipeline vs PyTorch INT8 output |
| `floatreq_vs_pytorch_exact_frac, floatreq_vs_pytorch_max_lsb` | float requantization reference vs PyTorch |
| `intonly_vs_floatreq_exact_frac, y_pytorch_saturated_frac, n_outputs` | |

`headline/` (flat, ResNet-18 / pertensor / first conv layer): `arch, scheme, layer, type, M_real, M0, n_shift,
exact_match_frac, float_requant_exact_frac, max_lsb_diff, num_outputs, eq7_expanded_equals_direct`.
`report/placeholders.json` refers to this as `results/intarith.json: <key>`; `tools/fill_numbers.py` maps
that alias to `intarith_check.json: headline/<key>`.

## preds/  (per-image test predictions; ptq.py, qat.py, export_onnx.py)
* `preds/<arch>_labels.npy`: int8 (N,), ground-truth class ids of the test images in evaluation order.
* `preds/<arch>_<variant>.npy`: int8 (N, 2); column 0 = predicted class id, column 1 = 1 if correct.
  `<variant>` uses the benchmark.json names: `torch_fp32`, `torch_ptq_<scheme>` (ptq.py, 3 schemes),
  `torch_qat_<s>` (converted INT8), `torch_qat_fq_<s>` (fake-quant), `torch_qat_float_<s>` (QAT weights, float)
  (qat.py), and every ONNX variant name of onnx_verification.json (`fp32`, `ptq_ort_perchannel`, ...).

## stats.json  (src/stats.py, run by run_all.py after make_figures.py; keyed by `<arch>` plus `smoke`)
| key | meaning |
|---|---|
| `<arch>/n_test` | number of test images |
| `<arch>/accuracy/<variant>/{top1, n, n_correct, ci95_top1, ci_method}` | top-1 (%) with exact Clopper-Pearson 95% CI (%) |
| `<arch>/mcnemar/<a>__vs__<b>/{a, b, only_a_correct, only_b_correct, n_discordant, p_value, acc_diff_pp, significant_0.05}` | exact McNemar test (two-sided binomial on discordant pairs, p = 0.5); `acc_diff_pp` = top1(a) - top1(b). Pairs: every variant vs FP32 of the same runtime; `torch_ptq_<s>` vs `torch_qat_<s>`, `ptq_torch_<s>` vs `qat_torch_<s>`, `ptq_ort_<s>` vs `qat_torch_<s>` |

## latency_raw/  (src/benchmark.py)
`<arch>_<variant>_t<T>_b<B>.npy` (float64 ms, one value per timed iteration) and `<arch>_cuda_<fp32|fp16>_b<B>.npy`.

## Other files
* `run_all_timing.json`: `<arch>/<stage>/{seconds, returncode, smoke, finished}`.
* `logs/<stage>_<arch>.log`: full stdout+stderr of each stage (including warnings); `logs/run_all_console.txt` in `results_smoke/` is the console transcript of the smoke run.
* `errors/*.txt`: exact error text + traceback (`<arch>_qat_fq_raw_<s>_export.txt`, `<arch>_cuda_int8_probe.txt`, ...).
* `figures/`: `accuracy_vs_latency.png, variant_overview.png, model_size.png, speedup.png, calibration_ablation.png,
  training_curves.png, sensitivity_<arch>.png`, each also as `.pdf`. make_figures.py copies the PDFs used by
  `report/main.tex` (`accuracy_vs_latency, sensitivity_resnet18, sensitivity_mobilenet_v2, calibration_ablation,
  training_curves, model_size`) to `report/figures/`, **only for non-smoke results** (`--force-report-copy`
  overrides, `--no-report-copy` disables).

## Report placeholders
`report/placeholders.json` maps every macro to a file and key path above; `python tools/fill_numbers.py`
writes `report/numbers_filled.tex` and lists keys it could not resolve.
