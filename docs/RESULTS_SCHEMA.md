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

Quantization schemes (`<scheme>`, models.py): `perchannel`, `pertensor`, `pertensor_hist` (PTQ only) and
`paper` (added 8 Dec 2026: per-tensor affine, activations quint8 [0, 255] without reduce_range, weights qint8
[-127, 127]). QAT schemes: `perchannel`, `pertensor`, `paper`.

**Provenance (every result JSON, added 8 Dec 2026).** Each stage JSON carries `provenance` (for files keyed by
`<arch>` it is inside the arch record, e.g. `benchmark.json: <arch>/provenance`):
`provenance/{script, argv, args, code_hash, src_hash, git_commit, git_dirty, created}`. `code_hash` = sha256 (16 hex)
of the stage script plus every `src/` module it imports (transitively, `make_figures.py` excluded, CRLF/LF
insensitive); `src_hash` = same over all `src/*.py`; `git_commit` = `git rev-parse HEAD` (`null` if unavailable),
`git_dirty` = uncommitted changes under `src/` or `tools/`. `run_all.py --resume` compares `argv` (minus `--resume`)
and `code_hash` with the command it would run.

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
| `last_checkpoint, resumed_from_epoch, resume_note` | resumable state `checkpoints/<arch>_fp32_last.pth`; `resumed_from_epoch` = first epoch run after `--resume` (`null` = not resumed). After a resume `peak_gpu_mem_*` covers only the resumed session |
| `log[i]` | per epoch: `epoch, lr, train_loss, train_acc, val_acc, epoch_time_s, step_time_ms, steps` (same columns in the CSV) |
Report: FP32 baseline table, training-curve figure.

## ptq_<arch>.json  (src/ptq.py)
| key | meaning |
|---|---|
| `engine, calib_batches, calib_batch_size, calib_images, n_val, n_test` | default 16 x 32 = 512 calibration images |
| `fp32/test_top1, fp32/val_top1, fp32/state_dict_mb` | FP32 reference on CPU |
| `schemes/<scheme>/test_top1` | **headline PTQ accuracy** (`<scheme>` = `perchannel`, `pertensor`, `pertensor_hist`, `paper`) |
| `schemes/<scheme>/val_top1` | full val split (contains the calibration images, see `val_top1_note`) |
| `schemes/<scheme>/drop_vs_fp32` | `fp32/test_top1 - test_top1` |
| `schemes/<scheme>/calib_time_s, test_eval_time_s, state_dict_mb, checkpoint, qconfig` | |

## ablation_calibration_<arch>.json  (src/ptq.py)
| key | meaning |
|---|---|
| `eval_split` | `val` (default) or `test` |
| `eval_desc`, `n_eval` | default: `val[2048:5000]` = **2 952 images, disjoint from every calibration set** (largest = 64 x 32 = 2 048) |
| `fp32_top1` | FP32 top-1 on the same evaluation images |
| `results/<scheme>[i]/{calib_batches, calib_images, top1, calib_time_s}` | `<scheme>` in `perchannel, pertensor, paper`; i = 0..3 for 1, 4, 16, 64 batches of 32 |
Report: calibration-ablation figure `figures/calibration_ablation.png`.

## qat_<arch>_<scheme>.json / .csv  (src/qat.py, `<scheme>` = `perchannel`, `pertensor` or `paper`)
| key | meaning |
|---|---|
| `test_top1_int8` | **headline QAT accuracy** (converted INT8 model, CPU) |
| `test_top1_fakequant` | the fake-quant (prepared) model, CPU, observers disabled |
| `test_top1_qat_weights_float` | QAT-fine-tuned weights, BN folded, no quantization |
| `fp32_test_top1, drop_vs_fp32, best_epoch, best_val_int8, epochs` | model selection on val INT8 accuracy |
| `train_time_s` | includes per-epoch CPU INT8 conversion + val evaluation (`train_time_note`) |
| `mean_epoch_time_s, mean_step_time_ms, peak_gpu_mem_allocated_mb, max_memory_allocated_gb` | QAT runs in FP32 (no AMP) on GPU |
| `state_dict_mb_int8, hparams{batch_size, lr, wd, freeze_bn_epoch, freeze_observer_epoch, seed}, qconfig, checkpoints{fq,int8,last}` | `last` = resumable state after the latest epoch |
| `resumed_from_epoch` | first epoch run after `--resume` (`null` = not resumed) |
| `fp32_checkpoint_sha256` | sha256 of the `<arch>_fp32.pth` QAT started from; a `*_last.pth` made from a different FP32 checkpoint is never resumed |
| `log[i]` | `epoch, lr, train_loss, train_acc, val_acc_fakequant, val_acc_int8, bn_frozen, observers_frozen, epoch_time_s, step_time_ms` |

## onnx_verification.json  (src/export_onnx.py; top level keyed by `<arch>`)
`<arch>/opset, <arch>/engine, <arch>/n_test, <arch>/variants/<variant>/...`

Variants: `fp32`, `ptq_ort_perchannel`, `ptq_ort_pertensor`, `ptq_ort_perchannel_rr`, `ptq_torch_perchannel`,
`ptq_torch_pertensor`, `ptq_torch_paper`, `qat_torch_<s>` (s = perchannel/pertensor/paper), and the controls
`qat_fq_raw_<s>`, `qat_fakequant_<s>`, `qat_ort_static_<s>` (s = perchannel/pertensor only).
`<arch>/provenance` as described at the top.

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
| `preds_path` | per-image predictions of this ONNX variant (see `preds/` below); float16 logits in `logits/<arch>_<variant>.npy` |
| `qparams_path` | every non-FP32 variant: scales / zero-points of the graph's Q/DQ nodes, `qparams/<arch>_<variant>.json/.npz` |

## benchmark.json / benchmark.csv  (src/benchmark.py; JSON keyed by `<arch>`)
`<arch>/config/{threads, warmup, iters_b1, batch, iters_batch, engine, input, timer, bootstrap, smoke}`

`<arch>/variants/<variant>/` where `<variant>` is every ONNX variant with `status == ok` plus
`torch_fp32, torch_ptq_<s>, torch_qat_<s>` for s in `perchannel, pertensor, paper`:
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

`<arch>/env_at_run/{ac_power, battery_percent, power_plan}` (power state when the benchmark finished; the sanity
check warns if `ac_power` is false), `<arch>/provenance`.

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

Per scheme (`schemes/<scheme>/`, scheme in `pertensor, perchannel, paper`):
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

## intarith_check.json  (src/intarith_check.py; keyed by `<arch>` plus `headline`, `headline_add`)
`<arch>/engine, <arch>/n_images` (8 val images), `<arch>/schemes/<scheme>/<layer>/...` with `<scheme>` in
`pertensor, perchannel, paper` and layers = first ConvReLU after the stem (`layer1.0.conv1` for ResNet-18; `features.1.conv.0.0` for MobileNetV2,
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

**Residual additions** (added 8 Dec 2026): `<arch>/residual_add/<scheme>/adds/<module>/...` for every quantized
skip connection captured from the INT8 model on the same 8 images (`<module>` e.g. `layer1.0.add_relu` for
ResNet-18 = fused add+ReLU, `features.2.skip_add` for MobileNetV2 = plain add):
| key | meaning |
|---|---|
| `fused_relu, n_outputs, S_a, Z_a, S_b, Z_b, S_out, Z_out, left_shift` | inputs a, b and output quantization; `left_shift` = 20 |
| `M_a, M_b, M_out` | real multipliers: `M_a = S_a / (2 max(S_a,S_b))`, `M_b` likewise, `M_out = 2 max(S_a,S_b) / (2^20 S_out)` |
| `M0_a, n_a, M0_b, n_b, M0_out, n_out` | their Q31 fixed-point form M = M0 2^-31 2^-n |
| `intermediates_fit_int32` | every shifted / rescaled / summed value fits int32 |
| `intonly_vs_pytorch_exact_frac, intonly_vs_pytorch_max_lsb, intonly_vs_pytorch_hist_lsb` | gemmlowp integer-only ADD vs PyTorch quantized add |
| `floatref_vs_pytorch_exact_frac, floatref_vs_pytorch_max_lsb` | float32 dequantize-add-requantize reference (PyTorch's own algorithm) vs PyTorch |
| `intonly_vs_exactreal_exact_frac, pytorch_vs_exactreal_exact_frac` | both vs round_half_even of the exact real sum (float64) |
`<arch>/residual_add/<scheme>/summary/{n_adds, n_outputs, fused_relu_any, intonly_vs_pytorch_exact_frac (output-weighted),
intonly_vs_pytorch_max_lsb, floatref_vs_pytorch_exact_frac, floatref_vs_pytorch_max_lsb, all_intermediates_fit_int32}`.
`headline_add/` (flat, ResNet-18 preferred, scheme `pertensor`): `arch, scheme`, all summary keys,
`example_add, example_M_a, example_M_b, example_M_out, example_M0_out, example_n_out`, and `per_scheme/<scheme>/<summary keys>`.

## saturation_<arch>.json / saturation_<arch>.csv  (src/saturation_check.py; added 8 Dec 2026)
Question: does the CPU INT8 kernel (fbgemm, AVX2 without VNNI, `vpmaddubsw` int16 pair sums) saturate when
activations use the full uint8 range (`paper`) instead of 7 bits (`pertensor`)?
Setup: `eval_split` = `test[0:2000]` (`n_eval`), `pair_images` = 2, `fp32_top1` (same images), `engine`,
`torch_cpu_capability`, `definition/{...}` (text of every metric below), `provenance`.

`schemes/<scheme>/` (scheme in `paper, pertensor`):
| key | meaning |
|---|---|
| `acc_int8_pytorch` | top-1 of the PTQ INT8 model with PyTorch kernels (same images) |
| `acc_int8_exact_kernels` | same model, every Conv/Linear replaced by the exact (non-saturating) reference |
| `acc_gap_pp` | `acc_int8_exact_kernels - acc_int8_pytorch` = accuracy lost inside the kernel |
| `drop_vs_fp32_pytorch_pp, drop_vs_fp32_exact_pp, top1_agreement_pytorch_vs_exact, time_s` | |
| `summary/{n_layers, n_layers_with_gt1lsb, frac_outputs_diff, frac_outputs_gt1lsb, max_lsb, worst_layer, worst_layer_kind, worst_layer_frac_gt1lsb, worst_layer_max_lsb, pair_overflow_frac, pair_max_abs, n_layers_with_pair_overflow}` | over all Conv/Linear outputs; `frac_*` are fractions (0-1) |
| `layers[i]/{layer, type, kind, S3, Z3, input_zero_point, input_q_max, frac_inputs_gt127, n_outputs, n_diff, n_gt1lsb, frac_diff, frac_gt1lsb, max_lsb, mean_abs_lsb, max_abs_err_real, pair_sums, pair_overflow_frac, pair_max_abs}` | per layer, identical inputs: PyTorch output vs exact output; `max_abs_err_real = max_lsb * S3` |
Exact reference: `clamp(round_half_even((sum (q1-Z1)(q2-Z2) * S1 S2 + bias) / S3) + Z3)` in float64 (fbgemm's own
float requantization), so without saturation differences are at most 1 LSB (rounding ties). `pair_overflow_frac` is an
*estimate* (adjacent raw u8*s8 product pairs with |sum| > 32767, assuming K order kh, kw, input channel).
`frac_inputs_gt127`: reduce_range only shrinks the calibrated range; values above the calibration maximum still
quantize up to 255, so `pertensor` can also (rarely) saturate.
Flat headline keys (top level, for `<s>` in the schemes run): `<s>_acc_pytorch, <s>_acc_exact, <s>_acc_gap_pp,
<s>_frac_outputs_gt1lsb, <s>_max_lsb, <s>_n_layers_with_gt1lsb, <s>_pair_overflow_frac`.
CSV: one row per (scheme, layer) with the `layers[i]` columns. Figure: `figures/saturation.png` (all archs).
Logits: `logits/<arch>_satcheck_<scheme>_{pytorch,exact}.npy` (float16, first `n_eval` test images; no labels file of
their own: labels = first `n_eval` entries of `logits/<arch>_labels.npy`).

## bitwidth_<arch>.json / bitwidth_<arch>.csv  (src/bitwidth_sweep.py; added 8 Dec 2026)
Post-training fake quantization of the BN-folded FP32 model, weights x activations in `bits` = [4, 5, 6, 7, 8].
Activations per-tensor affine uint [0, 2^a-1]; weights `pertensor` = per-tensor affine int [-(2^(w-1)-1), 2^(w-1)-1]
(8 bits = the paper's [-127, 127]) or `perchannel` = per-channel symmetric, same range. MinMax ranges.
| key | meaning |
|---|---|
| `calib_images, calib_desc` | 512 = `val[0:512]` (16 x 32) |
| `n_eval, eval_desc` | **2000 = `val[2048:4048]`**, disjoint from calibration (same region as the calibration ablation) |
| `fp32_top1` | BN-folded FP32 on the same images |
| `top1/<granularity>[i][j]` | top-1 with weights = `bits[i]`, activations = `bits[j]` (`grid_layout`) |
| `weight_only_top1/<granularity>/<b>` | weights b bits, activations float |
| `act_only_top1/<b>` | activations b bits, weights float |
| `act_only_minus_weight_only_pp/<b>` | > 0: lowering weights to b bits hurts more than lowering activations |
| `summary/<granularity>/{w8a8, w7a7, w8a8_minus_w7a7_pp, w4a8, w8a4, acc_a_low_minus_w_low_pp/<b>, weights_more_sensitive_all_bits, weights_more_sensitive_count, mean_drop_by_w_bits/<b>, mean_drop_by_a_bits/<b>}` | `acc_a_low_minus_w_low_pp/<b>` = top1(W8,Ab) - top1(Wb,A8) |
| `headline/{granularity (= pertensor), w8a8, w7a7, w8a8_minus_w7a7_pp, w4a8, w8a4, weights_more_sensitive_all_bits, weights_more_sensitive_count, weight_only_lowest_bits_top1, act_only_lowest_bits_top1}` | flat keys for the report |
| `rows[i]/{granularity, w_bits, a_bits, top1, drop_pp}` | every configuration (same as the CSV; 32 = float) |
| `scheme, device, time_s, provenance` | |
Figure: `figures/bitwidth_<arch>.png/.pdf` (heatmaps + weight-only vs activation-only curves; copied to the report).

## preds/  (per-image test predictions; ptq.py, qat.py, export_onnx.py)
* `preds/<arch>_labels.npy`: int8 (N,), ground-truth class ids of the test images in evaluation order.
* `preds/<arch>_<variant>.npy`: int8 (N, 2); column 0 = predicted class id, column 1 = 1 if correct.
  `<variant>` uses the benchmark.json names: `torch_fp32`, `torch_ptq_<scheme>` (ptq.py, 4 schemes),
  `torch_qat_<s>` (converted INT8), `torch_qat_fq_<s>` (fake-quant), `torch_qat_float_<s>` (QAT weights, float)
  (qat.py), and every ONNX variant name of onnx_verification.json (`fp32`, `ptq_ort_perchannel`, ...).

## logits/  (added 8 Dec 2026; same writers as preds/)
* `logits/<arch>_labels.npy`: int64 (N,), test labels in evaluation order (same order as preds/).
* `logits/<arch>_<variant>.npy`: float16 (N, 10) raw test logits of every variant that has a preds/ file
  (plus the saturation-check files described above). Re-analysis without models: notebook section 11.

## qparams/  (src/qparams.py; added 8 Dec 2026)
`qparams/<arch>_<variant>.json` (readable summary) + `.npz` (full arrays, keys `"<module or tensor>|<field>"`).
* PyTorch INT8 models (`torch_ptq_<scheme>` from ptq.py, `torch_qat_<scheme>` from qat.py): `kind = pytorch`,
  `scheme, checkpoint, n_layers`, `layers/<module>/{type, out_scale, out_zero_point, weight_dtype, weight_qscheme,
  weight_int_min, weight_int_max, weight_shape, weight_scale, weight_zero_point, bias_abs_max}` (scale / zero-point
  scalar for per-tensor, `{n, min, median, max}` for per-channel with the full array in the npz), Quantize and
  QFunctional modules with `out_scale, out_zero_point`; `observers/<module>.activation_post_process/{type, observer,
  dtype, qscheme, quant_min, quant_max, reduce_range, min_val, max_val, scale, zero_point}` (PTQ: calibrated
  observers; QAT: fake-quant modules incl. weight fake-quant).
* ONNX variants (`<variant>` = onnx_verification names except `fp32`): `kind = onnx_qdq`, `onnx_path, n_qdq`,
  `tensors/<tensor>|<op>/{op, tensor, scale, zero_point, zp_dtype, axis, is_initializer_input}`.

## sanity.json  (src/sanity_check.py; added 8 Dec 2026)
`updated, results_dir, smoke, thresholds/{min_fp32, drop_investigate, drop_bug, agree_warn, agree_fail, size_ratio,
intarith_min, bitwidth_tol, mono_tol}`, `summary/{PASS, WARN, FAIL, SKIP, INFO}` (counts),
`by_stage/<arch>/<stage>` (worst status), `checks[i]/{arch, stage, check, status, message, value, threshold, label}`.
`<arch>` = `_all` for global checks (expected files, figures, report placeholders); stages `train, ptq, qat_<s>,
export, bench, sens, intarith, sat, bitwidth, final`. Rows of a re-checked (arch, stage) replace the old ones.

## manifest.json  (src/manifest.py, last step of run_all.py; regenerated by tools/pack_artifacts.py)
`created, results_dir, ckpt_dir, git_commit, git_dirty, src_hash, env` (copy of env.json), `run_all_timing`,
`stages/<arch>/<result json stem>` (= that file's provenance), `totals/<kind>/{n, bytes}`, `n_files`,
`files[i]/{path (relative to the project root), kind (checkpoint|onnx|result|array|figure|log|other), size_bytes, sha256}`.

## stats.json  (src/stats.py, run by run_all.py after make_figures.py; keyed by `<arch>` plus `smoke`, `provenance`)
| key | meaning |
|---|---|
| `<arch>/n_test` | number of test images |
| `<arch>/accuracy/<variant>/{top1, n, n_correct, ci95_top1, ci_method}` | top-1 (%) with exact Clopper-Pearson 95% CI (%) |
| `<arch>/mcnemar/<a>__vs__<b>/{a, b, only_a_correct, only_b_correct, n_discordant, p_value, acc_diff_pp, significant_0.05}` | exact McNemar test (two-sided binomial on discordant pairs, p = 0.5); `acc_diff_pp` = top1(a) - top1(b). Pairs: every variant vs FP32 of the same runtime; `torch_ptq_<s>` vs `torch_qat_<s>`, `ptq_torch_<s>` vs `qat_torch_<s>`, `ptq_ort_<s>` vs `qat_torch_<s>` (s incl. `paper`); `torch_ptq_pertensor` vs `torch_ptq_paper`, `torch_qat_pertensor` vs `torch_qat_paper`, `ptq_torch_pertensor` vs `ptq_torch_paper` (isolates full-range activations / saturation); `torch_qat_fq_<s>` vs `torch_qat_<s>` (QAT simulated graph vs its converted INT8 model, PyTorch, s = perchannel/pertensor/paper); `ptq_ort_perchannel` vs `ptq_ort_perchannel_rr` (ORT reduce_range) |
| `<arch>/mcnemar/satcheck_<s>_exact__vs__satcheck_<s>_pytorch/{..., n_images, subset, acc_a, acc_b, top1_agreement}` | same test for the saturation check (s = `paper`, `pertensor`): exact-reference kernels (a) vs PyTorch INT8 kernels (b) on the same PTQ model, from `logits/<arch>_satcheck_<s>_{exact,pytorch}.npy` on `subset` = test[0:`n_images`] (2,000 images); `acc_a`/`acc_b` = top-1 (%) on that subset, `top1_agreement` = % of images with the same predicted class. Fields as above |

## macs.json  (src/count_macs.py; added 8 Dec 2026; not run by run_all.py, graph-only, ~10 s on CPU)
| key | meaning |
|---|---|
| `gmac_per_image/{resnet18_cifar32, mobilenet_v2_cifar32, resnet18_imagenet224, resnet50_imagenet224}` | GMAC per image (batch 1; CIFAR models of src/models.py at 32x32, torchvision ImageNet models at 224x224); `macs_per_image/...` = the same in MAC |
| `imagenet_train_images`, `cifar_train_images` | 1,281,167 (ILSVRC-2012 train) and 45,000 (our CIFAR-10 train split) |
| `train_image_ratio_imagenet_over_cifar` | 1,281,167 / 45,000 (about 28.5x) |
| `resnet18_imagenet_over_cifar_per_image` / `_per_epoch` | ResNet-18 ImageNet-224 / CIFAR-32 MACs (about 3.27x); times the image ratio (about 93x per epoch) |
| `resnet50_imagenet_over_resnet18_cifar_per_image` / `_per_epoch` | ResNet-50 ImageNet-224 vs our ResNet-18 CIFAR (about 7.4x per image, about 210x per epoch) |
| `method`, `torch_version`, `torchvision_version`, `provenance` | how it was counted |

## latency_raw/  (src/benchmark.py)
`<arch>_<variant>_t<T>_b<B>.npy` (float64 ms, one value per timed iteration) and `<arch>_cuda_<fp32|fp16>_b<B>.npy`.

## Other files
* `run_all_timing.json`: `<arch>/<stage>/{seconds, returncode, smoke, finished}` (+ `skipped_at` when `--resume` skipped it).
* `logs/sanity_<stage>_<arch>.log, logs/sanity_all.log, logs/manifest.log, logs/figures.log, logs/stats.log`.
* `logs/<stage>_<arch>.log`: full stdout+stderr of each stage (including warnings); `logs/run_all_console.txt` in `results_smoke/` is the console transcript of the smoke run.
* `errors/*.txt`: exact error text + traceback (`<arch>_qat_fq_raw_<s>_export.txt`, `<arch>_cuda_int8_probe.txt`, ...).
* `figures/`: `accuracy_vs_latency.png, variant_overview.png, model_size.png, speedup.png, calibration_ablation.png,
  training_curves.png, sensitivity_<arch>.png, bitwidth_<arch>.png, saturation.png`, each also as `.pdf`. make_figures.py
  copies the PDFs used by the report (`accuracy_vs_latency, sensitivity_resnet18, sensitivity_mobilenet_v2,
  calibration_ablation, training_curves, model_size, bitwidth_resnet18, bitwidth_mobilenet_v2, saturation`) to
  `report/figures/`, **only for non-smoke results** (`--force-report-copy` overrides, `--no-report-copy` disables).
  Every figure is built from results/ only (no checkpoint needed). Report figures are drawn at their print size
  (single column 3.5 in: accuracy_vs_latency, model_size, calibration_ablation, training_curves; double column
  7.16 in: sensitivity_*, bitwidth_*, saturation), in Bahasa Indonesia with a decimal comma, Times New Roman
  (TrueType embedded), colour = scheme (FP32 grey, pc blue, pt orange, mk aqua), marker = method (FP32 square, PTQ
  circle, QAT triangle). accuracy_vs_latency and model_size show only the report's main variants (FP32, PTQ-pc,
  PTQ-pc-rr, PTQ-pt, PTQ-mk, QAT-pc, QAT-pt, QAT-mk; ORT, batch 1, 1 thread); `variant_overview` and `speedup` keep
  every variant (notebook only).
* Checkpoints (not in results/): `checkpoints/<arch>_fp32.pth`, `<arch>_fp32_last.pth` (resumable),
  `<arch>_ptq_<scheme>_int8.pth`, `<arch>_qat_<scheme>_{fq,int8,last}.pth`, `onnx/<arch>_<variant>.onnx`.

## Report placeholders
`report/placeholders.json` maps every macro to a file and key path above; `python tools/fill_numbers.py`
writes `report/numbers_filled.tex` and lists keys it could not resolve.
