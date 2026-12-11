# AI-tool audit log (E1 Quantization & ONNX)

The code in `src/` was written with an AI coding assistant (Claude, operating as a coding agent in this
repository on 6-7 Dec 2026) under the student's direction. This log records every **real** problem that came
up while building and smoke-testing the pipeline: what was seen, how it was diagnosed (exact error text where
there was one), and what was changed. Nothing here is invented; where an item is "read in source code, not hit
at runtime" it says so. Items are ordered roughly by importance for the report.

Legend: **[AI]** = the assistant's own wrong assumption or bug; **[LIB]** = library/platform behaviour that the
assistant had to discover; **[ENV]** = Windows / tooling issue.

---

### 1. [LIB][AI] Naive ONNX export of the QAT model fails (fused fake-quant op)
* **Symptom.** `torch.onnx.export(prepared_qat_model, ..., opset_version=17, dynamo=False)` on the model returned
  by `torch.ao.quantization.prepare_qat` (eval mode, CPU, observers disabled - all the usual pitfalls handled):
  ```
  torch.onnx.errors.UnsupportedOperatorError: Exporting the operator 'aten::fused_moving_avg_obs_fake_quant'
  to ONNX opset version 17 is not supported.
  ```
* **Diagnosis.** The default QAT qconfig in PyTorch 2.x (`get_default_qat_qconfig(..., version=1)`) uses
  `FusedMovingAvgObsFakeQuantize`, whose forward always calls the fused observer+fake-quant kernel, even when the
  observer is disabled. The assistant's initial plan ("FakeQuantize becomes QuantizeLinear/DequantizeLinear on
  export") assumed the older non-fused `FakeQuantize`. Confirmed in a prototype before writing `export_onnx.py`.
* **Fix.** (a) The failing export is still attempted on every run and logged as an expected failure
  (`results*/errors/<arch>_qat_fq_raw_<scheme>_export.txt`, `onnx_verification.json: <arch>/variants/qat_fq_raw_<scheme>`);
  (b) `models.FixedFakeQuant` replaces every fake-quant module by plain `fake_quantize_per_{tensor,channel}_affine`
  with frozen scale/zero-point (exportable); (c) the deployable QAT model is the **converted** INT8 model exported
  through PyTorch's quantized-op symbolics (`qat_torch_<scheme>`), which ORT fuses to `QLinearConv`.

### 2. [LIB] Fake-quant graph exported, but ORT rejects it: scale is not a scalar
* **Symptom.** Prototype with the non-fused qconfig (`version=0`): export succeeded, but creating the ORT session failed:
  ```
  [ONNXRuntimeError] : 1 : FAIL : Node (/layer1/layer1.0/Add) Op (QLinearAdd) [TypeInferenceError]
  Scale and Zero-point must be a scalar
  ```
* **Diagnosis.** `FakeQuantize.scale` is a shape-`[1]` tensor, so the exporter emits 1-element tensors; ORT's QDQ
  fusion turns the skip-add into `QLinearAdd`, whose type inference requires rank-0 scale/zero-point.
* **Fix.** `FixedFakeQuant` passes per-tensor scale/zero-point as Python scalars (`float(...)`, `int(...)`), giving
  rank-0 ONNX constants. Verified: session creation succeeds, logits match PyTorch fake-quant.

### 3. [LIB] "Q/DQ nodes in the graph" is not "INT8 execution"
* **Symptom.** The fixed fake-quant QAT graph runs, but is *slower* than FP32 (smoke benchmark, ResNet-18,
  1 thread, batch 1: `qat_fakequant_perchannel` 25.9 ms vs `fp32` 20.2 ms).
* **Diagnosis.** Dumped the graph ORT actually executes (`SessionOptions.optimized_model_filepath`) and counted ops:
  `{'Conv': 20, 'Div': 20, 'BatchNormalization': 20, 'Clip': 30, 'QuantizeLinear': 22, 'DequantizeLinear': 43,
  'QLinearAdd': 8, ...}` - zero `QLinearConv`. The QAT `ConvBn` modules keep BN folding *in the graph*
  (`conv(x, fq(W*s)) / s + b -> BatchNorm`), so the Q->DQ->Conv->Q pattern ORT needs is broken and convolutions run in FP32.
* **Fix / evidence.** Every verification record now stores the post-optimisation op histogram and a derived
  `executes_int8` flag (`onnx_utils.optimized_op_counts`). The converted-model export (`qat_torch_*`) gives
  `QLinearConv: 20, QLinearAdd: 8, QGemm: 1` for ResNet-18 (52 `QLinearConv` for MobileNetV2).

### 4. [LIB] Quantized PyTorch model on CUDA crashes the interpreter (no exception)
* **Symptom.** `q_model.to("cuda")` returns without error; the first forward kills the process.
  Bash: `Segmentation fault ... EXIT 139`; Windows child process return code `3221225477` (`0xC0000005`,
  access violation). Isolated: `torch.quantize_per_tensor` works on CUDA, the crash happens in the first
  quantized conv (`ConvReLU2d`).
* **Side effect on debugging.** In the first prototype all `print` output was lost because stdout was block-buffered
  when the process died; re-running with `python -u` revealed the last successful line.
* **Fix.** `benchmark.py` runs the INT8-on-CUDA attempt in a **child process** (`--probe-cuda-int8`) and records
  return code, hex code and an interpretation in `benchmark.json: <arch>/gpu_context/cuda_int8_probe`; full output
  in `results*/errors/<arch>_cuda_int8_probe.txt`. The assistant's original plan ("try/except and log the error")
  would not have worked because no Python exception is raised.

### 5. [LIB] ORT U8S8 per-channel PTQ loses accuracy on this AVX2 CPU (saturation)
* **Symptom.** Diagnostic run (ResNet-18 trained only 3 epochs, scratch directory, *not* the reported results):
  FP32 ONNX top-1 81.20 %; ORT `quantize_static` per-channel (QUInt8 act / QInt8 weights, as in the course starter
  and the spec) 79.54 % with only 93.67 % top-1 agreement with FP32; the same model with `reduce_range=True`
  81.17 % (99.24 % agreement); per-tensor 80.92 %.
* **Diagnosis.** Ryzen 9 6900HS is Zen 3: AVX2 but no VNNI (`torch.backends.cpu.get_cpu_capability() == 'AVX2'`).
  ORT/MLAS (like fbgemm) uses `vpmaddubsw` for u8 x s8, which adds two u8*s8 products into a saturating int16
  (2 x 255 x 127 = 64 770 > 32 767). Per-channel weights use the full int8 range in every channel, so they saturate
  more often than per-tensor weights. PyTorch's x86 qconfig avoids this with `reduce_range=True` (7-bit activations).
* **Fix.** Kept the spec's configuration as the main ORT variant and added the diagnostic variant
  `ptq_ort_perchannel_rr`; both are exported, verified and benchmarked so the report can show the effect on the real models.

### 6. [AI] `channels_last` "optimisation" made training 3.5-8.7x slower
* **Symptom.** First diagnostic FP32 run: ~64 s per ResNet-18 epoch, which would make 30 epochs ~32 min (target <=20).
* **Diagnosis.** Measured GPU-only training throughput (batch 128, AMP, synthetic data):
  ResNet-18 741 img/s with `channels_last` vs 2 643 img/s without; MobileNetV2 320 vs 2 778 img/s.
  The DataLoader was not the bottleneck (2 workers: 7 361 img/s; 4: 14 237; 6: 19 074).
  The assistant had enabled `channels_last` by default on the general rule "NHWC is faster for AMP on Ampere",
  without measuring on 32x32 inputs.
* **Fix.** `channels_last` is now opt-in (`--channels-last`), default contiguous. Throughput numbers kept in README.

### 7. [AI] Deterministic-algorithms flag flooded the CPU quantization logs
* **Symptom.** `ptq.py` printed, for every quantized op call:
  `Warning: quantized_resize_cpu_ does not have a deterministic implementation, but you set
  'torch.use_deterministic_algorithms(True, warn_only=True)'.`
* **Fix.** `common.seed_everything(..., deterministic_algorithms=False)` by default; the flag is only switched on
  inside the GPU training loops of `train_fp32.py` and `qat.py` and switched off for CPU INT8 conversion/evaluation.

### 8. [AI] Bug in the GPU FP16 benchmark (in-place `.half()`)
* **Symptom.** `RuntimeError: Input type (torch.cuda.FloatTensor) and weight type (torch.cuda.HalfTensor) should be the same`
* **Diagnosis.** `for prec, mm, cast in (("fp32", m, ...), ("fp16", m.half(), ...))` - the tuple is built before
  the loop, and `nn.Module.half()` converts **in place**, so the FP32 measurement ran on an FP16 model with FP32 input.
* **Fix.** Convert inside the loop after the FP32 measurement (`mm = m.to(cast)`).

### 9. [ENV] Windows `spawn` + DataLoader workers from a script piped on stdin hangs
* **Symptom.** A throughput test fed to `python -` (heredoc) never progressed; the child processes printed
  `OSError: [Errno 22] Invalid argument: 'C:\\Users\\...\\src\\<stdin>'` (from `multiprocessing.spawn._fixup_main_from_path`).
* **Diagnosis.** On Windows, DataLoader workers are spawned and must re-import `__main__` from a file.
* **Fix.** Test scripts are files; all entry points in `src/` are guarded by `if __name__ == "__main__":`;
  `--num-workers` defaults to 2 and evaluation/calibration use in-memory tensors (no workers at all).

### 10. [AI] Misleading verification numbers on the smoke models
* **Symptom.** In the first smoke run, the converted QAT model exported to ONNX agreed with the PyTorch INT8 model on
  only 77-88 % of test images, which looked like an exporter bug.
* **Diagnosis.** Smoke models (1 epoch, ~10-20 % accuracy) have nearly tied logits, so 1-LSB differences flip the
  arg-max. Checked on the regenerated smoke ResNet-18 QAT model (1 000 test images): the output quantization step
  of `fc` is 0.4806, 58.4 % of images have an *exact* tie between the two largest INT8 logits (median 5 distinct
  logit values per image), 14.1 % of predictions disagree, every disagreeing image has a top-2 margin <= 1 LSB, and
  max |logit diff| = 0.4806 = exactly 1 LSB. On the 3-epoch diagnostic ResNet-18 the same comparison gave 99.09 % agreement (PTQ: 99.28 %),
  max |logit diff| 0.23-0.47.
* **Status.** Not a bug. Remaining ~1 % disagreement between PyTorch fbgemm and ORT for *identical* quantization
  parameters is real and is reported, not hidden; likely causes (not individually proven): int32 bias rounding
  in the exported graph vs float bias in fbgemm, and rounding in `QLinearAdd` / `QLinearGlobalAveragePool`.
  The smoke-test subsets were enlarged (4 096 train, 1 024 val, 1 000 test) to make smoke numbers less degenerate.

### 11. [LIB] fbgemm requantizes in float, not with the paper's fixed-point multiplier
* **Observation (intarith_check.py).** On the smoke ResNet-18 (`layer1.0.conv1`), the pure-integer pipeline
  (int32 accumulation, int32 bias, `SaturatingRoundingDoublingHighMul` + `RoundingDivideByPOT`) matched PyTorch on
  99.95-99.96 % of outputs with max 1 LSB; a float requantization reference (`rint((acc*S1*S2 + bias)/S3) + Z3`)
  matched 100.00 %. The paper's eq. 7-8 expansion with zero-point terms was bit-identical to the direct sum.
* **Consequence.** Reported as expected 1-LSB behaviour, explained in the script docstring.

### 12. [LIB] Read in source, not hit at runtime: 7-bit activations and the ONNX exporter
`torch/onnx/symbolic_opset10.py` rejects fake-quant with `(quant_min, quant_max) == (0, 127)` (reduce_range) and
opset 13 inserts a `Clip` between Q and DQ. Exporting *converted* models avoids this (their quint8 tensors keep
the 0..255 dtype range). Recorded because an `opset < 13` export of the fake-quant graph would fail.

### 13. [LIB] Benign warnings seen in the logs (checked, not fixed)
* `UserWarning: Detected call of lr_scheduler.step() before optimizer.step()` - first AMP step is skipped by
  `GradScaler` when the initial loss scale overflows; the LR schedule is shifted by one iteration.
* `UserWarning: must run observer before calling calculate_qparams. Returning default scale and zero point`
  (MobileNetV2 PTQ) - the `skip_add` FloatFunctional exists in every `QuantizableInvertedResidual`, but is only
  called in blocks with a residual connection, so its observer never sees data. It is never used at inference.
* `UserWarning: Please use quant_min and quant_max ... reduce_range will be deprecated` (PyTorch qconfigs).
* `UserWarning: TypedStorage is deprecated` when `torch.load`-ing quantized state_dicts.
* `TracerWarning: Converting a tensor to a Python number might cause the trace to be incorrect` from
  `FixedFakeQuant.forward` during ONNX export - intended: the frozen per-tensor scale/zero-point *should* be baked
  into the graph as constants (that is what fixes item 2).

### 14. [ENV] PowerShell 5.1 and native stderr
Running `python ... 2>&1` inside PowerShell 5.1 wraps every stderr line (here: Python warnings) in a
`NativeCommandError` and reports failure (`Exit code 5`) even when Python exits normally. Long-running commands
were therefore executed through Git Bash or with output redirected to log files (`run_all.py` writes
`results*/logs/*.log` itself).

### 15. [LIB] Optional ReLU6 MobileNetV2 (`--act relu6`): converted INT8 model is not exportable
* **Symptom.** Standalone test (scratch script, random weights): PTQ/QAT in PyTorch work (ReLU6 becomes
  `nnq.ReLU6`, 35 modules), but exporting the converted model fails:
  `torch.onnx.errors.UnsupportedOperatorError: Exporting the operator 'quantized::relu6' to ONNX opset version 17 is not supported.`
* **Diagnosis.** torchvision's quantizable MobileNetV2 replaces ReLU6 by ReLU precisely because eager mode cannot fuse
  Conv+BN+ReLU6; keeping ReLU6 leaves a standalone quantized op without an ONNX symbolic.
* **Status.** The FP32 graph (ReLU6 -> `Clip`, 35 nodes) quantizes fine with ORT `quantize_static`
  (64 INT8 kernel nodes, no float Conv), and the QAT fake-quant export works. With `--act relu6`,
  `export_onnx.py` logs the `ptq_torch_*` / `qat_torch_*` failures to `results/errors/` and continues.
  The relu6 variant is optional and not part of the default run.

### 16. Course starter code (`IF5152/deployment-edge-ai/utils.py`) - observed while reading, not AI-generated
`export_to_onnx` is defined twice; the first definition contains, after `torch.onnx.export(...)`, a fragment of
the synthetic-image code from `ensure_sample_images` that references undefined names (`count`, `out_dir`, `paths`).
It is dead code only because the second definition overrides the first, and `ensure_sample_images` returns
`None` when CIFAR-10 is not present. Our pipeline does not reuse that file.

---

## Code review findings

A separate review pass (8 Dec 2026, AI reviewer agent reading `src/`, `tools/` and the notebook builder,
each candidate finding checked with a small script before it was accepted) found the items below.

### R1. [AI] Integer-only requantization was wrong for multipliers M >= 1 (latent)
* **Symptom.** `intarith_check.quantize_multiplier` returns a *negative* shift n when M = S1 S2 / S3 >= 1, and
  `rounding_divide_by_pot` was then called with a negative exponent. Synthetic check: M = 1.5, acc = 1000 gave
  **1** instead of 1500 (M = 0.3 gave the correct 300).
* **How found.** Reading the gemmlowp port against TFLite's `MultiplyByQuantizedMultiplier`, then the synthetic
  check above. Not triggered by the reported layers (all smoke layers have M between 2.4e-4 and 7.8e-3), so the
  published smoke numbers were unaffected.
* **Fix.** New `requantize_fixed_point()`: a negative n is applied as a left shift *before*
  SaturatingRoundingDoublingHighMul, RoundingDivideByPOT only gets exponents >= 0 (TFLite convention).
  Check: M = (1.5, 0.3, 0.75, 2.0) on acc = (1000, 1000, -1001, 7) -> (1500, 300, -751, 14), as expected.

### R2. [AI] "Same scheme" comparison between ORT and PyTorch per-tensor PTQ was not the same scheme
* **Symptom.** `ptq_ort_pertensor` is labelled per-tensor like PyTorch `pertensor`, and
  `agreement_vs_torch_ptq_same_scheme` compares the two. But ORT `quantize_static` defaults to
  `WeightSymmetric=True` for QInt8 weights: all 53 int8 weight zero-points in the smoke
  `mobilenet_v2_ptq_ort_pertensor.onnx` are 0, whereas PyTorch `pertensor` uses per-tensor *affine* weights.
  Likewise ORT `reduce_range=True` means 7-bit **weights**, PyTorch `reduce_range` means 7-bit activations.
* **How found.** Reading the ORT defaults, then inspecting the zero-point initializers of the exported model.
* **Fix.** Behaviour unchanged (ORT defaults kept); `onnx_verification.json` now records
  `weight_symmetric: true, activation_symmetric: false` for every ORT variant, and the difference is
  documented in `docs/RESULTS_SCHEMA.md`, so the report must not call the two "identical schemes".

### Checked and found correct (no change)
Calibration and model selection never touch the test set (PTQ/ORT calibration = `val[0:k*32]`, the calibration
ablation and the sensitivity ablation are scored on val images disjoint from calibration, QAT selects on val INT8);
split generator, DataLoader generator and worker seeding; QAT BN freeze survives `model.train()` (`_ConvBnNd.train`
respects `freeze_bn`) and observers stay disabled through the fake-quant evaluation; qconfigs really are
per-tensor/per-channel as named (observer `qscheme` printed); the one-layer-FP32 ablation leaves exactly that layer as
a float `nni.ConvReLU2d` between `DeQuantize`/`Quantize` after `convert()`; `srdhm` and `rounding_divide_by_pot`
match gemmlowp, including negative values (-5, -6, -7 >> 2 -> -1, -2, -2).

## Round 3 (8 Dec 2026): `paper` scheme, saturation, bit sweep, residual add, artifacts, resume, sanity check

New features (approved by the student): the `paper` scheme (full uint8 activations, weights in [-127, 127]) in
PTQ/QAT/ONNX/benchmark/sensitivity/intarith/stats; `saturation_check.py`; `bitwidth_sweep.py`; pure-integer residual
add in `intarith_check.py`; float16 logits and `qparams/` for every variant; `*_last.pth` checkpoints + `--resume` in
train_fp32/qat; provenance (argv, code hash, git commit) in every JSON; `run_all.py --resume/--stop-on-fail`;
`manifest.py`, `tools/pack_artifacts.py`, `sanity_check.py`. Real problems that came up in this round:

### 17. [AI/ENV] Python code written through a Bash heredoc broke on the `\r\n` escape
* **Symptom.** `SyntaxError: unterminated string literal` in `src/common.py` line 255 after adding `_hash_files`.
  The literal `b"\r\n"` written through a heredoc in the Bash tool became real CR/LF characters in the file.
* **Fix.** The line was rewritten with the Write tool (a small script file) and checked with `sed -n`.
  Since then, code containing backslashes is only written with the Write/Edit tools.

### 18. [AI] Test output written outside the project folder
* **Symptom.** A quick test `intarith_check.py --results-dir ../../scratch_e1`, run from `src/`, created the folder
  `C:\Users\ASUS\comvis\scratch_e1` (outside `final-project-2`, breaking the working boundary).
* **Fix.** The folder was deleted right away (it held only that test's output). Later tests used the session
  scratchpad.

### 19. [AI] Saturation / bit sweep could not be validated on a properly trained model
* A 4-epoch diagnostic run (ResNet-18, to the scratchpad) meant to show saturation and bit-sweep numbers on a
  non-degenerate model was **refused by the permission guard** (it counted as non-smoke training, which the agent was
  not allowed to start). As a result `saturation_check.py` and `bitwidth_sweep.py` were only tested on smoke models
  (accuracy around 10-25 %). The logic was tested (see 20), but the size of the effect on the 60-epoch models only
  became visible in the full run.

### 20. [LIB] `reduce_range` does not fully prevent fbgemm saturation (finding, not a bug)
* **Symptom.** On the smoke ResNet-18, the `pertensor` scheme (7-bit activations) also has some outputs that differ
  by > 1 LSB from the exact reference (4 of 21 layers, at most 29 LSB, about 3e-7 of all outputs). The `paper` scheme
  is affected far more often (14/21 layers, 2.5e-4 of outputs, at most 39 LSB, worst in `conv1` with input
  zero-point 123).
* **Explanation (checked).** The affected layer inputs contain uint8 values > 127 (`input_q_max = 255`).
  `reduce_range` only shrinks the *calibration* range to [0, 127]; values above the calibrated maximum are still
  quantized up to 255 (quint8 clamp), so u8 x s8 pairs can still exceed int16. A difference > 1 LSB cannot come from
  requantization rounding (float32 vs float64 differ by at most 1 LSB), and the exact reference matches PyTorch on
  > 99.99 % of outputs, so the formula is right.
* **Action.** `saturation_check.py` now also records `frac_inputs_gt127` per layer, defined in
  `docs/RESULTS_SCHEMA.md`, so the report does not claim that `reduce_range` "removes" saturation.

### 21. [ENV] The `results_smoke/` folder could not be moved before the smoke rerun
* `mv results_smoke ...` failed with `Permission denied` (a file was locked by another process on Windows).
  The smoke run was written over the old folder, so files with the same names were overwritten. Old files whose
  names are no longer produced may remain. `stats.py` already skips `preds/` files whose length does not match.

### 22. [AI] `--resume` continued QAT from a checkpoint built on an old FP32 model
* **Symptom.** In the staged-run test (step 1 retrains FP32, step 2 `run_all --resume`), the QAT stage was indeed
  rerun (newer FP32), but `run_all` passed `--resume` on and `qat.py` loaded `*_qat_<scheme>_last.pth` from the
  previous run: "resumed ... at epoch 3". That QAT result came from FP32 weights that had already been replaced, and
  nothing warned about it.
* **Fix.** (a) `qat.py` stores the sha256 of the FP32 checkpoint in `*_last.pth` (and `fp32_checkpoint_sha256` in
  `qat_<arch>_<scheme>.json`). If the sha256 does not match, the old state is ignored with a `WARN` message and
  training starts from epoch 1. (b) `run_all` does not pass `--resume` to train/qat when a stage is rerun because an
  upstream stage changed. The staged test was repeated after the fix (see below).

### Resume test (bit-exact)
`train_fp32.py` and `qat.py` (`paper` scheme) at smoke size with `--num-workers 0`, 2 epochs: an uninterrupted run vs
`--stop-after-epoch 1` followed by `--resume`. Per-epoch loss and test accuracy are identical (`==` comparison of the
float values in the JSON). With `--num-workers > 0`, resumed results are not bit-identical because the augmentation
workers are recreated and reseeded; this is documented in the README and the docstrings.

### Round 3 verification (smoke, 8 Dec 2026)
* Full `run_all --smoke`: every stage returncode 0 (26.8 min; slow laptop, smoke timing is not representative).
  Final sanity: PASS 155, WARN 11 (all ONNX vs PyTorch agreements of 79-95 %, caused by tied logits on smoke
  models), FAIL 0. Placeholder dry run: 368 filled, 8 not (calibration-ablation points 16/64 that smoke does not have).
* Staged run after the fix for item 22: (1) `--archs resnet18 --stages train_fp32 --stop-on-fail` (1.5 min);
  (2) `--resume --stop-on-fail`: every downstream ResNet-18 stage reran, the old QAT `*_last.pth` was rejected with
  `WARN` (24.8 min, because the `common.py` change also triggered MobileNetV2); (3) `--resume`: 22/22 stages SKIPPED
  (0.7 min).
* Re-analysis without checkpoints (`checkpoints_smoke/` renamed): `make_figures`, `stats`, `fill_numbers`, and the
  notebook (35 cells, 0 errors, 11 figures) ran. `sanity_check` without flags gave 22 FAIL "checkpoint missing", so
  `--results-only` was added (missing checkpoint -> SKIP; result 0 FAIL).
* `tools/pack_artifacts.py --smoke --results-only`: 509 files, 5.9 MB, clean `testzip`.

## Student's role (reconstructed on 11 Dec 2026 from the 6-9 Dec session transcripts and the git history)

This section was added because the log above only records the agents' work. Every item below comes from the
student's messages in the project session transcripts or from the commits that followed them. Dates are in WIB
(UTC+7; transcript timestamps are UTC and were converted, so they line up with the commit times). The student states
that they read the paper and followed the five phases of the assignment workflow.

* **6 Dec.** Chose track E1 and the paper, set the division of work between agents (code, report, content
  validation, language, logic), and asked for a separate *code review* subagent. That subagent later found R1.
* **8 Dec morning (before the 08:02 commit).** Asked twice whether any part of the paper was missing from the code
  and questioned the number of training epochs. Rejected three deviations the agent had accepted (no quantization
  delay, weights in [-128, 127], 7-bit activations) and asked why they were needed; this led to the `paper` scheme
  (8 Dec commit "Add paper-faithful scheme...") and the saturation analysis. Asked for all outputs to be saved so the
  analysis can be repeated without rerunning (logits, predictions, qparams). Checked the scope against the
  assignment. Rejected the agent's option to drop the bit-width ablation (`bitwidth_sweep.py`).
* **8 Dec afternoon to early 9 Dec.** Asked whether turbo boost affects the measurements (recorded as a limitation).
  Reviewed the report: typography, prose instead of code names and commits in the report body, English terms in
  italics, an Appendix A too full of file names, and whether every difference from the paper is justified (9 Dec
  commit "state rationale for platform, schedule, seed and input differences").
* **Paper-number check** (169 numbers) was done by the agent at the student's request (9 Dec), not by hand.

## How the assistant's output was checked
* Every stage was run end-to-end in `--smoke` mode for both architectures (`python src/run_all.py --smoke`,
  logs in `results_smoke/logs/`), plus a 3-epoch ResNet-18 diagnostic run (scratch directory, not reported)
  to check behaviour on a non-degenerate model.
* Exported ONNX models are verified against their PyTorch counterparts on the test set, and the executed ORT
  graph is inspected (items 1-3, 10).
* The integer-arithmetic replication is compared bit-for-bit with the PyTorch kernel (item 11).
* `python -m py_compile src/*.py tools/*.py` passes.
* Paper numbers (9 Dec 2026): every number in `docs/paper_targets.json` (169 values, Tables 4.1-4.8) was matched
  against the text of the arXiv v1 PDF, and the per-table layout was compared by eye; all matched. The paper rows
  in report Tables I-II and the derived ratios (T4.4/4.6 speedups, T4.1 relative error 6.4-9.9%) were recomputed
  from those values. This check was done by the assistant, not manually by the student.
