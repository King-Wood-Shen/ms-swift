# E CUDA validation: CodeGeeX4 template parity

- Scope: MS-Swift ff512877, unchanged `tests/test_align/test_template/test_llm.py::test_codegeex4`. The original assertion compares Swift and Jinja template inference outputs for `ZhipuAI/codegeex4-all-9b`.
- Official result: Slurm Job/Step `253960/253960.0`, `COMPLETED 0:0`; original pytest JUnit `tests=1, failures=0, errors=0, skipped=0`, duration 34.450 seconds.
- Placement: `cscg-qh04`, one allocated RTX 4090, Slurm physical GPU2, UUID `GPU-381c130e-e915-d4b7-0a6f-dce556f02e44`; 35 GPU memory samples, peak 18574 MiB.
- Identity: qh00 snapshot and compute receiver independently verified 18/18 exact model files before pytest. Original test source SHA-256 `52c73abdcb5ee44ea8146114b2fd2d6bc2767033cb09e8b2dd677797797b50b8`.
- Evidence: E worker `evidence/codegeex4-253960-official-pass.json` and raw batch, placement, snapshot verification, console, JUnit and GPU memory under `evidence/jobs/codegeex4-sbcast-253960/`.
- Scope limit: this establishes the original PyTorch/CUDA template parity assertion on one RTX 4090. It does not establish Jittor kernel coverage, training or checkpoint stages, or a performance threshold.

No original test assertion or repository source change was needed; the exact model and isolated test runtime were supplied through the private Slurm entry.
