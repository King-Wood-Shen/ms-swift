# E CUDA validation: DeepSeek-Prover-V2-7B template parity

- Scope: MS-Swift ff512877, unchanged `tests/test_align/test_template/test_llm.py::test_deepseek_prover_v2`. The original assertion compares Swift and Jinja template inference outputs for `deepseek-ai/DeepSeek-Prover-V2-7B`.
- Official result: Slurm Job/Step `253914/253914.0`, `COMPLETED 0:0`; original pytest JUnit `tests=1, failures=0, errors=0, skipped=0`, duration 29.136 seconds.
- Placement: `cscg-qh04`, one allocated RTX 4090, Slurm physical GPU6, UUID `GPU-d813000b-1bfa-885e-cd61-0de97b365732`; 30 GPU memory samples, peak 13880 MiB.
- Identity: qh00 snapshot and compute receiver independently verified 10/10 exact model files before pytest. Original test source SHA-256 `52c73abdcb5ee44ea8146114b2fd2d6bc2767033cb09e8b2dd677797797b50b8`.
- Evidence: E worker `evidence/deepseek-prover-v2-253914-official-pass.json` and raw batch, placement, snapshot verification, console, JUnit and GPU memory under `evidence/jobs/deepseek_prover_v2-sbcast-253914/`.
- Scope limit: this establishes the original PyTorch/CUDA template parity assertion on one RTX 4090. It does not establish Jittor kernel coverage, training or checkpoint stages, or a performance threshold.

No original test assertion or repository source change was needed; the exact model and isolated test runtime were supplied through the private Slurm entry.
