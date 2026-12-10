# E CUDA validation: ChatGLM4 template parity

- Scope: MS-Swift ff512877, unchanged `tests/test_align/test_template/test_llm.py::test_chatglm4`. The original assertion compares Swift and Jinja template inference outputs for `ZhipuAI/glm-4-9b-chat`.
- Official result: Slurm Job/Step `254001/254001.0`, `COMPLETED 0:0`; original pytest JUnit `tests=1, failures=0, errors=0, skipped=0`, duration 26.123 seconds.
- Placement: `cscg-qh04`, one allocated RTX 4090, Slurm physical GPU0, UUID `GPU-98ae29e5-fa7c-45fd-34d1-fe31214339a4`; 27 GPU memory samples, peak 18564 MiB.
- Identity: qh00 snapshot and compute receiver independently verified 24/24 exact model files before pytest. Original test source SHA-256 `52c73abdcb5ee44ea8146114b2fd2d6bc2767033cb09e8b2dd677797797b50b8`.
- Evidence: E worker `evidence/chatglm4-254001-official-pass.json` and raw batch, placement, snapshot verification, console, JUnit and GPU memory under `evidence/jobs/chatglm4-sbcast-254001/`.
- Scope limit: this establishes the original PyTorch/CUDA template parity assertion on one RTX 4090. It does not establish Jittor kernel coverage, training or checkpoint stages, or a performance threshold.

No original test assertion or repository source change was needed; the exact model and isolated test runtime were supplied through the private Slurm entry.
