# E CUDA validation: Llama 3.2 1B vLLM template parity

- Upstream scope: MS-Swift ff512877, `tests/test_align/test_template/test_llm.py::test_llama`; unchanged original assertion `res == res2` across Swift and Jinja template inference.
- Official result: Slurm Job/Step `253777/253777.0`, `COMPLETED 0:0`; pytest JUnit `tests=1, failures=0, errors=0, skipped=0`.
- Placement: `cscg-qh04`, one allocated RTX 4090, Slurm physical GPU4, UUID `GPU-f54b1242-12ae-0c83-66b0-1c08461046ec`; 44 memory samples, peak 22560 MiB.
- Identity: compute receiver verified all 14/14 pinned Llama snapshot blobs; original test source SHA-256 `52c73abdcb5ee44ea8146114b2fd2d6bc2767033cb09e8b2dd677797797b50b8`. Isolated runtime: PyTorch 2.8.0+cu128 and vLLM 0.11.0. Runtime bundle and private dependency delta SHA were verified on the receiver before pytest.
- Prior failures retained: Step `253753.0` entry device-index error; Step `253758.0` private `llvmlite` import error; Job `253774` entry shell-quote error before a numeric Step. These runs earn no official credit.
- Evidence: E worker `evidence/llama32-253777-official-pass.json`, with raw placement, SHA, console, JUnit and GPU memory files under `evidence/jobs/llama32-full-253777/`.
- Scope: this validates the original PyTorch/CUDA/vLLM workflow and its template parity assertion on one RTX 4090. It does not establish Jittor kernel coverage, independent task quality, training resume, or comparative performance.

No test assertion or repository source change was needed; the repair was confined to the private test runtime and Slurm entry.
