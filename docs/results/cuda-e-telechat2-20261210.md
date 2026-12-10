# E group CUDA validation: TeleChat2 template parity

- Official node: `tests/test_align/test_template/test_llm.py::test_telechat2` from pinned MS-Swift ff512877; original Swift versus Jinja generated-response equality assertion unchanged.
- Result: Slurm Job/Step `254126/254126.0`, `COMPLETED 0:0`; JUnit 1 passed, 0 failed, 0 errors, 0 skipped.
- Placement: `cscg-qh04`, one allocated NVIDIA RTX 4090, physical GPU0, UUID `GPU-98ae29e5-fa7c-45fd-34d1-fe31214339a4`. Sampled peak: 15588 MiB across 36 samples.
- Identity: compute receiver verified all 13/13 exact `TeleAI/TeleChat2-7B-32K` snapshot files and the native FlashAttention wheel SHA before pytest. Original test source SHA-256: `52c73abdcb5ee44ea8146114b2fd2d6bc2767033cb09e8b2dd677797797b50b8`.
- Repairs: register the existing TeleChatLoader for TeleChat2 so generation-config role IDs are populated; align its `get_model` signature with the current base loader's positional `model_kwargs` argument. Prior unchanged attempts `254055.0` and `254104.0` failed at these respective loader boundaries and earned no acceptance.
- Evidence: E worker `evidence/telechat2-254126-official-pass.json`, with raw placement, receiver verification, console, JUnit and GPU-memory CSV in `evidence/jobs/telechat2-sbcast-254126/`.

This confirms the original single-GPU inference/template assertion. No training, checkpoint, or independent model-quality claim is made.
