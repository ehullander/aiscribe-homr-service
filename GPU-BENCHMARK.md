# RunPod HOMR comparison candidate

This benchmark is based on production source `67e278e1d41172397f8bd7c69b64ca375722b146`.
It has no production route change and is not deployed. The Azure adapter still defaults to CPU, two tiles per batch.

`gpu_benchmark.py` compares CPU batches of two with a single CUDA batch per uploaded PNG. It uses the pinned model SHA `6ed36640db4ef5d223098b6d5efe4eda97c66b24a2c72faab8a018c749003a8d` and ONNX Runtime GPU 1.24.4 for both branches. A 1.24.2 GPU wheel is unavailable for this Python platform; failed build `caw` retains that evidence. Azure CPU remains on 1.24.2. Compare the worker's CPU branch against Azure first to expose any runtime-patch or host effect, then compare its GPU branch against its CPU branch. Geometry extraction stays on CPU. CUDA TF32 is disabled. GPU provider initialization must succeed; silent fallback to CPU fails the benchmark.

Input: `input` with `chart`, `page`, `image_base64`, `source_sha256`. Output: full CPU/GPU geometry, exact mask differences, per-batch inference timing, model/session load time, detector time, provider and GPU identities. Each branch resets the OpenCV RNG to zero to isolate provider variation in this diagnostic experiment; no chart, geometry or mask result is cached. Only model sessions are reused.

Build from a clean committed source snapshot with the pinned ONNX asset added and hash verified. Build image using `Dockerfile.gpu-benchmark` and `HOMR_BENCHMARK_COMMIT`. Do not send any API keys, SQL access or chart corpus in the image.

Proposed temporary RunPod configuration: RTX 4090/ADA 24 GB, CUDA >=12.8, queue endpoint, minimum zero, maximum one, idle timeout 120 seconds, FlashBoot. No always-on worker. Run the exact 44 accepted chart source pages (46 PNGs), recording each source hash. Retain both raw geometries; do not claim parity from rounded counts alone. Measure CPU geometry differences separately from neural mask differences.

Benchmark endpoint deployment requires owner approval. Production cutover, combined HOMR/chord page processing, capture-screen wake-up and reducing Azure HOMR always-ready capacity are separate delivery steps after this comparison. CPU HOMR production capacity is unchanged while preparing this candidate.

This complete public-source package is AGPL-3.0-or-later. Its source and model provenance are retained. It does not include the proprietary chord worker or resolve licensing of a future combined distribution.
