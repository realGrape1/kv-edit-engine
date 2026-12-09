# KV-Edit native serving engine

An extension of [AKV](https://github.com/thu-nics/AKV) for insertion, reordering,
deletion and cross-chat KV reuse through SGLang's native scheduler and page pool.
The [app and guided demo](https://github.com/realGrape1/kv-edit-app) provide a UI.

The native adapter keeps message/token metadata; the scheduler owns the actual
KV pages and radix locks. Edits copy selected source spans into new pages and
use AKV's GPU RoPE repositioning kernel. Only inserted text requires new prefill.
Source versions remain immutable. Operation provenance namespaces the radix
keys so differently conditioned states cannot alias just because text matches.

The repository keeps the original `engines/akv` layout for the source builder
and tests. It excludes generated SGLang trees, environments, weights, chat data
and machine-specific deployment files.

## Environment and source

Use Linux with a CUDA 13-compatible GPU/driver and Python 3.12. A CUDA toolkit,
C++ compiler and Ninja are required for native JIT kernels. Prepare dependencies
on a CPU compute node if using a shared cluster:

```sh
export AKV_UV_BIN="$(command -v uv)"
export AKV_PYTHON="$(command -v python3.12)"
bash scripts/setup_akv_native_env.sh
.venv/bin/python scripts/prepare_akv_native.py
```

The builder fetches pinned SGLang source, applies the patch and overlays, and
verifies the patch SHA-256 and resulting Git tree. Pins live in
`engines/akv/akv/system/pyproject.toml`. The dependency script records resolved
packages in `native-requirements.resolved.txt`.

AKV upstream revision: `c567a429a058f1abce3b2879e69978b09e0fda4c`.
SGLang base: `94602c9c2b7cbdb8efd5c52802dac6a1c180089e`.

## Serve

Cache Qwen3-4B and its tokenizer using the pinned revision before starting an
offline compute allocation. Run inference inside an allocated GPU node:

```sh
export PATH="$PWD/.venv/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME=/usr/local/cuda MAX_JOBS=4
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
.venv/bin/python -u scripts/akv_native_server.py \
  --port 8002 --mem-fraction .65 --validation-file validation.json
```

Model: `Qwen/Qwen3-4B`, revision
`1cfa9a7208912126459214e8b04321603b3df60c`. The server binds to loopback.
Use private forwarding when inference runs remotely. It exposes no public
network authentication. No course account or GPU allocation is bundled.

Initial support: full-attention Qwen2/Qwen3, static RoPE, unquantized KV,
TP/PP/DP=1, page size one, Python unified radix core, disabled overlap scheduling,
no HiCache/speculation/LoRA. HTTP requests are serialized. Model execution is
explicitly native SGLang. A separate Transformers backend remains as a reference.

## API

- `GET /health` and `GET /v1/models`.
- `POST /v1/cache/create`: prefill a list of text messages and return a version.
- `GET /v1/cache/versions/{id}`: inspect messages, token spans and residency.
- `POST /v1/cache/branch`: assemble source-message references and inserted text.
  Omit a message to delete it; change selection order to reorder. Set
  `compare_reconstruction: true` for the optional synchronized prefill comparison.
- `POST /v1/cache/continue`: add a user message and generate using retained KV.
- `POST /v1/chat/completions`: ordinary text/tool completions for the app/harness.

The app also supports optional exact KV snapshots and token-aligned partial
message deletion. See the native adapter/server and tests for payload details.
Missing cached versions fail explicitly. The app can restore a saved snapshot
or ask the user to rebuild from visible text.

## Semantics and measurements

Retained states preserve their original attention history. RoPE repositioning
changes key positions; it does not rerun earlier attention. An edited suffix
therefore does not retroactively attend to inserted text. Deletion does not
guarantee forgetting information encoded in surviving states.

[evidence/demo-evidence.json](evidence/demo-evidence.json) contains aggregate
metrics from a native Qwen3-4B demo on one 32 GiB RTX PRO 4500 Blackwell GPU.
Import reused 1,548 tokens with zero old-token prefill. One sample measured
6.37 ms preparation against 115.66 ms cold full prefill. Insertion computed only
40 new tokens; deletion computed none. Timings exclude network/decoding, use one
sample per operation and measure KV first. The two cache states have different
attention history. The demo/model answer and other rows are in the evidence.

## Tests and source map

With pytest and model dependencies installed:

```sh
.venv/bin/python -m pytest tests/test_akv_native.py tests/test_akv_branching.py -q
```

Local tests use CPU tensors, protocol fixtures and a tiny random model. GPU
startup validation separately checks native cache reuse, copy/reposition,
source immutability, continuation and snapshots. CUDA serving requires real GPU
validation in the target environment.

- `engines/akv/akv/system/native/`: tokenizer/API adapter and validation.
- `engines/akv/akv/system/sglang/srt/context_system/branch_registry.py`:
  native page ownership and immutable version leases.
- `branch_scheduler.py`, `branch_snapshot.py`: scheduler control and snapshots.
- `engines/akv/akv/system/sglang.patch`: patched native SGLang entry points.
- `engines/akv/akv/system/branching/`: Transformers reference backend and shared API.

AKV's original documentation/licenses remain under `engines/akv`. See LICENSE,
NOTICE and `engines/akv/UPSTREAM_REVISION` for attribution.
