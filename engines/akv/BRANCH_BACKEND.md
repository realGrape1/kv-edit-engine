# Experimental AKV insertion/permutation fork

Based on upstream `c567a429a058f1abce3b2879e69978b09e0fda4c` (see UPSTREAM_REVISION). Upstream source and licenses are retained. The original SGLang backend remains under `akv/system/sglang`, with its build tree fingerprint updated for the new radix-key helper.

This fork has two separate runtimes. **`akv.system.native` executes through
AKV's patched native SGLang scheduler**, unified radix tree, page allocator,
ContextModelBinding GPU copy/reposition kernel, and native prefill/decode. Its
scheduler-owned registry stores receipt-paired radix leases, while the API
adapter stores only message/token metadata. Operation history is hashed into the
native radix cache salt. Read the parent project's `docs/akv_native_plan.md` and
`docs/akv_native_run.md` for implementation, deployment, validation and limits.

`akv.system.branching` remains the **Transformers reference runtime**. It uses
AKV's `ContextKeyData` structured matcher with virtual records for permutation,
insertion, cross-chat import, branch and append. Its bounded snapshot registry is
separate from the native scheduler. Runtime health distinguishes
`akv-native-sglang` from `akv-branch-reference`.

## Native start

Prepare the pinned source with the parent project's `scripts/prepare_akv_native.py`,
then run in an isolated Linux/CUDA environment inside a GPU allocation:

```sh
python scripts/akv_native_server.py --port 8002 --validation-file validation.json
```

Initial native support is full-attention Qwen2/Qwen3, static RoPE, unquantized KV,
page size one, TP/PP/DP=1, Python unified radix core and disabled overlap schedule.
HTTP requests are serialized at idle native scheduler boundaries. No continuous
batching throughput or distributed/PD compatibility is claimed.

## Reference start

Use Python 3.12, PyTorch and Transformers 5.24.1 (the course's prepared environment was reused without modification):

```bash
PYTHONPATH=engines/akv python -m akv.system.branching.server \
  --model Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --port 8000 --max-tokens 16384 --cache-mib 1024 \
  --validation-file validation.json
```

Run only inside a one-GPU compute allocation. Model/tokenizer files must already be cached (`local_files_only=True`). `scripts/akv_branch_server.py` in the parent CS2680 project sets the vendored import path. No Rust/CUDA-kernel build is needed for this reference backend; building the original SGLang backend retains upstream's separate requirements.

## API

All state is local to the model process and intended for a single-user app behind loopback forwarding.

- `GET /health`, `GET /v1/models`
- `POST /v1/cache/create`: `{"messages":[{"role":"user","content":"A"}, ...]}`. Materializes the text cache once, returns immutable `version_id` and message IDs.
- `GET /v1/cache/versions/{version_id}`: transcript, token counts, residency and provenance fingerprint.
- `POST /v1/cache/branch`: `{"version_id":"parent", "selection":[{"source_version":"parent", "message_id":"..."}, {"role":"user","content":"new inserted text"}, {"source_version":"another version", "message_id":"..."}]}`. Selection order is the final physical/RoPE order. Omission implements deletion. Always returns a new chat/version and preserves all source tensors.
- `POST /v1/cache/continue`: `{"version_id":"...","content":"next user message","max_new_tokens":256,"temperature":0}`. Prefills only the new user span and assistant header, then decodes and publishes a new immutable version.
- `POST /v1/chat/completions`: ordinary stateless text/tool chat compatible with the existing Codex Responses bridge. It does not silently reuse edited caches. SSE output is buffered until generation completes. Tool calls use Qwen's native Hermes format.

A reference is a source version plus a message ID, not a substring search in text. The source's contextual identity is retained. The operation key hashes model/revision/config/dtype, ordered source versions and message IDs, parent ancestry and inserted content. Equal visible text cannot alias a differently conditioned cache.

## Defined semantics

Old K/V are reused without rerunning old tokens. Values are copied bit-for-bit. Keys are inverse-rotated from their current positions and rotated to their new contiguous positions; same-position copies preserve their exact bits. Inserted text is computed against the selected left context, after which old right-hand suffix K/V is gathered back. Imported spans retain the computation and context of the source chat. This is intentionally **not equivalent to fresh causal prefill** of the edited transcript. Old suffix states do not retroactively attend to inserted text; deleted information may remain indirectly encoded in retained states. These are research cache interventions, not a mechanism for forgetting secrets.

Complete message spans use the model's native chat serialization. Supported roles in the branch API are system/user/assistant text. Tool-call histories remain in the normal Codex mode; the app's explicit KV mode is text-only. The initial backend admits static/default RoPE Qwen2/Qwen3 full-attention models and rejects sliding-window/dynamic-scaling variants.

## Bounds and failure handling

Context, generation, request size, version metadata and resident KV bytes are bounded. Copy-on-write preserves parents; LRU eviction removes cache residency but leaves bounded transcript metadata. Reusing evicted/missing state returns HTTP 410; there is no silent full-prefill replacement of a stale cache. Explicit rebuilding from visible text is a separate operation. Cache IDs do not survive a server restart. The app persists its visible chats in SQLite.

Each HTTP operation is serialized for this one-GPU runtime. Busy requests receive 429. The reference runtime checks disconnect/time limits before each token; the native adapter uses SGLang request aborts. A model failure/cancellation does not publish a partially edited version. Cache operations report actual `prefilled_tokens`, `reused_tokens`, `repositioned_tokens` and `decoded_tokens`; they make no latency or throughput guarantees.

## Tests and provenance

`tests/test_akv_branching.py` in the parent project runs on a randomly initialized tiny Qwen3, without downloaded weights. It verifies upstream structured-key separation, real cache gathering, no old-token model forwards, independent delta-angle RoPE checks, preserved values and parents, insertion/source conditioning, explicit eviction and continuation accounting. Optional startup `--validation-file` repeats identity/reorder/delete/insert/import checks on the actual GPU model, generates a continuation and a fresh-prefill control, and records memory/answers/counts.

Native ownership/protocol tests are in `tests/test_akv_native.py`. Live native
validation reads actual GPU pages, checks source invariance, bit-identical V,
independent CPU FP32 RoPE references, native cache-hit/prefill counts, final-token
materialization, ordinary generation, and receipt-balanced version release. See
`docs/akv_native_run.md` for the recorded deployment status and evidence.
