# hspec_qwen_27B — vLLM patches for Qwen3.8-27B H-Spec extraction & serving

Branch: `hspec_qwen_27B` (off `hspec-test`).
Companion speculators branch: `hspec_qwen_27B` — see
`docs/hspec_qwen_27B.md` there for full reproduction commands.

## What's patched

1. **`vllm/v1/core/sched/scheduler.py`** — `_get_local_prefix_cache_hit`
   always returns an empty hit. Any local prefix-cache hit (fine-grained
   via the HiddenStateCacheSpec block size, or block-aligned) makes the
   worker write a request's continuation KV to pages that diverge from the
   scheduler-side block table that `KVCacheHiddenStatesConnector` reads,
   so saved kv_cache rows come back NaN. Prefix caching stays enabled (the
   hybrid Mamba align allocator requires it), but hits are never served.
2. **`vllm/v1/core/kv_cache_coordinator.py`** — force
   `enable_partial_hash_hits = False` (same NaN root cause for sub-block
   hits; belt-and-suspenders with #1).
3. **`vllm/v1/worker/gpu/spec_decode/mamba_attn_hybrid/speculator.py`** —
   resolve KV-sharing target layer names by layer index from
   `target_attn_layer_names` (the qwen3_5 arch nests decoder layers under
   `language_model.model.layers`).

## Install

Overlay into an existing vLLM 0.31.0 install (what the run used):

```bash
cp vllm/v1/core/sched/scheduler.py          $SITE_PACKAGES/vllm/v1/core/sched/
cp vllm/v1/core/kv_cache_coordinator.py     $SITE_PACKAGES/vllm/v1/core/
cp vllm/v1/worker/gpu/spec_decode/mamba_attn_hybrid/speculator.py \
   $SITE_PACKAGES/vllm/v1/worker/gpu/spec_decode/mamba_attn_hybrid/
```

Extraction and training commands are documented in the speculators repo,
`docs/hspec_qwen_27B.md` (branch `hspec_qwen_27B`).
