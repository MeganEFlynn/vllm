# LiLiCorr on Gemma-4-31B-IT: Experiment Log

Status: 100k-sample run complete; full-dataset run (508k samples) prepared but
not yet launched. This page records the recipe, results, and known constraints
so the follow-up run can be launched without re-deriving them.

The training code is [vllm-project/speculators](https://github.com/vllm-project/speculators)
(commit `b4830c0`); the serving path is the `lilicorr` branch of this fork.

## Goal

Train a LiLiCorr draft model for `gemma-4-31b-it` and measure whether the
recipe proven on Qwen3.5-4B transfers to a second model family. Gemma-4
differs from the Qwen verifiers in three ways that matter for a speculator:

- 60 decoder layers, hidden size 5376, tied embeddings (like the 4B Qwen).
- 262k vocabulary — the frozen verifier head is ~2.8 GB in bf16, which
  dominates activation memory during training.
- `final_logit_softcapping: 30.0` in the text config. The training-side
  verifier targets are computed as `lm_head(verifier_norm(x))` without the
  softcap; this is a known deviation to keep in mind when comparing
  acceptance against the verifier's own sampling distribution.

## Hardware and data

- 8x H100 (80 GB). GPUs 0–1 run the vLLM hidden-state extraction server
  (the verifier served with `method: extract_hidden_states`, layers
  `[4, 16, 28, 40, 52, 60]`, `max_model_len 4096`, dp=2). GPUs 2–7 run
  `torchrun` with `dp=6`.
- Training data: mixed Magpie + UltraChat conversations, rendered through
  the extraction endpoint at `total-seq-len 3072` by
  `speculators.cli.prepare_data`, which also derives loss masks from the
  render boundaries.

## Memory escalation

Gemma's 262k vocab over the frozen head makes the Qwen recipe (dp=2) not fit.
Three attempts failed before a stable configuration was found:

| attempt | config | result |
|---|---|---|
| 1 | dp=2, plain | OOM (76.9 GB allocated by PyTorch) |
| 2 | dp=2, `--loss-chunk-anchors 128` | OOM (2.75 GiB alloc failing) |
| 3 | dp=2, chunked + grad-ckpt + sdpa | OOM (11 GiB alloc failing, fragmentation) |
| 4 | dp=6 + chunked loss + grad-ckpt + sdpa | stable |

`--loss-chunk-anchors 128` was validated on Qwen3.8-27B first
(`run-new-chunked`): acceptance was unchanged versus unchunked, so it is
treated as free and kept on.

One further constraint: with 6 ranks the container PID ceiling (~4096) is
exhausted by the default 12 DataLoader workers per rank. `--num-workers`
must be passed explicitly (1 was used) or the run dies mid-epoch with
worker SIGKILLs.

## Recipe

The final launch (deltas from the proven Qwen3.5-4B `run-new` recipe are
the layer ids, the mask token, weight decay, and the memory stack):

```bash
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 torchrun --standalone --nproc_per_node 6 \
  -m speculators.train \
  --verifier-name-or-path /tmp/models/gemma-4-31b-it \
  --data-path $RUN/data \
  --vllm-endpoint http://localhost:8000/v1 \
  --save-path $RUN/checkpoints \
  --epochs 1 \
  --lr 6e-4 \
  --scheduler-type cosine \
  --scheduler-warmup-ratio 0.04 \
  --total-seq-len 3072 \
  --speculator-type lilicorr \
  --block-size 16 \
  --max-anchors 512 \
  --num-layers 5 \
  --per-position-loss-weight fixed-exp-decay \
  --dflash-decay-gamma 7.0 \
  --loss-fn ce \
  --target-layer-ids 4 16 28 40 52 \
  --on-missing generate \
  --seed 42 \
  --loss-chunk-anchors 128 --gradient-checkpointing --draft-attn-impl sdpa \
  --num-workers 1
```

Notes on the deltas:

- `--target-layer-ids 4 16 28 40 52`: five layers evenly spaced over 60
  (step 12), same convention as the 4B run's spacing over 32.
- Mask token auto-resolves from the Gemma tokenizer to id `4` (the
  tokenizer's own mask token; no unused embedding slots were needed, unlike
  Qwen where the mask sits in an unused slot at 248077).
- Weight decay left at Muon defaults (AdamW 0.01 / Muon 0.1) instead of
  forcing 0, matching `run-new`'s final choice.
- No `--draft-vocab-size`: full 262k verifier vocab.

## Results

### Smoke (500 samples, 23 steps)

Sanity check that the verifier renders and the draft trains at all.
Val `full_acc` 0.038, EAL 1.037 — barely above no-drafting, as expected
from ~20 steps. No NaNs, no loss spikes; proceeded to the real run.

### 100k samples, 1 epoch

- 99,998 prepared samples, 4,759 optimizer steps (dp=6), 7 h 15 m wall
  (plus ~3 m for the 535-batch validation pass).
- Checkpoints: `checkpoint_best` and `epoch0_end` (identical selection —
  only one epoch).

| metric | value |
|---|---|
| val full_acc (all 15 positions) | 0.226 |
| val EAL (greedy) | 2.784 |
| val lilicorr EAL (probabilistic) | 3.131 |
| val lilicorr top1 EAL | 2.789 |
| val lilicorr oracle EAL | 4.646 |
| val dflash loss | 3.877 |
| val lilicorr CE | 1.034 |
| val lilicorr penalty | 6.519 |

Per-position accuracy decays smoothly from 0.680 (position 1) to 0.082
(position 15) with no cliff, i.e. the correlator's deeper lattice positions
are still learning rather than broken.

For context, at similar *sample* budgets the Qwen3.5-4B run reached
`full_acc` 0.457 / EAL 3.03 and the Qwen3.8-27B run reached 0.276 / EAL
top1 2.79. The Gemma result (0.226 / 2.78) is in the 27B's range, not the
4B's. Two confounds make this not directly interpretable as "Gemma drafts
worse":

1. **Step starvation.** dp=6 splits the data six ways, so 100k samples is
   only 4.8k steps; the 4B reference run had 40k steps at dp=2. The 27B
   run showed the same 7k-step regime and similar depressed metrics.
2. **Softcap mismatch (unresolved).** The verifier's own forward applies
   `tanh(logits/30)*30`; the training targets do not. Whether this
   materially shifts the target distribution has not been measured.

## Next steps

- Full-dataset run: 508,012 samples (Magpie 300,148 + UltraChat 207,864)
  downloaded to a single JSONL (1.8 GB); one epoch, same recipe
  (`target-layer-ids 4 16 28 40 52`, dp=6 memory stack, `--num-workers 1`).
  At the 100k run's throughput this is roughly 5x the wall time (~36 h).
  Not yet launched, pending go-ahead.
- The `inference-optimization/gemma-4-31b-it-responses-open-perfectblend`
  dataset was empty on the Hub at download time; recheck if it is meant to
  be part of the mix.
