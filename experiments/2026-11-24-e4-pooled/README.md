# E4-pooled: the native 1b-1b with its decoder reading one vector per transcript line

Pre-registered 2026-11-24. The record holds the run on v1 (2026-11-25) and generation timings on a separate timing set
of 1,200 long podcast transcripts with 44 questions each; one seed each.

The design was first run on a second labelled dataset built from those podcasts. That dataset was withdrawn from the
repository on 2026-12-13, and its scores with it; the record as it stood is in commit `6211eb0`. Only the generation
timings measured on its benchmark are kept here, as GPU-seconds, in the last section.

## Why this run

Every encoder-decoder arm so far gives its decoder the encoder's full output: one state per prompt token, up to 16k of
them, and the decoder attends to all of them at every answer token. Most of that length is the transcript, and the
transcript comes in lines. If the encoder has already read each line in the context of the whole transcript, the decoder
may not need each line token by token: one vector per line could carry what the answer needs, and the decoder would
read a memory several times shorter.

The question here is whether that compression costs anything, measured on the native T5Gemma 2 1b-1b. Its decoder
already reads the encoder through merged attention, and pooling the encoder's output changes nothing else about it. If
the pooled pair holds the native pair's level, the decoder's view of a long input can be made much shorter at no cost;
if it loses ground, the cells it loses on say where the token-level detail mattered.

This is the cheaper half of a larger idea. The other half encodes each line on its own, which would also cut the
encoder's cost but takes away the context across lines that many questions depend on (who answered whom). I run this
half first because it changes one thing: what the decoder reads.

## What pooling does

`configs/e4/t5gemma2-1b-1b-pooled.yaml` is `configs/e4/t5gemma2-1b-1b.yaml` with `model.pool_lines: true`
(`src/train/pooled.py`, `src/train/data.py`):

- The encoder reads the whole prompt as in E4.
- Its output states are then pooled. Each transcript line's content (everything after the line's number: the speaker
  tag, the utterance and the newline that ends it) is averaged into one vector, placed where the line was.
- Every other prompt token keeps its own state: the instructions, the question, its answer options, and each line's
  number. The numbers stay token by token so the decoder can still read and copy the evidence line numbers.
- The decoder reads that memory through its own merged attention, unchanged. No new weights.
- Which tokens pool together is read off the prompt's text with the tokenizer's character offsets, by one function that
  training and generation share; training checks on every example it builds that the pooled spans are exactly the
  transcript's lines, one each.

The compression is limited by what stays token by token: the part of the prompt outside the transcript (instructions,
question, options) and each line's number. Pooling each line's number into its vector as well would compress further,
at the risk of losing the evidence numbers; I keep the numbers so that the evidence metric measures pooling, not
number recovery.

The encoder still reads the full prompt, so I expect training to cost about what the native pair's did and any saving
to be on the decoder side, mostly in generation.

## The v1 run (pre-registered 2026-11-25)

The pooled pair on the v1 data the README's headline tables come from: public call corpora, 51 held-out questions,
clean and messy variants of the same calls, and a second gold (Opus's labels on a selected subset).

**The run.** `e4pooled-t5gemma2-1b-1b`: `configs/e4/t5gemma2-1b-1b-pooled.yaml` as it stands, which is
`configs/e4/t5gemma2-1b-1b.yaml` with `model.pool_lines: true`; the resolved configs differ only in that flag, the name
and the tags. Same checkpoint, v1 split, 2,858 steps, recipe, DDP, SDPA; generation of both variants (38,220 outputs)
on the native backend; scoring by `src/train/evaluate.py` as for the control.

**The line check on v1.** The pooling code reads v1's `<n>: <role>: <text>` lines. On every v1 prompt, one per call,
variant and question family (17,364 in all across train, val and benchmark), the pooled spans are exactly the
transcript's lines. On the 1,640 benchmark prompts the decoder reads a median of 561.5 positions against a median
prompt of 2,101.5 tokens (median ratio 3.46; 10th and 90th percentiles 1.65 and 5.25). The calls are short, so the
fixed part of the prompt is a large share.

**The control.** `e4-t5gemma2-1b-1b`, trained 2026-09-28/29 after the training-loop fix, not retrained:
- **Same training data:** today's code rebuilds its training and validation examples with exactly its totals (91,480
  training examples, 252,244,507 prompt and 8,431,962 target tokens; 5,561 validation examples).
- **Same scoring:** today's evaluator reproduces its scores exactly from its September outputs.
- **New answers:** its September answers were already generated on the generation backend patched for BUG-2, but the
  native backend's batching and two-GPU sharding have changed since. So its answers are regenerated with today's code,
  making both arms' generation identical and their generation times comparable (into
  `checkpoints/e4-t5gemma2-1b-1b/eval_regen/`, logged to its wandb run under `bench-regen/`, the original results
  kept). The comparison is against the regenerated answers.
- **For reference, September's scores** (teacher gold, clean): macro-F1 0.795, no-twin held-out macro-F1 0.686,
  evidence F1 0.724.
- **E1 1B** (`e1-gemma3-1b-pt`, descriptive): 0.698 / 0.488 / 0.623.

**Predictions.** Gold = teacher, clean variant, as the README's headline numbers; each is one number. A gap under
0.02 is no difference; a gap of exactly 0.020 counts as a difference. They are numbered H4 to H6 because H1 to H3
belonged to the first run of this design, on the withdrawn dataset (the record as it stood is in commit `6211eb0`);
they were informed by that run's result, which the reader should discount them for.

- **H4, no cost on answers.** Macro-F1 within 0.02 of the regenerated control, or above it. Disconfirmed if 0.02 or
  more below.
- **H5, no cost on transfer.** No-twin held-out macro-F1 within 0.02 of the regenerated control, or above it.
  Disconfirmed if 0.02 or more below.
- **H6, a cost on evidence.** Evidence F1 at least 0.02 below the regenerated control. Disconfirmed if within 0.02 or
  above.

Reported without a prediction: the same three under the Opus gold; the messy variant and the clean-to-messy drop
against the control's; format validity; generation time against the regenerated control's, both split across two GPUs
the same way. Validation loss is reported with a caveat: today's validation pads the encoder input (the BUG-2 rule,
added to the validation loss on 2026-10-05) and the control's September validation did not, so the two curves are not
strictly like for like.

**How it runs.** `checkpoints/e4pooled_v1.log`, from a runner outside the repository that mirrors the stages of the
queue script then in use (`scripts/queue_v2.sh`, since removed; in commit `6211eb0`) for one run: the gate before every
stage, smoke, training, generation on both GPUs with a completeness check, scoring. It then regenerates and scores the control's answers.

### wandb

tt-encdec: `m76anrke` (fine-tune and benchmark); the control's regenerated answers logged to its own run `18lyydir` under `bench-regen/`.

### Result

Ran 2026-11-25 14:48 to 22:29: training 4 h 45 min (the control's: 4 h 52 min), generation 1 h 14 min, then the
control's regeneration 1 h 37 min. Every training example passed the pooled line check and the training data matched
the control's exactly. The regenerated control scores the same as its September answers on every teacher-gold number
below and within 0.001 under the Opus gold, so the comparison is against effectively the same control.

| Gold, variant | Metric | E4-pooled | Native 1b-1b (regenerated) | E1 1B |
|---|---|---|---|---|
| teacher, clean | macro-F1 | 0.786 | 0.795 | 0.698 |
| teacher, clean | no-twin held-out macro-F1 | 0.679 | 0.686 | 0.488 |
| teacher, clean | evidence F1 | 0.713 | 0.724 | 0.623 |
| teacher, messy | macro-F1 | 0.753 | 0.761 | |
| teacher, messy | no-twin held-out macro-F1 | 0.648 | 0.666 | |
| teacher, messy | evidence F1 | 0.668 | 0.679 | |
| Opus, clean | macro-F1 | 0.501 | 0.506 | 0.425 |
| Opus, clean | no-twin held-out macro-F1 | 0.353 | 0.356 | 0.284 |
| Opus, clean | evidence F1 | 0.473 | 0.478 | 0.410 |

- **H4 holds:** macro-F1 0.009 below the control.
- **H5 holds:** no-twin held-out macro-F1 0.007 below.
- **H6 is disconfirmed:** evidence F1 is 0.011 below, under the 0.02 the prediction needed.
- Without a prediction:
  - Under the Opus gold the three gaps are 0.005, 0.003 and 0.005.
  - The clean-to-messy drop is the same for both (0.033 against 0.034 on macro-F1).
  - Format validity is 0.993 against 0.994.
- The decoder read a median of 518 memory positions against a median prompt of 2,252 tokens (median ratio 3.92 over
  the 38,220 outputs).
- Generation took 8,766 GPU-seconds (shards 4,424 s and 4,342 s) against the regenerated control's 11,648 (5,845 s and
  5,803 s): 25% less, on the same backend, batching and two-GPU split.
- Validation loss ended at 0.540 against the control's 0.482, with the caveat above: today's validation pads the
  encoder input and September's did not. It does not show in the benchmark, where every gap is under 0.02.

### Verdict

On the v1 data, reading one vector per transcript line costs the native 1b-1b nothing measurable: answers, held-out
transfer and evidence are all within 0.02 of the control, under both golds and on both the clean and the messy
transcripts, while generation uses a quarter less GPU time. One seed.

## Generation timings on the timing set (run 2026-11-24 and 2026-11-25)

The timing set is the benchmark of the withdrawn dataset: 1,200 long podcast transcripts with 44 questions each (52,800
prompts), generated with no transcript cut and 512 answer tokens. The checkpoints timed are the pooled 1b-1b, the native
1b-1b and Gemma 3 1B, each fine-tuned on that dataset's training split, not the v1 checkpoints above. Only the time is
reported. One timing per row, batch throughput on this machine and not single-request latency.

**Pooled against native.** Both through Hugging Face `generate` on the native backend with the same encoder batch budget
(160,000 tokens), split across the two GPUs the same way. The native pair took 2 h 54 min of wall time and 20,598
GPU-seconds (shards 10,166 s and 10,432 s); the pooled pair 2 h 20 min and 16,592 GPU-seconds (shards 8,179 s and
8,413 s): 19% less generation GPU time.

**The decoder-only control on the same engine.** Gemma 3 1B was first generated through vLLM, a different engine that
also reuses the transcript prefix across the 44 questions asked of one transcript, so its original generation time says
more about tooling than about the architecture. I regenerated its answers twice from the same checkpoint to separate
the two:

| Run | Engine | Prefix reuse | GPUs | Generation GPU time |
|---|---|---|---|---|
| Gemma 3 1B, original | vLLM | yes | 1 | 730 s |
| Gemma 3 1B, timing run | vLLM, prefix caching off | no | 1 | 4,061 s |
| Gemma 3 1B, timing run | Hugging Face `generate`, the encoder-decoder runs' length-sorted batching, PyTorch SDPA attention | no | 2 | 17,982 s (8,906 s and 9,076 s) |
| Native 1b-1b | Hugging Face `generate` | no | 2 | 20,598 s |
| Pooled 1b-1b | Hugging Face `generate` | no | 2 | 16,592 s |

The third row is the architecture comparison: same engine, batching and attention kernel as the encoder-decoder rows.
On it the native pair uses 15% more generation GPU time than the 1B decoder and the pooled pair 8% less. The rest of the
gap to the original run is tooling: the engine (17,982 s against 4,061 s) and prefix reuse (4,061 s against 730 s).
Limits: T5Gemma 2 has no FlashAttention path in the library version used, and Gemma 3 with FlashAttention under Hugging
Face `generate` was not measured.
