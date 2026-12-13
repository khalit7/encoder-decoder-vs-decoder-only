# E5-merged-attention pilot: can a short adaptation teach a decoder-only model to read an encoder?

Pre-registered 2026-11-06, before either run started; the Result was added after the runs.

This record now holds the design, the fitted map and the adaptation stage of the 270M merged-attention runs. Their
fine-tunes and benchmark scores were on a second labelled dataset that was withdrawn from the repository on 2026-12-13;
the record as it stood is in commit `6211eb0`. The fitted start's adaptation export is the starting point of the 270M
run on v1, recorded in `experiments/2026-12-08-e5-merged-attention-v1/`.

Related: E4-mix-and-match (`experiments/2026-09-23-e4-mix-and-match/`), whose interface this experiment copies;
E5-soft-tokens (`experiments/2026-09-26-e5-soft-tokens-t5gemma2-1b-enc-gemma3-1b/` and its successors), the other way
of putting an encoder in front of Gemma 3.

## What is being tested

## What is being tested

T5Gemma 2's decoder is a Gemma 3 decoder that Google adapted, over a large training run, to read an encoder. It reads
the encoder through merged attention: in every layer, local or global, its own key and value projections (and key norm)
run over the encoder's final states, without rotary positions, and those keys sit beside the decoder's own keys in one
softmax. E4 and E4-mix-and-match use that interface as Google trained it.

E5-merged-attention (`src/train/merged.py`) gives a decoder-only Gemma 3 exactly that interface: the T5Gemma 2 text
encoder, one affine stitch (640 -> 640, 410,240 parameters) on its output, and Gemma 3 270M's own `k_proj`, `v_proj` and
`k_norm` in every layer over the stitched states. No attention weights are added. With the same weights it equals
transformers' T5Gemma 2 decoder to 1e-4 (verified on CPU). So against E4 the interface and the reach are identical: every
decoder layer sees the whole encoded transcript, whereas in E1 only the 3 global layers of 18 can reach it from the
answer. What differs from E4 is the decoder's weights and its training history. Gemma 3 has never read encoder keys or
unrotated keys. My adaptation stage is one pass over about 131k outside-text documents (at most about 2B tokens, three
orders of magnitude less than Google's adaptation).

The question: with the interface held identical to E4's, does a short adaptation stage teach a decoder-only model to read
an encoder well enough to beat that decoder on its own?

## Runs

Two starts for the one stitch, each through the same adaptation stage:

| Run | Stitch at step 0 | Adaptation stage |
|---|---|---|
| fitted (main) | ridge fit onto Gemma 3's layer-mean input (below) | `configs/adapt/continuation-corpora-e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-270m.yaml` |
| learned (control for the start) | fresh, seeded (seed 0) | `configs/adapt/continuation-corpora-e5-merged-attention-learned-t5gemma2-270m-enc-gemma3-270m.yaml` |

Encoder: the text encoder of `google/t5gemma-2-270m-270m`. Decoder: `google/gemma-3-270m`. One seed.

**Adaptation.** The E5-soft-tokens++ adaptation stage on the same pair, unchanged except for the interface: the
continuation objective (the encoder reads the first part of a document, cut at 25 to 75%; the decoder writes up to
2,048 tokens of the rest), on the same outside-text sample (CallCenterEN 88,933, SPoRC 35,000, MeetingBank 1,218,
CourtListener 6,400 documents), one epoch, max 16,384 tokens, lr 1e-5 with the stitch at 10x, AdamW 8-bit, batch
32, SDPA. Every parameter trains.

### Why two starts

At step 0 every decoder layer attends over up to 16,384 encoder keys, and `k_norm` makes them as large as real keys
whatever the stitch outputs. A random stitch therefore floods every layer's attention with uninformative keys from the
first step, which is expected (not measured) to cost the decoder much of what it knows before adaptation can teach it
anything. The fitted start aims to make the encoder states look like Gemma 3's own layer inputs, so the decoder starts
from something it can partly read. The learned start measures whether that matters.

### The fitted stitch

`src/train/fit_stitch.py --target-layer-mean`: one affine map, by ridge regression (lambda 0.01 times the mean diagonal
of the Gram matrix), from the T5Gemma 2 270m encoder's final states onto the average over Gemma 3 270M's 18 layers of
each layer's input-norm output (what that layer's key and value projections read), on the training prompts of a second
labelled dataset (long podcast episodes, since withdrawn from the repository), one per episode, up to 16,384 tokens:
3,017,671 fit tokens, 300,389 held-out tokens from other episodes. SHA-256 prefix of
`checkpoints/stitch/270m-to-gemma3-270m-layermean-v2.pt`: `2d27a12f`.

Held-out explained variance (measured 2026-11-06):

| target | fitted map | fitted map at its best scale | identity (no map) | identity at its best scale |
|---|---|---|---|---|
| mean of the 18 layers | 0.683 | 0.683 (scale 1.00) | -18.68 | -0.78 (scale 0.057) |
| each layer on its own | -8.97 to 0.02 (17 of 18 below 0) | -1.55 to 0.07 | -175.8 to -1.12 | -2.61 to -0.31 |

The map fits the average about as well as the E4-mix-and-match stitches fit their targets, and far better than no
map. But no single layer is fitted: each layer's input differs from the average in direction (each layer's input norm has its own gain per channel), not only in size, so a per-layer scale does not repair it (the
best is 0.07; the best scales run from 0.20 to 5.35). At step 0 of the fitted start every layer therefore reads keys
and values unlike its own inputs. I keep the interface exactly as T5Gemma 2's (one stitch feeding every layer), because
that is what makes this experiment comparable with E4, and record the per-layer mismatch as the main risk.

## Predictions about the adaptation stage

- **P1, step 0.** The fitted start's validation loss at step 0 of adaptation is lower than the learned start's.
  Disconfirmed if it is equal or higher: the fitted map gives the decoder nothing it can read at step 0.
- **P2, end of adaptation.** Both starts finish adaptation with lower validation loss than they began with, and the
  absolute gap between them is smaller than at step 0. If P1 fails, the sign of the gap at each point is reported as
  well.

## How it runs

Adaptation, fitted start, then learned start (`torchrun --nproc_per_node 2 -m src.train.train <adapt config>`), each
behind the review gate, on both GPUs.

## wandb

Adaptation: tt-pretrain `hju0vvrf` (fitted start), `dnivl9x8` (learned start).

## Result

**Adaptation (both starts, 4,107 steps each, 5.2 h each, 14-15 Nov 2026).** Validation loss on the adaptation corpus:

| step | 0 | 500 | 1,000 | 2,000 | 3,000 | 4,107 |
|---|---|---|---|---|---|---|
| fitted start | 6.296 | 1.990 | 1.951 | 1.896 | 1.880 | 1.873 |
| learned start | 21.669 | 2.003 | 1.973 | 1.942 | 1.927 | 1.921 |

- **P1 holds.** The fitted start begins at 6.30 against the learned start's 21.67. The learned start's randomly
  initialised stitch does not merely give the decoder nothing to read; at step 0 it misleads it.
- **P2 holds.** Both starts end far below where they began, and the gap shrinks from 15.37 to 0.049. The learned start
  catches up within 500 steps; the fitted start stays slightly ahead to the end. Both curves were flat at the end.

## Verdict

The fitted map gives the decoder something it can read from the first step (P1), and both starts adapt (P2). Whether
the adapted model then beats its decoder on the task is answered on v1 in
`experiments/2026-12-08-e5-merged-attention-v1/`, which starts from the fitted start's export.
