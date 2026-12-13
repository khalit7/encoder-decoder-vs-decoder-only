# E5-merged-attention with a larger encoder: the 1b and 4b encoders read by Gemma 3 270M

Pre-registered 2026-11-16, before either stitch was fitted and before any stage ran. Two runs, one seed each; both ran,
2026-11-19 to 24.

This record now holds the design, the fitted maps and the adaptation stages of the two runs. Their fine-tunes and
benchmark scores were on a second labelled dataset that was withdrawn from the repository on 2026-12-13; the record as
it stood, with the reasons these runs were chosen, is in commit `6211eb0`. The two adaptation exports are the starting
points of the 1B- and 4B-encoder runs into Gemma 3 270M on v1, recorded in
`experiments/2026-12-08-e5-merged-attention-v1/`.

## The runs

The 270M pilot's fitted start (`experiments/2026-11-06-e5-merged-attention-pilot/`) with a larger encoder: the T5Gemma 2
1b text encoder (`google/t5gemma-2-1b-1b`, 1152 wide) or 4b text encoder (`google/t5gemma-2-4b-4b`, 2560 wide), one
affine stitch onto Gemma 3 270M's width (640), and `google/gemma-3-270m` reading it through its own `k_proj`, `v_proj`
and `k_norm` in all 18 layers (`src/train/merged.py`, unchanged). Every parameter trains. The fitted start only.

| Run | Stitch fit | Adaptation stage |
|---|---|---|
| 1b encoder | `checkpoints/stitch/1b-to-gemma3-270m-layermean-v2.pt` | `configs/adapt/continuation-corpora-e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-270m.yaml` |
| 4b encoder | `checkpoints/stitch/4b-to-gemma3-270m-layermean-v2.pt` | `configs/adapt/continuation-corpora-e5-merged-attention-fitted-t5gemma2-4b-enc-gemma3-270m.yaml` |

The stitches are fitted as the pilot's and the 1b run's were (`src/train/fit_stitch.py --target-layer-mean
--one-per-transcript --max-len 16384` on the training prompts of the withdrawn dataset), on one GPU; the launch stops if
a report is not the expected shape (1152 or 2560 -> 640, 18 layers, at least 2.5M fit tokens) or its explained variance
on the layer mean is not above zero.

The adaptation stage is the pilot's, unchanged but for the encoder, the stitch and, for the 4b encoder, memory: the
continuation objective on the same outside-text sample (CallCenterEN 88,933, SPoRC 35,000, MeetingBank 1,218,
CourtListener 6,400 documents), one epoch, max 16,384 tokens, lr 1e-5 with the stitch at 10x, AdamW 8-bit, batch 32,
SDPA.

**Memory.** The 1b-encoder run trains under DDP at 16,384 tokens per micro-batch, as the E5-soft-tokens 1b-encoder
adaptation into the same decoder did. The 4b-encoder run trains under FSDP at 8,192 tokens per micro-batch, as the
E5-soft-tokens 4b-encoder adaptation did; the loss is normalised by each step's supervised tokens across both GPUs, so
the micro-batch size changes numerics, not the gradient. It is the first merged-attention model trained under FSDP; the
sharded loss and the gathered export are tested on a tiny model (`tests/test_merged_fsdp.py`), and a smoke on the
longest examples runs before each stage.

## How it runs

Unattended, from a launcher kept outside the repository: it checks that the tree is the one the review approved, runs
the tests, fits both stitches, checks their reports and runs the adaptation stages through the queue script then in use
(`scripts/queue_v2.sh adapt`, since removed; in commit `6211eb0`), 1b encoder first, which checks the gate before every
stage. Adaptation wall time: 8 h 13 min (1b encoder), 25 h 3 min (4b encoder).

## wandb

Adaptation: tt-pretrain, `sb8an922` (1b encoder), `73qo3rp1` (4b encoder).

## Result

Stitch held-out explained variance on the layer mean: 0.6593 (1b encoder), 0.6862 (4b encoder). Both adaptation stages
completed and exported. The fine-tunes of these exports on v1, and their scores, are in
`experiments/2026-12-08-e5-merged-attention-v1/`.
