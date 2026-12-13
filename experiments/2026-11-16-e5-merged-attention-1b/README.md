# E5-merged-attention at 1b: the 1b encoder read by Gemma 3 1B

Pre-registered 2026-11-16, before the stitch was fitted and before any stage ran. One run, one seed.

This record now holds the design, the fitted map and the adaptation stage of the 1b merged-attention run. Its fine-tune
and benchmark scores were on a second labelled dataset that was withdrawn from the repository on 2026-12-13; the record
as it stood, with the reasons this run was chosen, is in commit `6211eb0`. The adaptation export is the starting point
of the 1B-into-Gemma 3 1B run on v1, recorded in `experiments/2026-12-08-e5-merged-attention-v1/`.

## The run

The 270M pilot's fitted start (`experiments/2026-11-06-e5-merged-attention-pilot/`) with both models one size up: the
T5Gemma 2 1b text encoder (`google/t5gemma-2-1b-1b`), one affine stitch (1152 -> 1152), and Gemma 3 1B
(`google/gemma-3-1b-pt`, E1 1B's checkpoint) reading it through its own `k_proj`, `v_proj` and `k_norm` in all 26 layers
(`src/train/merged.py`, unchanged). Every parameter trains.

| Stage | Config |
|---|---|
| stitch fit | `src/train/fit_stitch.py --target-layer-mean --one-per-transcript --max-len 16384` on the training prompts of the withdrawn dataset, as the pilot's; output `checkpoints/stitch/1b-to-gemma3-1b-layermean-v2.pt` |
| adaptation | `configs/adapt/continuation-corpora-e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-1b.yaml` |

The adaptation stage is the pilot's, unchanged but for the model names, the stitch path and the run name: the
continuation objective on the same outside-text sample (CallCenterEN 88,933, SPoRC 35,000, MeetingBank 1,218,
CourtListener 6,400 documents), one epoch, max 16,384 tokens, lr 1e-5 with the stitch at 10x, AdamW 8-bit, batch 32,
SDPA.

**One start, fixed in advance.** The fitted start: it is the pilot's main run, it led the learned start at every
adaptation validation point, and it avoids the random stitch's step-0 damage.

**The stitch is fitted on GPU** (the pilot's was fitted on CPU because both GPUs were busy). The launcher refuses to
continue if the report is not the expected shape (1152 -> 1152, 26 layers, at least 2.5M fit tokens) or the explained
variance on the layer mean is not above zero.

**Memory.** The stage runs at 16,384 tokens per micro-batch, as the pilot and E4 1b-1b did. The merged 1b has more
trainable parameters than E4 1b-1b (its encoder and decoder embeddings are separate), so the smoke on the longest
examples may run out of memory. If it does, the only change is 8,192 tokens per micro-batch, which changes numerics but
not the gradient (the loss is normalised by each step's supervised tokens across both GPUs), recorded here as a
deviation and reviewed before it runs.

## How it runs

Unattended, from a launcher kept outside the repository: it checks that the tree is the one the review approved, runs
the tests, fits the stitch, checks its report and runs the adaptation stage through the queue script then in use
(`scripts/queue_v2.sh adapt`, since removed; in commit `6211eb0`), which checks the gate before every stage.

## wandb

Adaptation: tt-pretrain, `c6y22t9l`.

## Result

Adaptation stage (2026-11-16, 9.9 h of training over 445.8M tokens; the process took 11.5 h to return, the last 1.6 h
being the wandb sync after the model was saved): continuation validation 4.562 at step 0, 1.773 at 500, 1.714 at 2000,
**1.689 at 4107**, flat over the last hundred steps.

The fine-tune of this export on v1, and its scores, are in `experiments/2026-12-08-e5-merged-attention-v1/`.
