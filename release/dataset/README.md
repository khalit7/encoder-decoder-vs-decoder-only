---
license: cc-by-sa-4.0
language:
- en
pretty_name: Transcript QA (permissive cut)
task_categories:
- question-answering
- text-generation
tags:
- long-context
- transcripts
- conversations
- evidence-extraction
- llm-labelled
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/validation.jsonl
  - split: test
    path: data/test.jsonl
---

# Transcript QA (permissive cut)

Questions about a whole conversation transcript, answered with the lines that support the answer. Each record is one
(transcript, question) pair: a call-centre call, a booking dialogue or a doctor-patient visit, with numbered speaker
turns, and a question with defined answer options and grading rules (for example `pass`, `partial_pass`, `fail`, `NA`).
The target is a short JSON object, here for "Were the speakers introduced, by name or by who they are, at some point in the conversation?" on a test-split call:

```json
{"evidence": [1, 2], "answer": "pass", "summary": "The agent introduces herself as Julie in line 1, and the customer introduces herself as Sarah in line 2."}
```

Questions are inputs, not a fixed label set, and part of the test split asks questions the training split never asks,
so the benchmark measures how well a model applies a question it has never seen.

This is the release of the experiments in
[github.com/khalit7/encoder-decoder-vs-decoder-only](https://github.com/khalit7/encoder-decoder-vs-decoder-only), which
compares encoder-decoder and decoder-only models on long-input, short-output tasks. It is the permissively licensed part
of that project's labelled data: the general questions on the three corpora that allow redistribution.
The experiments are written up in two posts: [Revisiting Encoder-Decoder Models](https://levelup.gitconnected.com/encoder-decoder-vs-decoder-only-llm-e9812c936f32) and
[Improving Decoder-Only Models by Putting an Encoder in Front](https://levelup.gitconnected.com/encoder-in-front-of-decoder-only-llm-86a0c4359f40).

## Contents

| Split | Pairs | Conversations | AppTek | Taskmaster | ACI-Bench |
|---|---|---|---|---|---|
| train | 72,496 | 1,020 | 58,639 | 6,681 | 7,176 |
| validation | 4,425 | 65 | 3,200 | 765 | 460 |
| test | 16,160 | 200 | 10,000 | 3,840 | 2,320 |

Splits are by conversation: no conversation appears in two splits. 204 questions (`questions.jsonl`); 43 of them are
asked only in the test split (`held_out: true`), and 17 of those 43 have a reworded twin among the trained questions
(`twin: true`). The 26 held-out questions without a twin are the zero-shot reading.

Every record carries two line-aligned transcript variants: `clean` (the human transcription) and `messy` (real ASR output
for AppTek; a synthetic ASR channel applied to the transcription for Taskmaster and ACI-Bench). Line *i* is the same turn
in both, so the evidence applies to either. Each line is `<role>: <text>` with the corpus's own speaker labels
(`agent`/`customer`, `assistant`/`user`, `doctor`/`patient`).

### Record fields

- `id`: `<conversation>::<question id>`; `dataset`; `source_id` (the conversation in its source corpus)
- `question`: `id`, `text`, `description`, `options` (each `value` with its grading `criteria`), `tags`
- `transcript.variants`: `kind` (`clean` or `messy`) and `lines`
- `label`: `evidence` (1-based line numbers), `answer`, `summary`, `tags`, `confidence`
- `labeller`, `labelled_variant`: which model labelled the pair and which variant it read
- `held_out`, `twin`: whether the question is held out of training, and whether it has a reworded twin among the trained questions (both false outside the test split)
- `meta`: what the source corpus records (domain, locale, subset, duration)

The model input is the transcript rendered one turn per line as `<n>: <role>: <text>`, with the question, its options
and the output format. The exact prompt the project's models were trained on is `src/train/data.record_prompt` in the
repository.

## How it was labelled

Every label was produced by one open-weight model (Apache-2.0) run locally through Ollama, recorded in `labeller` as
`ollama:qwen3.8`. The labeller read the numbered transcript and the question and wrote the evidence first, then the
answer and a summary. **There are no human labels.** A score on this benchmark is agreement with that labeller, not
accuracy against human judgement, and evidence keys are not guaranteed complete: a model can cite a correct line the
labeller missed, which lowers its evidence recall but not its precision.

The questions were written for this project, in each corpus's own speaker vocabulary, and pruned by a pass in which
three labellers answered every (question, corpus) cell on 40 conversations: questions that were almost always `NA`,
trivially one-sided or answered inconsistently were dropped.

## Scoring

`score.py` (standard library only) scores predictions with the rules the project used:

```bash
python score.py data/test.jsonl predictions.jsonl --variant clean
```

`predictions.jsonl` holds `{"id", "variant", "text"}` per pair, where `text` is the model's raw output. The output must
be exactly one JSON object with an answer among the question's options and a sorted list of valid line numbers; a pair
with no prediction is scored as empty. It reports macro-F1 of the answer and F1 of the evidence lines on all pairs,
trained questions, held-out questions and held-out questions without a twin, each beside the floor: every question's
most common answer with no evidence, which needs no transcript.

## Results

Models fine-tuned in the project, scored on the clean test split with `score.py`. Answer macro-F1 on trained questions
and on held-out questions without a twin, and evidence F1 on all pairs. One seed per model.

| Model | Trained questions | Held-out, no twin | Evidence |
|---|---|---|---|
| Floor (majority answer, no evidence) | 0.553 | 0.582 | 0.204 |
| Gemma 3 270M | 0.557 | 0.372 | 0.395 |
| Gemma 3 1B | 0.735 | 0.488 | 0.624 |
| Qwen2.5 1.5B | 0.778 | 0.613 | 0.655 |
| SmolLM3 3B | 0.817 | 0.691 | 0.731 |
| Gemma 3 4B | 0.825 | 0.690 | 0.734 |
| T5Gemma 2 270M-270M | 0.763 | 0.540 | 0.673 |
| T5Gemma 2 1B-1B | 0.811 | 0.686 | 0.727 |
| T5Gemma 2 1B-1B, one vector per line ([model](https://huggingface.co/khalit/t5gemma2-1b-1b-line-pooled)) | 0.802 | 0.679 | 0.717 |
| T5Gemma 2 1B encoder + 270M decoder ([model](https://huggingface.co/khalit/t5gemma2-1b-enc-270m-dec-stitched)) | 0.800 | 0.641 | 0.716 |
| T5Gemma 2 4B encoder + 270M decoder | 0.823 | 0.683 | 0.729 |
| T5Gemma 2 1B encoder + Gemma 3 270M, merged attention ([model](https://huggingface.co/khalit/t5gemma2-1b-enc-gemma3-270m-merged-attention)) | 0.795 | 0.590 | 0.696 |
| T5Gemma 2 1B encoder + Gemma 3 1B, merged attention | 0.804 | 0.618 | 0.716 |
| T5Gemma 2 4B encoder + Gemma 3 270M, merged attention | 0.817 | 0.655 | 0.719 |

The models were trained on the project's full training set, which is larger than the train split here: it also holds
rare-event questions labelled by a second labeller and podcast conversations whose licence does not allow
redistribution. The held-out numbers above equal the project's reported ones; the trained-question numbers are on this
cut only. Gaps of 0.01 to 0.05 between models are within what a second seed could move.

## Limitations

- Labels are model-generated; there is no human-labelled subset.
- One labeller throughout: its systematic errors are the benchmark's.
- Transcripts are mostly short to medium: AppTek calls run to about 5.5k tokens, Taskmaster dialogues are short.
- 17 of the 43 held-out questions have a reworded twin in training; read the no-twin slice for zero-shot claims.
- The AppTek source card states an evaluation-only intent; see `NOTICE.md`.

## Licence

CC BY-SA 4.0, with the attributions in `NOTICE.md`.
