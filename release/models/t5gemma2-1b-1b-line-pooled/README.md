---
license: gemma
library_name: transformers
base_model:
- google/t5gemma-2-1b-1b
datasets:
- khalit/transcript-qa
language:
- en
tags:
- encoder-decoder
- t5gemma
- gemma3
- long-context
- transcripts
---

# T5Gemma 2 1B-1B, one vector per transcript line

T5Gemma 2 1B-1B fine-tuned so that its decoder reads one vector per transcript line instead of one per
token: the encoder's outputs over each line's content are averaged into one vector before cross-attention, while the
line numbers, the question and the instructions keep their own vectors, so the cited line numbers stay readable. The
decoder attends over a much shorter memory, at a small cost in score; no new weights. Fine-tuned end to end on the task for one epoch; no
adaptation stage. The pooling is switched on by `pool_lines` in `train_config.json`, which the repository's loader reads.

The task: read a conversation transcript with numbered lines and a question with defined answer options, and write
`{"evidence": [line numbers], "answer": <option>, "summary": "..."}`. It is one of the models from
[encoder-decoder-vs-decoder-only](https://github.com/khalit7/encoder-decoder-vs-decoder-only), which compares encoder-decoder and decoder-only models on long-input, short-output tasks.

- Parameters: 1.70B
- Run name in the repository: `e4pooled-t5gemma2-1b-1b`
- Source code: https://github.com/khalit7/encoder-decoder-vs-decoder-only at commit `25daddb`
- Write-up: [Revisiting Encoder-Decoder Models](https://levelup.gitconnected.com/encoder-decoder-vs-decoder-only-llm-e9812c936f32)

## Results

On the clean test split of [khalit/transcript-qa](https://huggingface.co/datasets/khalit/transcript-qa), scored with its `score.py`. One seed.

| | Trained questions | Held-out questions, no twin | Evidence |
|---|---|---|---|
| This model | 0.802 | 0.679 | 0.717 |
| Floor (majority answer, no evidence) | 0.553 | 0.582 | 0.204 |

The same model without pooling scores 0.811 / 0.686 / 0.727. The scores are agreement with the dataset's LLM labeller, not accuracy against human labels; gaps of 0.01 to
0.05 between models are within what a second seed could move.

## How to use

The architecture is defined in the repository, not in `transformers`, so load it with the repository's code. Accept the
Gemma terms on Hugging Face for the base model first ([google/t5gemma-2-1b-1b](https://huggingface.co/google/t5gemma-2-1b-1b)): the loader builds the model from its configuration and then
loads these weights.

```bash
git clone https://github.com/khalit7/encoder-decoder-vs-decoder-only && cd encoder-decoder-vs-decoder-only && git checkout 25daddb
uv sync
hf download khalit/t5gemma2-1b-1b-line-pooled --local-dir models/t5gemma2-1b-1b-line-pooled
hf download khalit/transcript-qa --repo-type dataset --local-dir transcript-qa
uv run python -m src.train.generate models/t5gemma2-1b-1b-line-pooled transcript-qa/data/test.jsonl out.jsonl \
    --backend hf_encdec --variants clean
python transcript-qa/score.py transcript-qa/data/test.jsonl out.jsonl --variant clean
```

Add `--limit 50` to try it on a few pairs. Decoding is greedy; the prompt is the one the model was trained on
(`src/train/data.record_prompt`).

## Training data

Fine-tuned on the project's labelled training set: (transcript, question) pairs from AppTek call-centre dialogues,
Taskmaster, ACI-Bench clinical visits and SPoRC podcast episodes, labelled by LLMs (a local open-weight model for the
general questions, Claude Sonnet for the rare-event questions about vulnerability, complaints and dissatisfaction).
Only the permissively licensed general-question part of that set is public, as
[khalit/transcript-qa](https://huggingface.co/datasets/khalit/transcript-qa). 

Training: full parameters, AdamW (8-bit), learning rate 1e-5, batches of 32 sequences up to 16,384 tokens, data-parallel
on two RTX 5090 GPUs. The exact configuration is `train_config.json`.

## Limitations

- English conversations only, and only this task format; it is not a chat model.
- Trained and scored against LLM labels, so it inherits the labellers' errors.
- One seed; no confidence intervals.

## Licence

Gemma Terms of Use (see `NOTICE` and `GEMMA_TERMS.md`). This model is a Model Derivative of Gemma, and its use is subject
to the use restrictions in section 3.2 of those terms and the
[Gemma Prohibited Use Policy](https://gemma.ai/resources/prohibited-use/).
