"""Write the model cards and NOTICE files for the three released checkpoints (release/models/<hf name>/).

    python release/models/make_cards.py <repo commit>
"""
import sys
from pathlib import Path

COMMIT = sys.argv[1]
REPO = "https://github.com/khalit7/encoder-decoder-vs-decoder-only"
DS = "https://huggingface.co/datasets/khalit/transcript-qa"
HERE = Path(__file__).parent
POSTS = {
    "post1": ("Revisiting Encoder-Decoder Models", "https://levelup.gitconnected.com/encoder-decoder-vs-decoder-only-llm-e9812c936f32"),
    "post2": ("Improving Decoder-Only Models by Putting an Encoder in Front", "https://levelup.gitconnected.com/encoder-in-front-of-decoder-only-llm-86a0c4359f40"),
}

NOTICE = """Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms

This model is a Model Derivative of Gemma: {derived}. Its weights were modified by fine-tuning{extra}, as described in
README.md. A copy of the Gemma Terms of Use is in GEMMA_TERMS.md. The use restrictions of section 3.2 of those terms and
the Gemma Prohibited Use Policy (https://gemma.ai/resources/prohibited-use/) apply to this model and to anything you
distribute that is derived from it.
"""

MODELS = {
    "t5gemma2-1b-enc-gemma3-270m-merged-attention": dict(
        post="post2",
        run="e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-270m", backend="merged", size="1.27B",
        bases=["google/t5gemma-2-1b-1b", "google/gemma-3-270m"],
        derived="the encoder of T5Gemma 2 1B-1B (google/t5gemma-2-1b-1b) and the decoder-only Gemma 3 270M (google/gemma-3-270m), joined into one model",
        extra=" and by a continued-training adaptation stage",
        title="T5Gemma 2 1B encoder + Gemma 3 270M, merged attention",
        what="""A decoder-only model given an encoder it was never trained with. The encoder of T5Gemma 2 1B-1B reads the
transcript with bidirectional attention; Gemma 3 270M writes the answer. In every decoder layer the decoder's own
attention also reads the encoder's output vectors, mapped to the decoder's width by one linear layer (initialised by a
ridge-regression fit), so the join adds no new attention weights ("merged attention").

Training had two stages. First an adaptation stage: continued training on 131,426 documents of unlabelled outside
text (CallCenterEN, SPoRC, MeetingBank, CourtListener; about 446 million tokens), where the encoder reads a prefix and
the decoder predicts the continuation. Then fine-tuning on the task for one epoch.""",
        scores=("0.795", "0.590", "0.696"),
        compare="It scores above Gemma 3 1B fine-tuned on the same data (0.735 / 0.488 / 0.624) at 1.27B parameters.",
        data_extra="""The adaptation-stage text includes corpora licensed for non-commercial or research use only
(CallCenterEN, CC BY-NC 4.0; MeetingBank, CC BY-NC-SA 4.0; SPoRC, research use). Treat this model as research-only.""",
    ),
    "t5gemma2-1b-enc-270m-dec-stitched": dict(
        post="post1",
        run="e4mm-1b-enc-270m-dec", backend="stitched", size="1.27B",
        bases=["google/t5gemma-2-1b-1b", "google/t5gemma-2-270m-270m"],
        derived="the encoder of T5Gemma 2 1B-1B (google/t5gemma-2-1b-1b) and the decoder of T5Gemma 2 270M-270M (google/t5gemma-2-270m-270m), joined into one model",
        extra="",
        title="T5Gemma 2 1B encoder + T5Gemma 2 270M decoder",
        what="""An unmatched encoder-decoder: the encoder of T5Gemma 2 1B-1B joined to the decoder of T5Gemma 2 270M-270M,
which cross-attends to it through one linear layer (initialised by a ridge-regression fit from the 1B
encoder's outputs to the 270M encoder's). It puts most of the parameters in the encoder, the side that reads the long input. Fine-tuned end to
end on the task for one epoch; no adaptation stage.""",
        scores=("0.800", "0.641", "0.716"),
        compare="The reverse split (270M encoder, 1B decoder, same size) scores 0.772 / 0.565 / 0.680.",
        data_extra="",
    ),
    "t5gemma2-1b-1b-line-pooled": dict(
        post="post1",
        run="e4pooled-t5gemma2-1b-1b", backend="hf_encdec", size="1.70B",
        bases=["google/t5gemma-2-1b-1b"],
        derived="T5Gemma 2 1B-1B (google/t5gemma-2-1b-1b)",
        extra="",
        title="T5Gemma 2 1B-1B, one vector per transcript line",
        what="""T5Gemma 2 1B-1B fine-tuned so that its decoder reads one vector per transcript line instead of one per
token: the encoder's outputs over each line's content are averaged into one vector before cross-attention, while the
line numbers, the question and the instructions keep their own vectors, so the cited line numbers stay readable. The
decoder attends over a much shorter memory, at a small cost in score; no new weights. Fine-tuned end to end on the task for one epoch; no
adaptation stage. The pooling is switched on by `pool_lines` in `train_config.json`, which the repository's loader reads.""",
        scores=("0.802", "0.679", "0.717"),
        compare="The same model without pooling scores 0.811 / 0.686 / 0.727.",
        data_extra="",
    ),
}

CARD = """---
license: gemma
library_name: transformers
base_model:
{base_yaml}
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

# {title}

{what}

The task: read a conversation transcript with numbered lines and a question with defined answer options, and write
`{{"evidence": [line numbers], "answer": <option>, "summary": "..."}}`. It is one of the models from
[{repo_name}]({repo}), which compares encoder-decoder and decoder-only models on long-input, short-output tasks.

- Parameters: {size}
- Run name in the repository: `{run}`
- Source code: {repo} at commit `{commit_short}`
- Write-up: [{post_title}]({post_url})

## Results

On the clean test split of [khalit/transcript-qa]({ds}), scored with its `score.py`. One seed.

| | Trained questions | Held-out questions, no twin | Evidence |
|---|---|---|---|
| This model | {s0} | {s1} | {s2} |
| Floor (majority answer, no evidence) | 0.553 | 0.582 | 0.204 |

{compare} The scores are agreement with the dataset's LLM labeller, not accuracy against human labels; gaps of 0.01 to
0.05 between models are within what a second seed could move.

## How to use

The architecture is defined in the repository, not in `transformers`, so load it with the repository's code. Accept the
Gemma terms on Hugging Face for the base model{plural} first ({bases_md}): the loader builds the model from {their} configuration and then
loads these weights.

```bash
git clone {repo} && cd {repo_name} && git checkout {commit_short}
uv sync
hf download khalit/{hf_name} --local-dir models/{hf_name}
hf download khalit/transcript-qa --repo-type dataset --local-dir transcript-qa
uv run python -m src.train.generate models/{hf_name} transcript-qa/data/test.jsonl out.jsonl \\
    --backend {backend} --variants clean
python transcript-qa/score.py transcript-qa/data/test.jsonl out.jsonl --variant clean
```

Add `--limit 50` to try it on a few pairs. Decoding is greedy; the prompt is the one the model was trained on
(`src/train/data.record_prompt`).

## Training data

Fine-tuned on the project's labelled training set: (transcript, question) pairs from AppTek call-centre dialogues,
Taskmaster, ACI-Bench clinical visits and SPoRC podcast episodes, labelled by LLMs (a local open-weight model for the
general questions, Claude Sonnet for the rare-event questions about vulnerability, complaints and dissatisfaction).
Only the permissively licensed general-question part of that set is public, as
[khalit/transcript-qa]({ds}). {data_extra}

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
"""

for name, m in MODELS.items():
    out = HERE / name
    out.mkdir(exist_ok=True)
    bases = m["bases"]
    card = CARD.format(
        base_yaml="\n".join(f"- {b}" for b in bases), title=m["title"], what=m["what"], repo=REPO,
        repo_name=REPO.rsplit("/", 1)[1], size=m["size"], run=m["run"], commit_short=COMMIT[:7], ds=DS, post_title=POSTS[m["post"]][0], post_url=POSTS[m["post"]][1],
        s0=m["scores"][0], s1=m["scores"][1], s2=m["scores"][2], compare=m["compare"],
        plural="s" if len(bases) > 1 else "", their="their" if len(bases) > 1 else "its",
        bases_md=", ".join(f"[{b}](https://huggingface.co/{b})" for b in bases), hf_name=name, backend=m["backend"],
        data_extra=m["data_extra"]).replace("\n\n\n", "\n\n")
    (out / "README.md").write_text(card)
    (out / "NOTICE").write_text(NOTICE.format(derived=m["derived"], extra=m["extra"]))
    print("wrote", out)
