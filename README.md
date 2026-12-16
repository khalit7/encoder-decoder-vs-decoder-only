# encoder-decoder-vs-decoder-only

Research on models that read a long conversation transcript and write a short structured answer. The aim is to build
such a model by combining encoders and decoders that already exist, and to measure what makes the combination work.

Written up in two posts:
[Revisiting Encoder-Decoder Models](https://levelup.gitconnected.com/encoder-decoder-vs-decoder-only-llm-e9812c936f32)
(questions 1 and 3) and
[Improving Decoder-Only Models by Putting an Encoder in Front](https://levelup.gitconnected.com/encoder-in-front-of-decoder-only-llm-86a0c4359f40)
(question 2). The code, data and models are released; see [Released](#released).

> **Status (2026-12-08).** The project focuses on the three questions below. Every number in this file comes from a
> recorded run, one seed each. The section "What has been run so far" is a snapshot and will change as runs are added.

## The task

Compliance question answering over call transcripts in a regulated domain. Conversations between staff and customers are
recorded, transcribed and reviewed against questions such as *did the customer make a complaint* or *did the customer
show signs of vulnerability*.

- **Input:** one or more diarised ASR transcripts, one speaker turn per numbered line, up to tens of thousands of
  tokens, with a question and a definition of each permitted answer.
- **Output:** an answer from the supplied options, the line numbers that support it, and a one-sentence reason.
- **Questions are input, not a trained-in label set.** The set of questions is open-ended, so a question never seen
  in training has to work. Every benchmark here holds some questions out of training to measure that.

The input is long and the output is short. A decoder-only model uses the same parameters to read the transcript and to
write the answer; an encoder-decoder can split them. The three questions follow from that.

## Three questions

**1. Where should the parameters go: the encoder or the decoder?** For a fixed parameter budget, is a large encoder with
a small decoder better than the reverse, and how does either compare with a decoder-only model of the same size? Tested
with a grid of T5Gemma 2 encoders and decoders in different size combinations, against the Gemma 3 decoder-only models
they were adapted from and decoder-only models from other families.

**2. How do you join an encoder to a decoder it was never trained with?** Useful pairings rarely come ready-made, so the
parts have to be joined after the fact. Three joins are compared, each against the decoder on its own:

- **Fitted linear map.** One T5Gemma 2 encoder is paired with a T5Gemma 2 decoder of another size. A linear map, fitted
  in closed form by ridge regression, carries the new encoder's states into the space the decoder expects, and then
  trains with the rest of the model.
- **Soft tokens.** A T5Gemma 2 encoder feeds a decoder-only Gemma 3. A fitted linear map turns each encoder state into
  an input embedding, which the decoder reads in place of the prompt's tokens.
- **Merged attention.** A decoder-only Gemma 3 reads the encoder's states through its own attention at every layer, the
  way a T5Gemma 2 decoder does, with no new attention weights.

The second and third joins can be preceded by an **adaptation stage**: continued training on unlabelled transcript
text (about 446 million tokens seen), in which the decoder learns to read the encoder. That text is outside v1's
labelled data.

**3. How much of the encoder's output does the decoder need, and what does the model cost to serve?** Tested by line
pooling, where the decoder reads one vector per transcript line instead of one per token, and by timing generation
against a decoder-only model on the same engine.

## What has been run so far (2026-12-08)

### Datasets

| Dataset | Content | Questions | Benchmark | Gold labels |
|---|---|---|---|---|
| **v1**, compliance-style | 3,508 conversations from four public corpora (AppTek, Taskmaster, ACI-Bench, SPoRC) | 256; 51 held out of training, 31 of them with no reworded twin among the trained ones | 20,700 pairs, 17,520 with a clean transcript | LLM labellers; a second labeller on 4,012 selected pairs |
| **ECtHR**, outside check | European Court of Human Rights cases from LexGLUE (written text, not transcripts) | 10 Convention articles; 2 held out | 10,000 pairs | The dataset's own |

How to read the tables below. Scores are macro-F1 of the answer, except evidence, which is the F1 of the cited line
numbers.

- **v1:** all answers / new questions (held out, no reworded twin) / evidence, on clean transcripts. Predicting each
  question's most common answer scores 0.569 on all answers and 0.582 on new questions.
- **ECtHR:** the two held-out articles; the floor is 0.474.
- **Size:** the parameters that train, from each run's log. A released T5Gemma 2 pair shares one embedding table
  between its encoder and decoder, so it is smaller than two Gemma 3 models of the same name. The released pairs and
  Gemma 3 4B also carry a frozen image tower of 0.42B that these text-only runs never use; it is not counted.

Run names: `e1` is a decoder-only model, `e4` a T5Gemma 2 pair as released, `e4mm` a mixed pair, `e4pooled` the
line-pooling run, `e5` a decoder-only model given an encoder, and `pp` marks the adaptation stage. The ECtHR runs
of a model add `-ecthr` to its name. In the merged-attention names, `fitted` says the linear map starts from a fit and
`nostage` marks the one run without the adaptation stage; the others follow the stage although their names carry no
`pp`.

### Question 1: where the parameters go

| Run | Encoder | Decoder | Size | v1 | ECtHR |
|---|---|---|---|---|---|
| `e1-gemma3-270m` | none | Gemma 3 270M | 0.27B | 0.530 / 0.372 / 0.401 | 0.556 |
| `e1-gemma3-1b-pt` | none | Gemma 3 1B | 1.00B | 0.698 / 0.488 / 0.623 | 0.655 |
| `e1-gemma3-4b-pt` | none | Gemma 3 4B | 3.88B | 0.804 / 0.690 / 0.729 | 0.741 |
| `e4-t5gemma2-270m-270m` | 270M | 270M, as released | 0.37B | 0.731 / 0.540 / 0.670 | 0.587 |
| `e4mm-1b-enc-270m-dec` | 1B | 270M, fitted map | 1.27B | 0.781 / 0.641 / 0.713 | 0.620 |
| `e4mm-270m-enc-1b-dec` | 270M | 1B, fitted map | 1.27B | 0.742 / 0.565 / 0.677 | 0.555 |
| `e4-t5gemma2-1b-1b` | 1B | 1B, as released | 1.70B | 0.795 / 0.686 / 0.724 | 0.618 |
| `e4mm-4b-enc-270m-dec` | 4B | 270M, fitted map | 4.15B | 0.803 / 0.683 / 0.725 | 0.465 |
| `e4mm-270m-enc-4b-dec` | 270M | 4B, fitted map | 4.15B | 0.759 / 0.562 / 0.689 | 0.473 |
| `e1-qwen2.5-1.5b` | none | Qwen2.5 1.5B | 1.54B | 0.751 / 0.613 / 0.650 | not run |
| `e1-hunyuan-1.8b` | none | Hunyuan 1.8B | 1.79B | 0.774 / 0.619 / 0.692 | not run |
| `e1-smollm3-3b-base` | none | SmolLM3 3B | 3.08B | 0.800 / 0.691 / 0.724 | not run |

What it says so far:

- **At equal size the encoder-heavy pair beats the decoder-heavy one.** At 1.27B this holds on v1, on all answers and
  on new questions, and on ECtHR's held-out articles. At 4.15B it holds on v1; on ECtHR both pairs sit at the floor.
- **A 4B encoder with a 270M decoder matches the 4B decoder-only model on v1.** It does not on ECtHR, where the 4B
  decoder-only model is ahead.
- **The released 1B+1B pair (1.70B) is level with decoder-only models of 3.08B and 3.88B** on v1, and ahead of both
  other-family decoders near its own size. On ECtHR's held-out articles it is behind both Gemma 3 1B and Gemma 3 4B
  (0.618 against 0.655 and 0.741).
- The released pairs had adaptation pretraining that the Gemma 3 decoders did not, so a pair-against-decoder gap mixes
  architecture with pretraining. The grid's own comparisons do not: every cell is built from T5Gemma 2 parts.

Not yet run: second seeds; the pairs that put a 4B part beside a 1B or 4B part (configured).

Records: [v1 runs](experiments/2026-09-28-rerun-under-the-fixed-loop/README.md),
[released 1B+1B pair](experiments/2026-09-15-e4-t5gemma2-1b-1b-native-pair/README.md),
[mixed pairs](experiments/2026-09-23-e4-mix-and-match/README.md),
[4B mixed pairs](experiments/2026-09-24-e4-mix-and-match-4b/README.md),
[SmolLM3](experiments/2026-09-19-e1-smollm3-3b-base/README.md),
[ECtHR](experiments/2026-10-28-transfer-grid/README.md).

### Question 2: joining an encoder to a decoder

The fitted linear map is the four `e4mm` rows above. The other two joins put a T5Gemma 2 encoder in front of a
decoder-only Gemma 3. Their control is that decoder on its own, after the same adaptation stage.

| Run | Encoder into decoder | Stage | v1 |
|---|---|---|---|
| `e1pp-gemma3-270m` | none, Gemma 3 270M alone | yes | 0.528 / 0.359 / 0.400 |
| `e1pp-gemma3-1b-pt` | none, Gemma 3 1B alone | yes | 0.707 / 0.507 / 0.628 |
| **Soft tokens** | | | |
| `e5-soft-tokens-t5gemma2-270m-enc-gemma3-1b` | 270M into Gemma 3 1B | no | 0.694 / 0.452 / 0.646 |
| `e5-soft-tokens-t5gemma2-1b-enc-gemma3-1b` | 1B into Gemma 3 1B | no | 0.708 / 0.494 / 0.651 |
| `e5-soft-tokens-pp-t5gemma2-270m-enc-gemma3-1b` | 270M into Gemma 3 1B | yes | 0.721 / 0.500 / 0.668 |
| `e5-soft-tokens-pp-t5gemma2-1b-enc-gemma3-1b` | 1B into Gemma 3 1B | yes | 0.742 / 0.505 / 0.695 |
| `e5-soft-tokens-pp-t5gemma2-270m-enc-gemma3-270m` | 270M into Gemma 3 270M | yes | 0.687 / 0.486 / 0.650 |
| `e5-soft-tokens-pp-t5gemma2-1b-enc-gemma3-270m` | 1B into Gemma 3 270M | yes | 0.747 / 0.530 / 0.687 |
| `e5-soft-tokens-pp-t5gemma2-4b-enc-gemma3-270m` | 4B into Gemma 3 270M | yes | 0.790 / 0.657 / 0.710 |
| **Merged attention** | | | |
| `e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-270m` | 270M into Gemma 3 270M | yes | 0.699 / 0.455 / 0.642 |
| `e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-270m` | 1B into Gemma 3 270M | yes | 0.769 / 0.590 / 0.693 |
| `e5-merged-attention-fitted-t5gemma2-4b-enc-gemma3-270m` | 4B into Gemma 3 270M | yes | 0.797 / 0.655 / 0.714 |
| `e5-merged-attention-fitted-t5gemma2-270m-enc-gemma3-1b` | 270M into Gemma 3 1B | yes | 0.724 / 0.546 / 0.664 |
| `e5-merged-attention-fitted-t5gemma2-1b-enc-gemma3-1b` | 1B into Gemma 3 1B | yes | 0.781 / 0.618 / 0.712 |
| `e5-merged-attention-fitted-nostage-t5gemma2-1b-enc-gemma3-1b` | 1B into Gemma 3 1B | no | 0.782 / 0.629 / 0.709 |

What it says so far:

- **The fitted linear map works with no adaptation stage.** The mixed pairs train directly in the fine-tune. On v1 they
  score in line with the size of their encoder; on ECtHR the 4B-encoder pair is at the floor. What the map itself costs
  is not isolated, because each mixed pair also differs from the released pairs in size.
- **Soft tokens need the adaptation stage.** Without it they add nothing to the answers of Gemma 3 1B alone on v1
  (0.708 / 0.494 against 0.698 / 0.488 with the 1B encoder); evidence is 0.028 higher (0.651 against 0.623).
- **With the stage, soft tokens help most where the decoder is weakest.** On v1 a 4B encoder lifts Gemma 3 270M from
  0.528 / 0.359 to 0.790 / 0.657. In front of Gemma 3 1B the gain on answers is small, with none on new questions
  (0.742 / 0.505 against 0.707 / 0.507); evidence gains more (0.695 against 0.628).
- **On v1, against a decoder that went through the same stage, merged attention helps at all five sizes.** Into
  Gemma 3 1B the 1B encoder is ahead of the decoder on all three numbers (0.781 / 0.618 / 0.712 against 0.707 / 0.507 /
  0.628) and ahead of soft tokens, most on new questions (0.618 against 0.505); the 270M encoder gains least (0.724 /
  0.546 / 0.664, only 0.017 on answers) and is level with soft tokens except on new questions, where it is 0.046 ahead
  (0.546 against 0.500). Into Gemma 3 270M the 270M encoder is
  far ahead of the decoder (0.699 / 0.455 / 0.642 against 0.528 / 0.359 / 0.400) and level with soft tokens on answers
  and evidence, 0.031 behind on new questions; the 1B encoder is further ahead of the decoder (0.769 / 0.590 / 0.693)
  and ahead of soft tokens on answers and new questions (0.747 / 0.530); the 4B encoder is further ahead again (0.797 /
  0.655 / 0.714) and level with soft tokens on all three (0.790 / 0.657 / 0.710). All five are below the T5Gemma 2
  parts of the same sizes on new questions (0.618 against 0.686, 0.455 against 0.540, 0.590 against 0.641, 0.655
  against 0.683, 0.546 against 0.565), the last by 0.019 only.
- **Merged attention did not need the stage at the one size tried.** Started from the fitted map with no adaptation
  stage, the 1B encoder into Gemma 3 1B scores 0.782 / 0.629 / 0.709 on v1: level with the same run after the stage
  (0.781 / 0.618 / 0.712), far ahead of Gemma 3 1B alone (0.698 / 0.488 / 0.623), and ahead of soft tokens after the
  stage on answers and new questions (0.742 / 0.505). One seed each.

Not yet run: merged attention without the stage at any size but 1B into Gemma 3 1B.

Records: soft tokens on v1, [270M encoder](experiments/2026-09-25-e5-soft-tokens-t5gemma2-270m-enc-gemma3-1b/README.md),
[1B encoder](experiments/2026-09-26-e5-soft-tokens-t5gemma2-1b-enc-gemma3-1b/README.md), with the stage
([1B](experiments/2026-09-26-e5-soft-tokens-pp-adaptation-t5gemma2-1b-enc-gemma3-1b/README.md),
[270M](experiments/2026-09-27-e5-soft-tokens-pp-adaptation-t5gemma2-270m-enc-gemma3-1b/README.md)), and
[into Gemma 3 270M](experiments/2026-09-28-e5-soft-tokens-pp-encoder-axis-gemma3-270m/README.md); merged attention
[on v1](experiments/2026-12-08-e5-merged-attention-v1/README.md), with the design and adaptation stages of its runs in
the [270M](experiments/2026-11-06-e5-merged-attention-pilot/README.md),
[1B](experiments/2026-11-16-e5-merged-attention-1b/README.md) and
[larger-encoder](experiments/2026-11-16-e5-merged-attention-mm/README.md) records.

### Question 3: how much the decoder needs, and the cost

`e4pooled-t5gemma2-1b-1b` is the released 1B+1B pair with its decoder reading one vector per transcript line. Line
numbers, the question and the answer definitions keep one position per token. On v1 the decoder's memory is about 4
times shorter (median).

| | Pooled 1B+1B | Released 1B+1B | Gemma 3 1B alone |
|---|---|---|---|
| v1: answers / new questions / evidence | 0.786 / 0.679 / 0.713 | 0.795 / 0.686 / 0.724 | 0.698 / 0.488 / 0.623 |
| v1 generation, GPU-seconds | 8,766 | 11,648 | not timed on this engine |
| Timing set generation, GPU-seconds, same engine | 16,592 | 20,598 | 17,982 |

The timing set is 1,200 long podcast transcripts with 44 questions each. The three models timed on it are not the v1
checkpoints: each was fine-tuned on the training split of the dataset the timing set comes from. The row compares
cost only.

What it says so far:

- **Answers and evidence survive pooling on v1.** Every gap to the released pair is under 0.02, evidence included
  (0.011).
- **On the same engine the encoder-decoder is not much dearer.** Over the timing set the released pair uses 15% more
  generation GPU time than Gemma 3 1B, and the pooled pair 8% less.
- **Tooling is the larger gap today.** Under its usual serving engine, which reuses the transcript across the questions
  asked of it, Gemma 3 1B generates the timing set in 730 GPU-seconds. The encoder-decoder has no such path yet.

Not yet run: encoding the transcript once and putting the question on the decoder's side, so that one encoding serves
every question; a position signal on the pooled vectors; a faster attention kernel for the encoder-decoder.

Record: [line pooling and the timings](experiments/2026-11-24-e4-pooled/README.md).

## Limits of these results

- **One seed per run.** Many gaps are between 0.01 and 0.05; a second seed could move them.
- **The gold labels come from LLM labelling.** On v1 the headline gold is the training labellers' own label, so a score
  is agreement with them, not accuracy. The v1 records also give the answer scores against the second labeller.
- **The held-out cells are small.** v1 has 31 new questions, 26 of them in the clean-transcript cell reported here.
- **v1's inputs are moderately long**: the clean benchmark's median prompt is 2,250 tokens (Gemma tokenizer).
- **ECtHR resolves little.** Every run scores between 0.862 and 0.880 on its eight trained articles, and the held-out
  cell is two articles. Its analysis is not finished.
- **Sizes stop at 4B**, and no pair has a 4B part on both sides.
- The two 4B mixed pairs on v1 were generated before a later fix to the generation code. On the affected rows their
  share of unparseable outputs is close to the rest (1.1% and 1.2% against 0.8%); the effect on their other answers
  was not measured. The v1 record has the details.

## Released

Everything below, side by side with each model's test scores, is in one Hugging Face collection:
[khalit/encoder-decoder-vs-decoder-only-on-transcript-qa](https://huggingface.co/collections/khalit/encoder-decoder-vs-decoder-only-on-transcript-qa).

- **Data:** [khalit/transcript-qa](https://huggingface.co/datasets/khalit/transcript-qa), the permissively licensed part
  of v1: the general questions on AppTek, Taskmaster and ACI-Bench (train 72,496, validation 4,425, benchmark 16,160
  pairs; CC BY-SA 4.0), with a standalone scorer (`release/dataset/score.py`). The held-out (new question) scores above
  are the same on it. Built by `scripts/export_release.py`.
- **Models** (Gemma Terms of Use):
  [the 1B encoder into Gemma 3 270M with merged attention](https://huggingface.co/khalit/t5gemma2-1b-enc-gemma3-270m-merged-attention),
  [the 1B encoder with a 270M decoder](https://huggingface.co/khalit/t5gemma2-1b-enc-270m-dec-stitched) and
  [the pooled 1B+1B pair](https://huggingface.co/khalit/t5gemma2-1b-1b-line-pooled). Their cards say how to load and
  score them with this repository's code.

## Repository

- **Data.** Only public datasets. [`data/DATASHEET.md`](data/DATASHEET.md) records every dataset on disk, its licence
  track and its known limitations; [`data/SURVEYSHEET.md`](data/SURVEYSHEET.md) the corpus survey;
  [`data/SYNTHSHEET.md`](data/SYNTHSHEET.md) the recipes for synthetic transcript text. The labelled data is produced by
  `src/synthesis/`; how the labellers were chosen is in
  [this record](experiments/2026-09-03-labeller-selection/README.md).
- **Code.** Training, generation and scoring are under `src/train/`; every run is a config under `configs/`.
- **Records.** Each run has a folder under `experiments/` with its hypothesis, config, result and verdict, linked to its
  Weights & Biases run. Records are dated and describe the project as it stood when they were written; some cover
  designs that are no longer in scope.
- **Hardware.** Two RTX 5090 cards, 32 GB each.

Results are recorded, never estimated; negative results get written up the same as positive ones.

This is independent research on public data. It is motivated by a class of problem common in regulated industries where the input is usually large and the output is an assessment of if there are compliance issues, and
it contains no proprietary data, systems or findings from any employer. Licensed under [Apache 2.0](LICENSE).
