# Licence and attribution

This dataset is derived from three public corpora and is distributed as a whole under **CC BY-SA 4.0**
(https://creativecommons.org/licenses/by-sa/4.0/legalcode), because one of them (AppTek Call-Center Dialogues) is
share-alike and the ASR channel model used to make the "messy" variants of the other two was fitted on it. Attribute as
below when you use it.

| Records with `dataset` | Source | Licence | Attribution |
|---|---|---|---|
| `apptek` | AppTek Call-Center Dialogues, https://huggingface.co/datasets/apptek-com/apptek_callcenter_dialogues (arXiv:2604.27543) | CC BY-SA 4.0 | AppTek. Verbatim segments (`clean`) and the recogniser output of a telephone-degraded copy of the audio (`messy`). The source card states an evaluation-only intent; this dataset also offers its calls as training and validation pairs, which a user should weigh against that intent. |
| `taskmaster` | Taskmaster-1 and Taskmaster-2, https://github.com/google-research-datasets/Taskmaster | CC BY 4.0 | Google Research. The `messy` variant is synthetic: an ASR channel model applied to the human transcription. |
| `aci_bench` | ACI-Bench, https://github.com/microsoft/clinical_visit_note_summarization_corpus | CC BY 4.0 | Microsoft. The `messy` variant is synthetic as above. |

The labels (`label`: evidence lines, answer, summary) were produced by one open-weight model run locally, released under
Apache-2.0 (recorded in each record's `labeller` field as its Ollama tag, `ollama:qwen3.8`). They are model-generated, not
human ground truth. The questions and their grading rules were written for this project and are released under the same
CC BY-SA 4.0 terms.
