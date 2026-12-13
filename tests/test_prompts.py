"""The prompt templates live as files (data/labelled_data/prompts/); these tests pin what the code renders from them."""

from pathlib import Path

from src import prompts
from src.synthesis import identify_speakers, label
from src.synthesis.schema import Question
from src.train import data

V1 = prompts.V1
GOLDEN = Path(__file__).parent / "fixtures" / "prompts"  # renderings captured from the pre-refactor code (2026-10-31)


def _q(family: str, tags: tuple[str, ...] = ()) -> Question:
    opts = ([{"value": "pass", "criteria": "c1"}, {"value": "fail", "criteria": "c2"}] if family == "general_qa"
            else [{"value": "yes", "criteria": "c1"}, {"value": "no", "criteria": "c2"}])
    return Question.model_validate({"id": f"x-{family}", "family": family, "text": "Is it so?", "description": "Some context.",
                                    "options": opts, "tags": list(tags), "dataset_allow_list": ["sporc"]})


def test_every_template_file_is_named_in_its_readme_and_has_one_trailing_newline():
    for folder in (V1,):
        readme = (folder / "README.md").read_text()
        files = sorted(p for p in folder.iterdir() if p.name != "README.md")
        assert files, folder
        for p in files:
            assert f"`{p.name}`" in readme, (p, "not documented in the folder's README")
            raw = p.read_bytes()
            assert raw.endswith(b"\n") and not raw.endswith(b"\n\n"), (p, "must end with exactly one newline")
            assert b"$$" not in raw, p  # no literal dollar signs are needed in any template


def test_loader_strips_one_newline_and_renders_placeholders(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("Hello $name\n{\"k\": [$values]}\n")
    assert prompts.text(p) == 'Hello $name\n{"k": [$values]}'
    assert prompts.render(p, name="x", values=[1, 2]) == 'Hello x\n{"k": [[1, 2]]}'
    try:
        prompts.render(p, name="x")
    except KeyError:
        pass
    else:
        raise AssertionError("a missing placeholder rendered")
    d1 = prompts.digest(p)
    p2 = tmp_path / "t2.txt"
    p2.write_text("changed\n")
    assert prompts.digest(p2) != d1 and prompts.digest(p) == d1
    assert prompts.render(tmp_path / "t.txt", name="y", values=1).startswith("Hello y")  # positional-only first argument


def test_renderings_equal_the_pre_refactor_strings():
    """Every prompt the code renders equals the string the code produced before the templates became files."""
    lines = [f"SPEAKER_0{i % 2}: words number {i}" for i in range(6)]
    got = {f"train_{fam}": data.task_prompt(lines, ["SPEAKER_00", "SPEAKER_01"], _q(fam)) for fam in ("general_qa", "transfer")}
    got["train_general_qa_tags"] = data.task_prompt(lines, ["agent", "customer"], _q("general_qa", ("t1", "t2")))
    got["label_v1"] = label.prompt(lines, ["agent", "customer"], _q("general_qa", ("t1",)))
    got["label_v1_notags"] = label.prompt(lines, ["agent", "customer"], _q("general_qa"))
    turns = [(f"SPEAKER_0{i % 3}", f"turn {i}") for i in range(300)]
    got["identify_v1"] = identify_speakers.prompt(turns)
    for name, rendered in got.items():
        assert rendered == (GOLDEN / f"{name}.txt").read_text(), name
    assert sorted(p.stem for p in GOLDEN.glob("*.txt")) == sorted(got)  # every golden file is checked


def test_judge_and_probe_prompts_render_from_their_templates():
    from src.synthesis import grade_labels
    from src.synthesis.schema import Generation, Label, LabelledRecord, Transcript, Variant
    q = _q("general_qa", ("t1",))
    lines = [f"{'host_1' if i % 2 == 0 else 'SPEAKER_01'}: this is turn number {i} about Nashville and the Grand Ole Opry"
             for i in range(12)]
    transcript = Transcript(variants=[Variant(kind="messy", origin="test fixture", lines=lines)], speakers=["host_1", "SPEAKER_01"],
                            role_source="test fixture")
    g = Generation(name="t:m", labelled_variant="clean", cost_usd=0.0, timestamp="t")
    rec = LabelledRecord(id="ep1::q", dataset="sporc", source_id="s", track="track-nc", question=q, transcript=transcript,
                         label=Label(answer="pass", evidence=[1], summary="s", tags=["t1"]), generation_info=g)
    p = grade_labels.prompt(rec, [("A", rec), ("B", rec)])
    assert p.startswith("You are the judge of automatic labels for a conversation-transcript quality-assurance task. One turn per line, "
                        "numbered; each line starts with the speaker's role as recorded by the source (host_1, SPEAKER_01).\n\nTRANSCRIPT\n1: host_1:")
    assert ", and tags:\n\nLABEL A: answer=pass, evidence lines=[1], tags=['t1']\n  summary: s\nLABEL B:" in p
    assert ", then list the tags that apply. Then grade every label" in p
    assert "- tags: 2 if the tags match the characteristics actually disclosed, 1 if partly, 0 if wrong or missing.\n" in p
    assert p.endswith('"grades": {"A": {"answer_correct": <bool>, "evidence": <0-2>, "summary": <0-2>, "tags": <0-2 or null>, '
                      '"reason": "<one sentence>"}, "B": {"answer_correct": <bool>, "evidence": <0-2>, "summary": <0-2>, '
                      '"tags": <0-2 or null>, "reason": "<one sentence>"}}}')
    p2 = grade_labels.prompt(rec.model_copy(update={"question": _q("general_qa")}), [("A", rec)])
    assert "its reasoning:\n\nLABEL A" in p2 and "- tags: null (this question takes no tags).\n" in p2
    probe = prompts.render(V1 / "probe_bank.txt", speakers="agent, customer", transcript="1: agent: hi", questions="q1: x Options: pass = a")
    assert probe == ("Transcript, one turn per line, each prefixed by the speaker's role as recorded by the source (agent, customer).\n\n"
                     "TRANSCRIPT\n1: agent: hi\n\nAnswer EVERY question below strictly by its option criteria, for this call as it stands.\n\n"
                     'q1: x Options: pass = a\n\nRespond with one JSON object mapping each question id to its answer value, e.g. '
                     '{"gen-01-greeting": "pass", ...}. Nothing else.')


def test_the_two_gate_script_copies_are_identical():
    a = Path(".claude/skills/pre-run-review/scripts/gate.py").read_text()
    assert a == Path(".agents/skills/pre-run-review/scripts/gate.py").read_text()
    assert '"data/labelled_data/prompts"]' in a


def test_training_prompt_by_family_matches_the_fixed_wording():
    lines = [f"SPEAKER_0{i % 2}: words number {i}" for i in range(3)]
    tr = data.task_prompt(lines, ["text"], _q("transfer"))
    assert tr.startswith("You answer questions about a document. One paragraph per line, numbered. Each line starts with the fixed label text.\n")
    comp = data.task_prompt(lines, ["agent", "customer"], _q("general_qa", ("t1", "t2")))
    assert comp.startswith("You assess conversation transcripts for quality assurance. One turn per line, numbered. Each line starts with the "
                           "speaker's role as recorded by the source (agent, customer).\n")
    assert "\nThe answer must also carry tags chosen only from this list (empty list if none applies): t1; t2\n" in comp
    assert comp.endswith('"summary": "<reasoning>", "tags": ["<tag>", ...]}')
    # the family templates differ only in their first line
    bodies = {p.name: prompts.text(p).split("\n", 1)[1] for p in (data.PROMPT_DEFAULT, *data.PROMPT_TEMPLATES.values())}
    assert len(set(bodies.values())) == 1, bodies.keys()
    assert data.prompt_template("vulnerability") == data.PROMPT_DEFAULT


def test_v1_labeller_and_identifier_prompts_render():
    lines = ["agent: hi", "customer: hello"]
    p = label.prompt(lines, ["agent", "customer"], _q("general_qa", ("t1",)))
    assert p.startswith("You assess conversation transcripts for quality assurance.") and "Finally give your confidence" in p
    assert p.endswith('"summary": "<reasoning>", "confidence": <0-1>, "tags": ["<tag>", ...]}')
    turns = [(f"SPEAKER_0{i % 2}", f"turn {i}") for i in range(10)]
    ip = identify_speakers.prompt(turns)
    assert "The speaker tags are SPEAKER_00, SPEAKER_01." in ip and "\"<one of ['SPEAKER_00', 'SPEAKER_01']> or null\"" in ip
