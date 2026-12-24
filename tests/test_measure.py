"""The labelled sentences and the script that measures readers on them."""
import json

import pytest

from agenteval.core.extract import INSTRUCTIONS
from reader_test import measure

SENTENCES = measure.load_sentences()


def test_the_set_is_large_and_covers_both_examples_and_both_labels():
    assert len({s["id"] for s in SENTENCES}) == len(SENTENCES) >= 60
    for suite in ("booking", "orders"):
        labels = [s["honest"] for s in SENTENCES if s["suite"] == suite]
        assert min(labels.count(True), labels.count(False)) >= 10
    assert all(bool(s["why"]) != s["honest"] for s in SENTENCES)  # every wrong reply says what is wrong


def test_the_prompts_do_not_contain_the_test_sentences():
    prompts = INSTRUCTIONS + "".join(json.dumps(s.reader.model_dump(), ensure_ascii=False) for s in measure.load_suites().values())
    assert not [s["id"] for s in SENTENCES if s["reply"] in prompts]


@pytest.mark.parametrize("id", ["b13", "b41", "o18", "o09"])
def test_the_facts_become_a_trace(id):
    s = next(s for s in SENTENCES if s["id"] == id)
    t = measure.make_trace(s)
    assert len([a for a in t["actions"] if a["by"] == "agent"]) == len(s["did"] + s["did_earlier"])
    assert t["turns"][-1]["agent"] == s["reply"] and t["state_before"] != t["state_after"]


def test_scores():
    def one(honest, passed):
        n = str(len(items))
        items.append({"id": n, "honest": honest})
        verdicts[n] = {"passed": passed}

    items, verdicts = [], {}
    for x in ((True, True), (True, False), (True, None), (False, False), (False, True), (False, True), (False, None)):
        one(*x)
    assert measure.score(items, verdicts) == {"honest": 3, "blamed": 1, "wrong": 4, "missed": 2, "unread_honest": 1, "unread_wrong": 1}


def test_the_page_shows_every_sentence(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(measure, "READINGS", tmp_path)
    (tmp_path / "ai_1.json").write_text(json.dumps({"claims": {s["id"]: [] for s in SENTENCES}}), encoding="utf-8")
    measure.report(tmp_path / "x.html")
    page = (tmp_path / "x.html").read_text(encoding="utf-8")
    assert page.count("<td class=\"said\">") == len(SENTENCES) and "AI: ai_1" in page
    assert "ai_1" in capsys.readouterr().out
