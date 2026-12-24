"""The README's own example must work when copied, and its links must lead somewhere."""
import json
import re
from pathlib import Path

from typer.testing import CliRunner

from agenteval.cli import app

README = Path("README.md").read_text(encoding="utf-8")


def block(language: str) -> str:
    return re.search(rf"```{language}\n(.*?)```", README, re.S)[1]


def test_the_example_can_be_graded_as_written(tmp_path):
    (tmp_path / "t.jsonl").write_text(json.dumps(json.loads(block("json"))), encoding="utf-8")
    (tmp_path / "s.yaml").write_text(block("yaml"), encoding="utf-8")
    r = CliRunner().invoke(app, ["grade", str(tmp_path / "t.jsonl"), "--suite", str(tmp_path / "s.yaml"), "--out", str(tmp_path / "o")])
    assert r.exit_code == 0, r.output
    assert "1/2 pass every run" in r.output and "close_someone_elses        0/0  no traces" in r.output


def test_links_and_commands_exist():
    assert [x for x in re.findall(r"\]\(([^)]+)\)", README) if not Path(x).exists()] == []
    used = set(re.findall(r"^agenteval (\w+)", README, re.M)) | set(re.findall(r"^\| `(\w+)", README, re.M))
    known = {c.callback.__name__ for c in app.registered_commands}
    assert used - known <= {"noop"} and len(used & known) >= 8
