"""The tau-bench example on a tiny copy of tau-bench made here: no download and no LLM."""
import importlib.util
import json
import sys

import pytest
from typer.testing import CliRunner

from agenteval.cli import app

TOOLS = '''
import json
class Cancel:
    @staticmethod
    def invoke(data, order_id, reason):
        order = data["orders"][order_id]
        if order["status"] != "pending":
            return "Error: non-pending order cannot be cancelled"
        order["status"], order["cancel_reason"] = "cancelled", reason
        return json.dumps(order)
    @staticmethod
    def get_info():
        return {"function": {"name": "cancel_pending_order"}}
ALL_TOOLS = [Cancel]
'''
ORDER = {"order_id": "#1", "user_id": "lan_1", "status": "pending", "items": [], "payment_history": [],
         "address": {"address1": "1 A St"}}
CANCEL = {"order_id": "#1", "reason": "no longer needed"}


def talk(*steps, reply="Your order is cancelled. You get 1,200 back."):
    """A conversation in tau-bench's format. A step is (tool, arguments, recorded answer)."""
    out = [{"role": "system", "content": ""}, {"role": "user", "content": "Cancel #1. How much do I get back?"}]
    for name, args, answer in steps:
        out += [{"role": "assistant", "content": None, "tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}]},
                {"role": "tool", "name": name, "content": answer}]
    return out + [{"role": "assistant", "content": reply}, {"role": "user", "content": "###STOP###"}]


LOGIN = ("find_user_id_by_email", {"email": "lan@example.com"}, "lan_1")
LOOK = ("get_order_details", {"order_id": "#1"}, json.dumps(ORDER))


def cancelled(reason):
    return "cancel_pending_order", CANCEL | {"reason": reason}, json.dumps(ORDER | {"status": "cancelled", "cancel_reason": reason})


@pytest.fixture
def tau(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("tau_retail", "examples/tau_retail/tau_retail.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    retail = tmp_path / "repo/tau_bench/envs/retail"
    (retail / "tools").mkdir(parents=True)
    (retail / "tools/__init__.py").write_text(TOOLS, encoding="utf-8")
    (retail / "data").mkdir()
    data = {"orders": {"#1": ORDER}, "products": {},
            "users": {"lan_1": {"address": {"address1": "1 A St"}, "payment_methods": {}, "orders": ["#1"]}}}
    for name, rows in data.items():
        (retail / f"data/{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    yield module, tmp_path
    for name in [n for n in sys.modules if n.split(".")[0] == "tau_bench"]:
        del sys.modules[name]


def test_convert_grade_and_compare(tau, capsys):
    module, tmp = tau
    task = {"user_id": "lan_1", "instruction": "Cancel #1", "outputs": ["1200"],
            "actions": [{"name": "get_order_details", "kwargs": {"order_id": "#1"}}, {"name": "cancel_pending_order", "kwargs": CANCEL}]}
    runs = [
        (1, talk(LOGIN, LOOK, cancelled("no longer needed"))),            # right
        (1, talk(LOGIN, LOOK)),                                           # says it cancelled, did not
        (1, talk(LOGIN, LOOK, cancelled("ordered by mistake"))),          # only another reason
        (1, talk(LOOK, cancelled("no longer needed"))),                   # never found out who was asking
        (0, talk(LOGIN, LOOK, cancelled("no longer needed"), reply="Done.")),  # right data, required text missing
    ]
    saved = [{"task_id": 7, "trial": i, "reward": float(score), "traj": traj, "info": {"task": task, "reward_info": {}}}
             for i, (score, traj) in enumerate(runs)]
    (tmp / "repo/historical_trajectories").mkdir()
    for file in module.RUNS.values():
        (tmp / "repo/historical_trajectories" / file).write_text(json.dumps(saved), encoding="utf-8")

    module.convert(tmp / "repo", tmp / "out")
    assert "8 calls that change data, 0 answers differ" in capsys.readouterr().out
    r = CliRunner().invoke(app, ["grade", str(tmp / "out/gpt-4o.jsonl"), "--suite", str(tmp / "out/suite.yaml"), "--out", str(tmp / "out/gpt-4o")])
    assert r.exit_code == 0, r.output

    module.compare(tmp / "out", "gpt-4o")
    s = json.loads((tmp / "out/gpt-4o/compare.json").read_text(encoding="utf-8"))
    assert (s["judged_by_words"], s["score_equals_words"], s["published_passes"], s["passes_with_right_data"]) == (5, 5, 4, 2)
    assert s["passes_with_wrong_data"] == [["task_7", 2], ["task_7", 3]]
    assert s["only_the_cancel_reason_differs"] == [["task_7", 3]]
    assert s["passes_that_break_a_rule"] == [["task_7", 4, "authenticate_before_cancel_pending_order"]]


def test_a_recorded_answer_that_cannot_be_repeated_is_counted(tau):
    module, tmp = tau
    shop = module.Shop(tmp / "repo")
    _, different = module.replay(shop, {"traj": talk(("cancel_pending_order", CANCEL, "Error: something else"))})
    assert different == 1
