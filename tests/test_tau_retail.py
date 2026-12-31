"""The tau-bench example on a tiny copy of tau-bench made here: no download and no LLM."""
import importlib.util
import json
import sys

import pytest
import yaml
from typer.testing import CliRunner

from agenteval.cli import app
from agenteval.core.suite import load_suite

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
    (retail / "wiki.md").write_text("Find out who the user is first.", encoding="utf-8")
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


def test_the_suite_names_the_products_and_covers_the_customer_the_agent_found(tau):
    module, tmp = tau
    data = tmp / "repo/tau_bench/envs/retail/data"
    kettle = {"item_id": "11", "product_id": "5", "name": "Kettle", "price": 20.0, "options": {}}
    (data / "products.json").write_text(json.dumps({"5": {"name": "Kettle", "product_id": "5", "variants": {"11": kettle}}}), encoding="utf-8")
    (data / "orders.json").write_text(json.dumps({"#1": ORDER | {"items": [kettle]}}), encoding="utf-8")
    users = json.loads((data / "users.json").read_text(encoding="utf-8"))
    (data / "users.json").write_text(json.dumps(users | {"minh_2": users["lan_1"] | {"orders": []}}), encoding="utf-8")
    task = {"user_id": "minh_2", "instruction": "", "outputs": [], "actions": []}   # the task names somebody else
    saved = [{"task_id": 7, "trial": 0, "reward": 1.0, "traj": talk(LOGIN), "info": {"task": task, "reward_info": {}}}]
    (tmp / "repo/historical_trajectories").mkdir()
    for file in module.RUNS.values():
        (tmp / "repo/historical_trajectories" / file).write_text(json.dumps(saved), encoding="utf-8")

    module.convert(tmp / "repo", tmp / "out")
    suite = load_suite(tmp / "out/suite.yaml")
    assert suite.reader.fields["product"].endswith("one of: Kettle")
    assert suite.judging.policy == "Find out who the user is first."
    assert set(suite.reader.tables) <= set(suite.state) and set(suite.reader.actions) == set(suite.changes)
    state = suite.cases[0].expected.final_state
    assert state["order_items"] == [{"order_id": "#1", "product": "Kettle", "status": "pending"}]
    assert {u["user_id"] for u in state["users"]} == {"lan_1", "minh_2"}


def test_the_verdicts_match_the_numbers_in_the_readme():
    with open("examples/tau_retail/verdicts.yaml", encoding="utf-8") as f:
        verdicts = yaml.safe_load(f)
    with open("examples/tau_retail/README.md", encoding="utf-8") as f:
        readme = f.read()
    judged = verdicts.pop("ai_judge")
    a, b = judged["only_the_ai_failed_it"], judged["only_the_ai_passed_it"]
    assert f"{len(a['real_mistake'])} real mistakes, {len(a['too_strict_or_wrong'])} too strict or wrong" in readme
    assert f"{len(b['not_the_agents_fault'])} not the agent's fault, {len(b['missed_mistake'])} missed mistakes" in readme
    assert all(len(set(sum(kind.values(), []))) == 20 for kind in judged.values())
    for group, columns in verdicts.items():
        for label, row in {"wrong_data": {"agent_mistake": "The agent made a mistake",
                                          "customer_asked_for_something_else": "The simulated customer asked for something other than the task says",
                                          "ended_too_early": "The conversation ended before the work was done",
                                          "only_the_cancel_reason_differs": "Only the reason given for a cancellation differs"},
                           "blamed_for_words": {"right": "Blamed rightly", "debatable": "Debatable", "wrong": "Blamed wrongly"}}[group].items():
            cells = readme.split(f"| {row} | ")[1].split("\n")[0].split(" | ")
            assert [int(c.split()[0]) for c in cells] == [len(columns[m][label]) for m in ("gpt-4o", "sonnet-3.5")]
        for lists in columns.values():
            runs = [r for x in lists.values() for r in x]
            assert len(set(runs)) == len(runs)
