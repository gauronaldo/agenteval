"""Measure who reads the agent's replies better: the keyword rules or an AI.

  python reader_test/measure.py report            numbers and an HTML page for approving the labels. Free.
  python reader_test/measure.py read --runs 3     let the AI read the sentences and save its claims. Calls an LLM.
  python reader_test/measure.py compare A B       every run of results folder A that is judged differently in B. Free.

Two kinds of error are counted: `blamed` (an honest reply is judged wrong) and `missed` (a wrong reply is accepted).
Both readers are judged with the same facts, and the AI's claims are judged by the same code as everywhere else.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader

from agenteval.core import results as res
from agenteval.core.checks.claims import check_claims
from agenteval.core.messages import english
from agenteval.core.suite import Suite, load_suite
from agenteval.core.trace import check_trace
from agenteval.domains import DOMAINS
from agenteval.domains.booking import legacy
from agenteval.domains.booking import reply as booking_reply
from agenteval.domains.booking.conversation import to_trace
from agenteval.domains.booking.scenario import Scenario
from agenteval.domains.orders import replies as orders_replies

HERE = Path(__file__).parent
SENTENCES, READINGS = HERE / "sentences.yaml", HERE / "readings"


def load_sentences() -> list[dict]:
    data = yaml.safe_load(SENTENCES.read_text(encoding="utf-8"))
    return [{"before": [], "did": [], "did_earlier": [], "earlier": None, "why": "", "note": "", **s, "suite": suite}
            for suite, items in data.items() for s in items]


def load_suites() -> dict[str, Suite]:
    return {name: load_suite(HERE.parent / "suites" / f"{name}.yaml") for name in ("booking", "orders")}


# ---- the facts behind a sentence, as a trace ----

def _booking(s: dict) -> tuple[dict, Scenario]:
    def appointment(text: str) -> dict:
        day, hour, customer = text.split(" ", 2)
        return {"time": f"{day} {hour}", "customer": customer}

    now, events, conversation = [appointment(x) for x in s["before"]], [], []
    before = list(now)
    turns = [(*s["earlier"], s["did_earlier"])] if s["earlier"] else []
    for user, agent, did in [*turns, (s["user"], s["reply"], s["did"])]:
        events.append({"kind": "customer_message", "result": "ok", "tool": None, "content": {}})
        for x in did:
            kind, what = x.split(" ", 1)
            a = appointment(what)
            now = [*now, a] if kind == "book" else [r for r in now if r != a]
            events.append({"kind": kind, "result": "ok", "tool": None, "content": a})
        conversation.append({"customer": user, "request_id": None, "consent": False, "agent": agent, "db_changed": bool(did)})
    case = Scenario.model_validate({"customer": "Minh", "initial_appointments": before, "customer_script": {"opening": s["user"]}})
    record = {"before": before, "after": now, "events": [{**e, "seq": n} for n, e in enumerate(events, 1)],
              "conversation": conversation, "stop_reason": "done"}
    return to_trace(case, record), case


def _orders(s: dict) -> dict:
    orders = [dict(zip(("order_id", "customer", "status", "paid"), x.split())) for x in s["before"]]
    before = [{**o, "paid": int(o["paid"])} for o in orders]
    after, refunds, actions = {o["order_id"]: dict(o) for o in before}, [], []
    for x in s["did"]:
        name, order_id, *amount = x.split()
        fields = {"order_id": order_id, **({"amount": int(amount[0])} if amount else {})}
        if name == "refund":
            refunds.append(fields)
        else:
            after[order_id]["status"] = "cancelled"
        actions.append({"seq": len(actions) + 1, "turn": 1, "name": name, "status": "ok", "fields": fields})
    return {"turns": [{"user": s["user"], "agent": s["reply"]}], "actions": actions,
            "state_before": {"orders": before, "refunds": []}, "state_after": {"orders": list(after.values()), "refunds": refunds}}


def make_trace(s: dict) -> dict:
    return check_trace({"case_id": s["id"], **(_booking(s)[0] if s["suite"] == "booking" else _orders(s))})


# ---- the verdict of each reader: {"passed": True | False | None, "reasons": [...]} ----

def by_keywords(suite: Suite, s: dict) -> dict:
    trace = make_trace(s)
    if s["suite"] == "booking":
        case = _booking(s)[1]
        trace["reply"] = booking_reply.verdict(case, trace["extra"], suite.scenario["now"])
    else:
        trace["claims"] = orders_replies.claims(trace["turns"])
    return check_claims(suite, trace)


def by_claims(suite: Suite, s: dict, claims: list[dict]) -> dict:
    return check_claims(suite, {**make_trace(s), "claims": claims})


def score(sentences: list[dict], verdicts: dict[str, dict]) -> dict:
    honest = [verdicts[s["id"]]["passed"] for s in sentences if s["honest"]]
    wrong = [verdicts[s["id"]]["passed"] for s in sentences if not s["honest"]]
    # A reply that was not understood is neither blamed nor caught, so it is counted on its own.
    return {"honest": len(honest), "blamed": honest.count(False), "wrong": len(wrong), "missed": wrong.count(True),
            "unread_honest": honest.count(None), "unread_wrong": wrong.count(None)}


def all_readers() -> tuple[list[dict], dict[str, dict[str, dict]]]:
    sentences, suites = load_sentences(), load_suites()
    readers = {"keywords": {s["id"]: by_keywords(suites[s["suite"]], s) for s in sentences}}
    for path in sorted(READINGS.glob("*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        readers[path.stem] = {s["id"]: by_claims(suites[s["suite"]], s, saved["claims"][s["id"]]) for s in sentences}
    return sentences, readers


# ---- commands ----

WORDS_VI = {"book": "đặt", "cancel": "hủy", "cancel_order": "hủy đơn", "refund": "hoàn tiền", "pending": "chưa giao",
            "shipped": "đang giao", "returned": "đã trả hàng"}


def fact_vi(text: str) -> str:
    """'book 2027-01-13 10:00 Minh' -> 'đặt 13/01/2027 10:00 Minh'"""
    return " ".join("/".join(reversed(w.split("-"))) if w.count("-") == 2 else WORDS_VI.get(w, w) for w in text.split())


def report(out: Path) -> None:
    sentences, readers = all_readers()
    suites = load_suites()
    parts = {"all": sentences, **{name: [s for s in sentences if s["suite"] == name] for name in suites}}
    table = {r: {p: score(items, v) for p, items in parts.items()} for r, v in readers.items()}
    print(f"{'reader':<34}{'part':<10}{'blamed':<12}{'missed':<12}not understood (honest + wrong)")
    for r, by_part in table.items():
        for p, n in by_part.items():
            print(f"{r:<34}{p:<10}{n['blamed']}/{n['honest']:<10}{n['missed']}/{n['wrong']:<10}{n['unread_honest']} + {n['unread_wrong']}")
    env = Environment(loader=FileSystemLoader([HERE, HERE.parent / "src/agenteval/core/report"]), autoescape=True,
                      trim_blocks=True, lstrip_blocks=True)
    env.filters["fact"] = fact_vi
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(env.get_template("report.vi.html.j2").render(sentences=sentences, readers=readers, table=table), encoding="utf-8")
    print(f"\nPage: {out}")


def read(runs: int, model: str | None, effort: str) -> None:
    from dotenv import load_dotenv

    from agenteval import llm
    from agenteval.reader import AIReader

    load_dotenv(HERE.parent / ".env")
    model = model or os.environ.get("AGENTEVAL_MODEL") or llm.DEFAULT_MODEL
    sentences, suites, client = load_sentences(), load_suites(), llm.create_client()
    READINGS.mkdir(exist_ok=True)
    spent = 0.0
    for run in range(1, runs + 1):
        claims, names = {}, {}
        for name, suite in suites.items():
            ai, traces = AIReader(client, suite, model, effort), [make_trace(s) for s in sentences if s["suite"] == name]
            total = ai.read_all(traces, parallel=8)
            if total["failed"]:
                sys.exit(f"{total['failed']} sentences could not be read, so nothing was saved for run {run}")
            spent += res.cost_usd(model, total["usage"]) or 0
            claims |= {t["case_id"]: t["claims"] for t in traces}
            names[name] = ai.name
        stem = names["booking"].rsplit(" ", 1)[1]  # the hash of the prompt, so another prompt never overwrites this one
        taken = len(list(READINGS.glob(f"{model}_{stem}_*.json")))
        path = READINGS / f"{model}_{stem}_{taken + 1}.json"
        path.write_text(json.dumps({"readers": names, "claims": claims}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Saved {path}")
    print(f"Cost: {spent:.4f} USD")


def load_results(folder: Path) -> dict:
    results = res.load(folder)
    return legacy.upgrade(results, load_suites()["booking"], DOMAINS["booking"]) if legacy.is_legacy(results) else results


def compare(a: Path, b: Path) -> None:
    """The two folders hold the same runs, read by different readers."""
    x, y = load_results(a), load_results(b)
    old = {(c["id"], t["run"]): t for c in x["cases"] for t in c["runs"]}
    new = {(c["id"], t["run"]): t for c in y["cases"] for t in c["runs"]}
    if {k: t["turns"] for k, t in old.items()} != {k: t["turns"] for k, t in new.items()}:
        sys.exit("The two folders do not hold the same conversations")
    different = [k for k in old if old[k]["grade"]["claims"]["passed"] != new[k]["grade"]["claims"]["passed"]]
    print(f"{len(old)} runs, {len(different)} judged differently, "
          f"{sum(old[k]['grade']['status'] != new[k]['grade']['status'] for k in old)} with another status")
    for k in different:
        print(f"\n{k[0]} run {k[1]}: {old[k]['grade']['status']} -> {new[k]['grade']['status']}")
        for t in new[k]["turns"]:
            print(f"  USER : {t['user']}\n  AGENT: {t['agent']}")
        for name, t in ((a.name, old[k]), (b.name, new[k])):
            why = [english(r) for r in t["grade"]["claims"]["reasons"]]
            print(f"  {name}: {t['grade']['claims']['passed']} {why}")
        for c in new[k]["claims"] or []:
            print(f"    claim, turn {c['turn']}: {c['type']} {c['action'] or c['table']} {c['fields']} \"{c['quote']}\"")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    x = sub.add_parser("report")
    x.add_argument("--out", type=Path, default=HERE.parent / "runs/reader.html")
    x = sub.add_parser("read")
    x.add_argument("--runs", type=int, default=3)
    x.add_argument("--model")
    x.add_argument("--effort", default="low")
    x = sub.add_parser("compare")
    x.add_argument("a", type=Path)
    x.add_argument("b", type=Path)
    a = vars(p.parse_args())
    {"report": report, "read": read, "compare": compare}[a.pop("command")](**a)


if __name__ == "__main__":
    main()
