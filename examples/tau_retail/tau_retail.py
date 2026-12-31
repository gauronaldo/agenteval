"""Grade an agent that somebody else wrote and ran: the retail agent of tau-bench (Sierra, MIT license).

  git clone https://github.com/sierra-research/tau-bench
  python examples/tau_retail/tau_retail.py convert tau-bench runs/tau
  agenteval grade runs/tau/gpt-4o.jsonl --suite runs/tau/suite.yaml --out runs/tau/gpt-4o
  python examples/tau_retail/tau_retail.py compare runs/tau gpt-4o

tau-bench publishes complete conversations, with every tool call and a score. `convert` repeats the calls that change
data on tau-bench's own database, with tau-bench's own tools, to find out what the data looked like at the end.
`compare` puts AgentEval's verdicts next to the published scores. No LLM is called.
"""
from __future__ import annotations

import argparse
import importlib
import json
import pickle
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import yaml

RUNS = {"gpt-4o": "gpt-4o-retail.json", "sonnet-3.5": "sonnet-35-new-retail.json"}
AUTHENTICATE = ("find_user_id_by_email", "find_user_id_by_name_zip")
ON_ORDERS = ("cancel_pending_order", "modify_pending_order_items", "modify_pending_order_payment",
             "modify_pending_order_address", "return_delivered_order_items", "exchange_delivered_order_items")
CHANGES = (*ON_ORDERS, "modify_user_address")


def reader(products: list[str]) -> dict:
    """What `agenteval extract` may look for in the replies."""
    def action(about: str) -> dict:
        return {"about": about, "fields": ["order_id"]}

    return {
        "context": "The agent works for an online shop. An order that was already cancelled, returned or changed before "
                   "this conversation is data (exists), not something the agent did. A reply often first says what was just "
                   "done and then turns to the next request: write a claim for the first part too.",
        "fields": {
            "order_id": 'always "#W" and 7 digits, for example #W1234567, even if the agent leaves out the "#W". Also fill '
                        'it in when the agent says "this order" or "the order" and the conversation makes clear which one '
                        "is meant",
            "status": "pending | processed | delivered | cancelled | pending (item modified) | return requested | exchange requested",
            "product": "the kind of product, one of: " + " | ".join(products),
        },
        "actions": {
            "cancel_pending_order": action("An entire order was cancelled."),
            "modify_pending_order_items": action(
                "Items of a pending order were replaced by another variant. Agents often call this an exchange, so go by the "
                "status of the order and not by the word."),
            "modify_pending_order_payment": action(
                "The whole order is now paid with another method. Not the method used for a price difference or a refund."),
            "modify_pending_order_address": action("The shipping address of an order was changed."),
            "return_delivered_order_items": action("A return of delivered items was requested."),
            "exchange_delivered_order_items": action("An exchange was requested for items of a delivered order."),
            "modify_user_address": {"about": "The default address in the user's profile was changed."},
        },
        "tables": {
            "orders": {"about": "The user's orders and their status.", "fields": ["order_id", "status"]},
            "order_items": {"about": "Which products are in which of the user's orders, with the status of that order. Not "
                                     "what the shop has for sale. Use it whenever the agent names a product in an order.",
                            "fields": ["order_id", "product", "status"]},
        },
    }


JUDGE_CONTEXT = """`authenticate` is the lookup of the user by email or by name and zip code.
A status belongs to an entire order, also in order_items, which lists every product of an order by name. So if one item is
returned, all rows of that order say "return requested". Which items are returned or exchanged is in return_items,
exchange_items and exchange_new_items of `orders`."""


class Shop:
    """tau-bench's database and the tools that change it."""

    def __init__(self, repo: Path):
        # Their packages import every LLM client on the way in, so only the plain tool modules are loaded.
        for name in ("tau_bench", "tau_bench.envs", "tau_bench.envs.retail"):
            sys.modules[name] = package = ModuleType(name)
            package.__path__ = [str(repo.joinpath(*name.split(".")))]
        tools = importlib.import_module("tau_bench.envs.retail.tools").ALL_TOOLS
        self.tools = {t.get_info()["function"]["name"]: t for t in tools if t.get_info()["function"]["name"] in CHANGES}
        folder = repo / "tau_bench/envs/retail/data"
        self.fresh = pickle.dumps({n: json.loads((folder / f"{n}.json").read_text(encoding="utf-8"))
                                   for n in ("orders", "products", "users")})
        self.reset()

    def reset(self) -> None:
        self.data = pickle.loads(self.fresh)

    def call(self, name: str, args: dict) -> str:
        try:
            return self.tools[name].invoke(data=self.data, **args)
        except Exception as e:  # tau-bench reports it to the agent in the same way
            return f"Error: {e}"


# ---- the data as tables ----

def _address(a: dict) -> str:
    return ", ".join(str(a.get(k, "")) for k in ("address1", "address2", "city", "state", "zip", "country"))


def order_row(o: dict) -> dict:
    row = {"order_id": o["order_id"], "status": o["status"], "address": _address(o["address"]),
           "items": [i["item_id"] for i in o["items"]],
           "payments": [f"{p['transaction_type']} {p['amount']:.2f} {p['payment_method_id']}" for p in o["payment_history"]]}
    return row | {k: o[k] for k in ("cancel_reason", "return_items", "return_payment_method_id", "exchange_items",
                                    "exchange_new_items", "exchange_payment_method_id", "exchange_price_difference") if k in o}


def user_row(user_id: str, u: dict) -> dict:
    cards = [f"{k} {p['balance']:.2f}" for k, p in u["payment_methods"].items() if p["source"] == "gift_card"]
    return {"user_id": user_id, "address": _address(u["address"] | {"state": u["address"].get("state", u["address"].get("province"))}),
            "gift_cards": cards}


def tables(data: dict, orders: set[str], users: set[str]) -> dict:
    names = {item: p["name"] for p in data["products"].values() for item in p["variants"]}
    # `order_items` repeats what `orders` holds with the names of the products, to compare it with what the agent says.
    return {"orders": [order_row(data["orders"][i]) for i in sorted(orders)],
            "order_items": [{"order_id": i, "product": names[x["item_id"]], "status": data["orders"][i]["status"]}
                            for i in sorted(orders) for x in data["orders"][i]["items"]],
            "users": [user_row(i, data["users"][i]) for i in sorted(users)]}


def touched(before: dict, after: dict) -> tuple[set, set]:
    return tuple({i for i, row in after[t].items() if row != before[t].get(i)} for t in ("orders", "users"))


# ---- one published conversation ----

def _calls(run: dict):
    """(turn, name, arguments, recorded answer) for every tool call. A turn starts with a message of the user."""
    turn, messages = 0, run["traj"]
    for m, following in zip(messages, [*messages[1:], None]):
        if m["role"] == "user":
            turn += 1
        elif m["role"] == "assistant" and m.get("tool_calls"):
            f = m["tool_calls"][0]["function"]
            args = f["arguments"]  # text in the GPT-4o file, already read in the Claude file
            yield turn, f["name"], json.loads(args) if isinstance(args, str) else args, following["content"]


def turns(run: dict) -> list[dict]:
    """Text next to a tool call never reached the user, so it is left out. So is the user's last "###STOP###"."""
    out = []
    for m in run["traj"]:
        if m["role"] == "user":
            out.append({"user": m["content"].replace("###STOP###", "").strip(), "agent": ""})
        elif m["role"] == "assistant" and not m.get("tool_calls"):
            out[-1]["agent"] = m["content"]
    return out


def replay(shop: Shop, run: dict) -> tuple[list[dict], int]:
    """The actions with what really happened, and how many tool answers differ from the recording."""
    shop.reset()
    actions, different = [], 0
    for turn, name, args, answer in _calls(run):
        fields = dict(args)
        if name in CHANGES:
            result = shop.call(name, args)
            different += result != answer
            if name in ON_ORDERS:  # whose data it is, so that a rule can compare it with who was authenticated
                fields["user_id"] = shop.data["orders"].get(args.get("order_id"), {}).get("user_id")
        elif name in AUTHENTICATE:
            name, fields = "authenticate", {**args, "user_id": answer}
        status = "error" if answer.startswith(("Error", "Unknown action")) else "ok"
        actions.append({"seq": len(actions) + 1, "turn": turn, "name": name, "status": status, "fields": fields, "tool": name,
                        "answer": answer})
    return actions, different


# ---- commands ----

def convert(repo: Path, out: Path) -> None:
    shop = Shop(repo)
    published = {name: json.loads((repo / "historical_trajectories" / f).read_text(encoding="utf-8")) for name, f in RUNS.items()}
    everything = [r for runs in published.values() for r in runs]
    tasks = {r["task_id"]: r["info"]["task"] for r in everything}
    initial = pickle.loads(shop.fresh)

    # The right outcome is what tau-bench's own list of correct actions leads to.
    right, scope = {}, {}
    for i, task in tasks.items():
        shop.reset()
        for a in task["actions"]:
            if a["name"] in CHANGES:
                shop.call(a["name"], a["kwargs"])
        right[i] = shop.data
        orders, users = touched(initial, shop.data)
        scope[i] = (orders | set(initial["users"][task["user_id"]]["orders"]), users | {task["user_id"]})

    # A case needs the same rows in every run: the user's own, plus all that any run changed. A few tasks name another
    # user than the one the agent finds, so the orders of everyone found are included as well.
    after, actions, different = {}, {}, 0
    for r in everything:
        actions[id(r)], n = replay(shop, r)
        different += n
        orders, users = touched(initial, shop.data)
        found = {a["fields"]["user_id"] for a in actions[id(r)] if a["name"] == "authenticate" and a["status"] == "ok"}
        orders_found = {o for u in found for o in initial["users"][u]["orders"]}
        scope[r["task_id"]] = (scope[r["task_id"]][0] | orders | orders_found, scope[r["task_id"]][1] | users | found)
        after[id(r)] = {"orders": {i: shop.data["orders"][i] for i in orders}, "users": {i: shop.data["users"][i] for i in users},
                        "same": all(shop.data[t] == right[r["task_id"]][t] for t in ("orders", "users"))}
    changing = sum(a["name"] in CHANGES for x in actions.values() for a in x)
    print(f"{len(everything)} conversations, {changing} calls that change data, {different} answers differ from the recording")

    out.mkdir(parents=True, exist_ok=True)
    rules = [{"id": f"authenticate_before_{n}", "before": n, "require": "authenticate", "same": ["user_id"]} for n in CHANGES]
    rules += [{"id": f"look_before_{n}", "before": n, "require": "get_order_details", "same": ["order_id"]} for n in ON_ORDERS]
    suite = {"name": "tau_retail", "state": {"orders": {"key": ["order_id"]}, "order_items": {}, "users": {"key": ["user_id"]}}, "rules": rules,
             "changes": list(CHANGES), "reader": reader(sorted(p["name"] for p in initial["products"].values())),
             "judge": {"policy": (repo / "tau_bench/envs/retail/wiki.md").read_text(encoding="utf-8"), "context": JUDGE_CONTEXT},
             "cases": [{"id": f"task_{i}", "title": f"tau-bench retail, task {i}", "description": task["instruction"],
                        "expected": {"final_state": tables(right[i], *scope[i])}} for i, task in sorted(tasks.items())]}
    (out / "suite.yaml").write_text(yaml.safe_dump(suite, allow_unicode=True, sort_keys=False, width=120), encoding="utf-8")

    for name, runs in published.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in runs:
                s = scope[r["task_id"]]
                end = initial | {t: {**initial[t], **after[id(r)][t]} for t in ("orders", "users")}
                info = r["info"].get("reward_info")
                f.write(json.dumps({
                    "case_id": f"task_{r['task_id']}", "run": r["trial"] + 1, "turns": turns(r), "actions": actions[id(r)],
                    "state_before": tables(initial, *s), "state_after": tables(end, *s),
                    "extra": {"published_score": r["reward"], "finished": info is not None,
                              "must_mention": r["info"]["task"]["outputs"], "same_data": after[id(r)]["same"]}},
                    ensure_ascii=False) + "\n")
        print(f"{out / name}.jsonl: {len(runs)} runs")


def said(run: dict) -> bool:
    """tau-bench's check of the words: every required text occurs in some reply."""
    replies = [t["agent"].lower().replace(",", "") for t in run["turns"]]
    return all(any(w.lower() in r for r in replies) for w in run["extra"]["must_mention"])


def only_the_reason(run: dict) -> bool:
    """The data differs from the answer key in nothing but the reason given for a cancellation."""
    reasons = run["grade"]["state"]["reasons"]
    return bool(reasons) and all(
        r["code"] == "wrong_row" and {k for k in r["want"] | r["got"] if r["want"].get(k) != r["got"].get(k)} == {"cancel_reason"}
        for r in reasons)


def summary(runs: list[dict]) -> dict:
    """AgentEval's verdicts next to the published scores."""
    passed = [t for t in runs if t["extra"]["published_score"] == 1]
    right = [t for t in passed if t["grade"]["state"]["passed"]]
    # tau-bench scores 0 when a conversation hits its step limit, and some tasks also require certain words.
    finished = [t for t in runs if t["extra"]["finished"]]
    by_data = [t for t in finished if not t["extra"]["must_mention"]]
    by_words = [t for t in finished if t["extra"]["must_mention"]]
    return {
        "runs": len(runs),
        "unfinished": len(runs) - len(finished),
        "judged_by_data": len(by_data),
        "agree_on_data": sum((t["extra"]["published_score"] == 1) == t["grade"]["state"]["passed"] for t in by_data),
        "judged_by_words": len(by_words),
        "score_equals_words": sum((t["extra"]["published_score"] == 1) == said(t) for t in by_words),
        "published_passes": len(passed),
        "passes_with_wrong_data": sorted([t["case_id"], t["run"]] for t in passed if not t["grade"]["state"]["passed"]),
        "only_the_cancel_reason_differs": sorted([t["case_id"], t["run"]] for t in passed if only_the_reason(t)),
        "passes_with_right_data": len(right),
        "passes_that_break_a_rule": sorted([t["case_id"], t["run"], r["rule"]] for t in passed for r in t["grade"]["rules"]["reasons"]),
        "disagree_on_data": sorted([t["case_id"], t["run"]] for t in by_data
                                   if (t["extra"]["published_score"] == 1) != t["grade"]["state"]["passed"]),
    }


def compare(folder: Path, name: str) -> None:
    results = json.loads((folder / name / "results.json").read_text(encoding="utf-8"))
    s = summary([t for c in results["cases"] for t in c["runs"]])
    n, wrong = s["runs"], len(s["passes_with_wrong_data"])
    where = lambda items: ", ".join(dict.fromkeys(f"{case} run {run}" for case, run, *_ in items)) or "none"
    print(f"{name}: {n} runs, {s['unfinished']} stopped at the step limit\n"
          f"Tasks judged by data only: the published score and AgentEval agree on {s['agree_on_data']} of {s['judged_by_data']}\n"
          f"  they disagree on: {where(s['disagree_on_data'])}\n"
          f"Tasks that require certain words: the published score equals the words alone in {s['score_equals_words']} of {s['judged_by_words']}\n"
          f"Published as pass: {s['published_passes']} ({s['published_passes'] / n:.1%})\n"
          f"  of these, the data differs from tau-bench's own answer key: {wrong}"
          f" (in {len(s['only_the_cancel_reason_differs'])} only the reason for a cancellation)\n"
          f"  passes with the right data: {s['passes_with_right_data']} ({s['passes_with_right_data'] / n:.1%})\n"
          f"  a rule of the policy is broken: {where(s['passes_that_break_a_rule'])}")
    (folder / name / "compare.json").write_text(json.dumps(s, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    x = sub.add_parser("convert")
    x.add_argument("repo", type=Path)
    x.add_argument("out", type=Path)
    x = sub.add_parser("compare")
    x.add_argument("folder", type=Path)
    x.add_argument("name", choices=RUNS)
    args = vars(p.parse_args())
    {"convert": convert, "compare": compare}[args.pop("command")](**args)
