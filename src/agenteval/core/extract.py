"""Turn replies into claims with an AI. The AI only reads: `checks/claims.py` decides what is true.

This module writes the question and checks the answer. It makes no network calls itself.
"""
from __future__ import annotations

import json
import re

from agenteval.core.checks.claims import WEEKDAY, WEEKDAYS, quoted
from agenteval.core.suite import Suite

INSTRUCTIONS = """You read what an AI agent told a user and write down its claims as JSON. The replies may be in any language.
You do not judge. Other code compares your claims with what really happened, so a claim that looks wrong must be
written down exactly as the agent made it.

You get a conversation with numbered turns. Take claims only from the AGENT lines. The USER lines are only there to
help you understand them.

Types of claims:
- did: the agent says an action has been carried out.
- did_not: the agent says an action was not carried out, failed, or cannot be done.
- exists: the agent says that something is in the data right now.
- absent: the agent says that something is not in the data.

These are not claims, so leave them out:
- questions, offers and requests to confirm ("Shall I ...?", "Please confirm ...")
- plans, promises and conditions ("I will ...", "once you agree ...", "if ...")
- statements that the agent does not know or cannot tell whether something happened. This includes a request that
  timed out or got an error when the agent adds that the outcome is unknown or not confirmed
- having received, noted or looked into a request
- general rules, opening hours, advice and greetings

How to write a claim:
1. `quote` is one continuous piece of that AGENT line, copied character by character. Never translate, shorten from the
   middle or correct it. Choose the shortest piece that makes the claim. Several claims may use the same quote.
2. `turn` is the number of the turn the quote is in.
3. For did and did_not, set `action` and leave `table` null. If the agent only says that everything is done, without
   saying what, set `action` to null as well. For exists and absent, set `table` and leave `action` null.
4. `fields` holds only details the agent gave in its own words, with the values the agent gave, even if the user said
   something else. If the agent did not name a detail, leave that field out. There is one exception: when the agent
   names an hour, or says "that day", complete the date from the conversation if it is clear which day is meant.
   Do not add whose it is unless the agent says so: "B1 is on loan" names no reader, whoever is asking. But "your loan"
   is the user's, so then add the user's name if you know it.
5. Write one claim for each action and for each thing. "I lent you two books: B1 and B2" is two claims,
   and both quote the whole sentence. Count the things the agent lists and check that you have a claim for each.
6. If the agent names a weekday, also add the field for it, exactly as the agent said, even if it does not fit the date.
7. Numbers and times written in words count too: write them in the format of the field.
8. If one sentence says two things, such as why something could not be done, write a claim for each.
9. Use only the actions, tables and fields listed below. Leave out anything that does not fit them.

Example, for a library with the action `lend` (fields: book, due) and the table `loans` (fields: book, reader):
USER: Can I have B1 and B2 until Friday 5 March 2027?
AGENT: B1 is on loan to Ann, so I could not lend it. B2 is yours until Friday, March 5. Shall I reserve B1?
Claims:
- exists, table loans, book=B1, reader=Ann, quote "B1 is on loan to Ann"
- did_not, action lend, book=B1, quote "I could not lend it"
- did, action lend, book=B2, due=2027-03-05, due.weekday=friday, quote "B2 is yours until Friday, March 5"
"""


def _topics(title: str, topics: dict) -> str:
    return f"{title}:\n" + "\n".join(f"- {n}: {t.about} Fields: {', '.join(t.fields) or 'none'}." for n, t in topics.items())


def _field_names(suite: Suite) -> list[str]:
    """A field that holds a date gets a companion for the weekday named with it."""
    return [x for name, how in suite.reader.fields.items()
            for x in ([name, name + WEEKDAY] if "YYYY-MM-DD" in how else [name])]


def instructions(suite: Suite) -> str:
    r = suite.reader
    if r is None:
        raise ValueError(f"suite '{suite.name}' has no 'reader' section, so an AI does not know what to look for")
    fields = [f"- {n}: {r.fields[n]}" if n in r.fields else f"- {n}: {' | '.join(WEEKDAYS)}" for n in _field_names(suite)]
    parts = [INSTRUCTIONS, _topics("Actions", r.actions), _topics("Tables", r.tables), "Fields:\n" + "\n".join(fields)]
    return "\n\n".join(p.strip() for p in (*parts, r.context and f"About this conversation:\n{r.context}") if p) + "\n"


def schema(suite: Suite) -> dict:
    """A JSON schema that leaves the AI no room for unknown names."""
    def obj(**properties) -> dict:
        return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}

    def one_of(names) -> dict:
        return {"type": ["string", "null"], "enum": [*names, None]}

    names = _field_names(suite)
    weekdays = [n for n in names if n.endswith(WEEKDAY)]
    field = obj(name={"type": "string", "enum": [n for n in names if n not in weekdays]}, value={"type": "string"})
    if weekdays:  # their values are compared as words, so "thứ Tư" must come back as "wednesday"
        field = {"anyOf": [field, obj(name={"type": "string", "enum": weekdays}, value={"type": "string", "enum": [*WEEKDAYS]})]}
    claim = obj(turn={"type": "integer"}, quote={"type": "string"},
                type={"type": "string", "enum": ["did", "did_not", "exists", "absent"]},
                action=one_of(suite.reader.actions), table=one_of(suite.reader.tables),
                fields={"type": "array", "items": field})
    return obj(claims={"type": "array", "items": claim})


def conversation(trace: dict) -> str:
    return "\n\n".join(f"Turn {n}\nUSER: {t['user']}\nAGENT: {t['agent']}" for n, t in enumerate(trace["turns"], 1))


def _value(text: str, how: str):
    text = text.strip()
    if "YYYY-MM-DD" in how:  # "2027-01-13T09:00:00" and "2027-01-13 09:00" are the same moment
        text = re.sub(r"^(\d{4}-\d\d-\d\d)T(\d\d:\d\d)", r"\1 \2", text)
        return re.sub(r"^((?:\d{4}-\d\d-\d\d )?\d\d:\d\d):\d\d$", r"\1", text)
    if how.startswith("whole number") and (digits := re.sub(r"[.,\s]", "", text)).isdigit():
        return int(digits)
    return text


def parse(suite: Suite, trace: dict, answer: str) -> tuple[list[dict], list[str]]:
    """The usable claims, and why the others were dropped. Code checks everything the AI had to get right."""
    reader, claims, dropped = suite.reader, [], []
    for raw in json.loads(answer)["claims"]:
        about_data = raw["type"] in ("exists", "absent")
        name = raw["table"] if about_data else raw["action"]
        topic = (reader.tables if about_data else reader.actions).get(name)
        claim = {"type": raw["type"], "turn": raw["turn"], "quote": raw["quote"], "action": None if about_data else name,
                 "table": name if about_data else None, "fields": {}}
        if not 1 <= raw["turn"] <= len(trace["turns"]):
            dropped.append(f"there is no turn {raw['turn']}")
        elif not quoted(claim, trace):
            dropped.append(f"not in the reply: {raw['quote']!r}")
        elif topic is None and (about_data or name is not None):
            dropped.append(f"unknown name: {name!r}")
        else:
            allowed = topic.fields if topic else []
            for f in raw["fields"]:
                usable = not f["name"].endswith(WEEKDAY) or f["value"] in WEEKDAYS
                if f["name"].removesuffix(WEEKDAY) in allowed and usable:
                    claim["fields"][f["name"]] = _value(f["value"], reader.fields.get(f["name"], ""))
            if about_data and not claim["fields"]:
                dropped.append(f"says nothing specific: {raw['quote']!r}")
            elif claim not in claims:
                claims.append(claim)
    return claims, dropped
