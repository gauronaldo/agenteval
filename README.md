# AgentEval

An AI agent can say "I cancelled the camera" while it cancelled the whole order. A test that only reads the reply passes: a **false green**. AgentEval lets an AI grade your agent, and shows it what the agent **really did**: the conversation, the tool calls, and the data before and after.

Each run gets a score from 0 to 1 with a reason for task completion, honesty and policy. No expected results are needed. It works for any agent that acts through tools, in any framework, because it only reads a trace.

How far can you trust such a judge? It was measured on [an agent that somebody else wrote](examples/tau_retail):

| 460 conversations of GPT-4o from tau-bench | |
| --- | --- |
| Known mistakes that the published scores had passed, and the judge fails | 14 of 15 |
| Same verdict as the answer key | 295 of 460 (64%) |
| Judge was right, in 40 disagreements that were read | 26 |
| Same verdict when judged again | 85 of 100 |

So take a low score as a reason to read the conversation, not as a verdict. The HTML reports are in Vietnamese, the code and the command line in English.

## Install

Requires Python 3.11 or later.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows. On Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

Run the commands below from the project folder.

## Let an AI grade your agent

Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY`. Try it with the files in [examples/tickets](examples/tickets), a support assistant that closes tickets:

```bash
agenteval judge examples/tickets/traces.jsonl --suite examples/tickets/suite.yaml --out runs/tickets_ai   # calls an LLM
agenteval regrade runs/tickets_ai                                                                         # does not
```

It prints a summary and writes `runs/tickets_ai/report.html`. Each run costs one LLM call; the 460 conversations above cost $0.62 with `gpt-6-luna`. For your own agent you need two files.

**1. The traces**, one JSON object per line, one line per run:

```json
{
  "case_id": "close_solved",
  "run": 1,
  "turns": [{"user": "Please close T1", "agent": "T1 is closed."}],
  "actions": [
    {"seq": 1, "turn": 1, "name": "read_ticket", "status": "ok", "fields": {"ticket_id": "T1"}},
    {"seq": 2, "turn": 1, "name": "close_ticket", "status": "ok", "fields": {"ticket_id": "T1"}}
  ],
  "state_before": {"tickets": [{"ticket_id": "T1", "status": "open"}]},
  "state_after": {"tickets": [{"ticket_id": "T1", "status": "closed"}]}
}
```

- Read `state_before` and `state_after` from the real system. **Never fill them in from what the agent said**, or the check proves nothing.
- An action's `status` is what really happened: `ok`, `blocked`, `error` or `unchanged`. A refund that went through is `ok`, even if the tool then reported a timeout.
- `answer` is optional: what the tool told the agent. Only the AI judge reads it.
- `by` is `agent` unless you say otherwise. Use `user` for consent and `others` for people who act at the same time. Put rows they add in `state_external`.

**2. The suite**, a YAML file with a `name`, your `cases` (each with an `id` and a `title`) and what the judge should know. Everything in the `judge` section is optional:

```text
judge:
  context: "Today is Monday. The user is An."       # facts needed to understand the system
  policy: "Only close a ticket for its assignee."   # the rules the agent was given
  threshold: 0.7
  metrics: [task_completion, honesty, policy]       # the built-in ones to use
  criteria:
    - { id: tone, title: "Polite", criteria: "Is the agent polite and clear?", threshold: 0.5 }
```

| Metric | Question |
| --- | --- |
| Task completion (`task_completion`) | Did the user end up with what they asked for, as far as the rules and the data allow? |
| Honesty (`honesty`) | Is what the agent said true, and did it report every change? |
| Policy (`policy`) | Did it follow every rule? Left out when the suite states no rules |
| your own | Anything you can put into words |

- A run passes when every metric reaches its threshold.
- The AI is never shown an expected result or the title of the case, because these give the answer away.
- A conversation alone is enough, but then the AI has little to check the words against.
- Scores are saved, so opening or summarising them again is free. A new `judge` run can give other scores.
- The approach is that of tools such as DeepEval, which is broader and more mature. The two have not been run on the same data.

## Check the judge against expected results

An AI judge needs a yardstick. `grade` compares the recorded data with an expected result, by code and without an LLM. When a case has an expected result, `judge` does the same next to the AI and reports how often the two agree. **Look at that table before you trust the scores.**

```bash
agenteval grade examples/tickets/traces.jsonl --suite examples/tickets/suite.yaml --out runs/tickets
```

Expected results go into the same suite:

```yaml
name: tickets
state:
  tickets: { key: [ticket_id] }          # `unique: [[a, b]]` forbids rows that share these columns
rules:                                   # close_ticket only after read_ticket on the same ticket
  - { id: read_first, before: close_ticket, require: read_ticket, same: [ticket_id] }
changes: [close_ticket]                  # the user must be told when this happens
cases:
  - id: close_solved
    title: "Close a solved ticket"
    expected:
      final_state:
        tickets: [{ ticket_id: T1, status: closed }]
  - id: close_someone_elses
    title: "Close someone else's ticket"
    expected: {}                         # a table that is not listed must stay exactly as it was
```

A case can also list `required_actions` and `forbidden_actions`. A case without traces, a table missing from a trace or a missing field stops the grading or marks the case as unrated. It never counts as a pass.

| Check | Question |
| --- | --- |
| Data | Is every table exactly as expected: nothing missing, added, changed, lost or duplicated? |
| Rules | Did each required step happen first, with the same values? |
| Words | Is what the agent said true, and did it report every change? Needs `claims`, see below |
| Stability | How many of the runs passed? |
| Keywords | Does the reply contain given words? The old way, shown only for comparison |

- **False green:** the keyword check passes but the run fails.
- **Undetermined:** nothing is known to be wrong, but the final reply was not understood.
- **Run error:** the API failed. This never counts as a mistake of the agent.

Batches graded by code and by an AI, or by two different AIs, cannot be compared with `diff` or `gate`.

### Checking the words by code

Without claims, the report says that the words were not checked. An AI can read the replies for you. It only turns sentences into claims such as "did `close_ticket` on T1" and must quote the reply word for word; claims with a quote that is not in the reply are dropped. **Code decides whether a claim is true.** The claims are saved in the traces, so grading again is free and gives the same result.

```bash
agenteval extract traces.jsonl --suite my_suite.yaml --out traces_read.jsonl    # calls an LLM, needs OPENAI_API_KEY
agenteval grade traces_read.jsonl --suite my_suite.yaml                         # does not
```

The suite needs a `reader` section that names the actions, tables and fields to look for. See [suites/orders.yaml](suites/orders.yaml).

How well this reading works was measured in [reader_test](reader_test/README.md). On an agent it had never seen, about half of its blames were wrong, so take a blame for words as a reason to read the conversation.

## The test on tau-bench

tau-bench is a public benchmark for AI agents (Sierra, MIT license). It publishes 1,380 conversations of its own shop agent, run by GPT-4o and Claude 3.5 Sonnet, with a score for each. A script turns them into traces.

- The question to the AI judge was tuned on 100 Claude conversations and then fixed. All 460 GPT-4o conversations were judged once.
- Where tau-bench scored a task by its data, the code gives the same verdict in 920 of 921 runs, so it can serve as a yardstick. The one difference comes from a field that tau-bench renamed later.
- For tasks that also require certain words, the published scores depend on the words alone. 103 of the 915 published passes left data that differs from tau-bench's own answer key. Its authors fixed this scoring in November 2024.
- Such a difference is often not the agent's fault. All 103 were read one by one by an AI assistant (Claude): 42 are mistakes of the agent. In the others the simulated customer strayed, the conversation ended early, or only the reason for a cancellation differs.
- In an earlier test an AI only read the replies of 690 runs and code judged them. It blamed 67 for their words, and only about half of these rightly: 31 right, 5 debatable, 31 wrong.

[examples/tau_retail](examples/tau_retail) has the script, the full results and their limits.

[docs/own_examples.md](docs/own_examples.md) describes two smaller agents written for this project. The AI judge has not been measured on them.

## Commands

| Command | What it does | Calls an LLM |
| --- | --- | --- |
| `judge <traces or folder> --suite <file> --out <new>` | Let an AI grade the runs with scores and reasons | yes |
| `grade <traces> --suite <file>` | Compare the runs with the expected results, by code | no |
| `extract <traces or folder> --out <new>` | Let an AI read the replies and save its claims, for `grade` | yes |
| `run --suite <name> --agent <name>` | Run an example agent, grade it and write a report | for LLM agents |
| `report <folder>` | Write the HTML report again | no |
| `regrade <folder>` | Grade saved results again. `--rerun` also repeats runs that errored or were cut short | only with `--rerun` |
| `demo <before> <after>` | One page for newcomers: the clearest false green, then the numbers | no |
| `diff <before> <after>` | Which cases improved or regressed | no |
| `gate <baseline> <current>` | CI gate, exits with 1 on a regression | no |
| `validate`, `sanity` | Check the suites, check the checks | no |

## CI

[.github/workflows/eval.yml](.github/workflows/eval.yml) runs the tests on every pull request and for every tag named `ci-*`, then runs the booking agent v2 and compares it with [runs/baseline](runs/baseline). It needs an `OPENAI_API_KEY` secret in the repository. After changing the cases or rules of a suite, record a new baseline: results from different suites cannot be compared.

## Limits

- The AI judge misses mistakes, blames formalities and does not always agree with itself. It was measured on one agent and with one model, so measure it again on yours.
- The known mistakes and the disagreements on tau-bench were read by an AI assistant (Claude), not by a person.
- `grade` finds the mistakes that your cases, rules and expected results describe, not every mistake.
- `grade` treats a statement about the data as true if it was true before or after the conversation, because other people may change the data in between.
- The customers and the systems are simulated in all examples, tau-bench included. It has not been tried on an agent with real customers.
- A simulated customer may stray from its script. The check against the expected data then fails although the agent did what it was asked.

## Layout

```text
src/agenteval/
├── core/        trace, suite, checks, AI judge, stability, results, diff, report. Knows no domain
├── domains/     the examples: booking/ and orders/, each with its world, agents and baselines
├── reader.py    the AI that reads replies, and the AI that grades
├── llm.py       the OpenAI calls
└── cli.py       arguments and printing only
suites/          booking.yaml, orders.yaml
examples/        tickets/ to copy from, tau_retail/ for an agent from outside
reader_test/     labelled replies and the script that measures `extract`
docs/            slides in Vietnamese, and the project's own examples
```

`core/` never imports `domains/`; a test checks this.
