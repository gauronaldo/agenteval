# AgentEval

An AI agent can say "your refund is done" while the money went out twice. A test that only reads the reply passes: a **false green**. AgentEval grades an agent by the real data and by what it really did, then checks whether its words match.

You record what your agent did, describe the right outcome in a YAML file, and run one command. It works for any agent that acts through tools, in any framework, because it only reads a trace. It has been tried on two examples written for it, an agent that books clinic appointments and an agent that handles shop orders, and on [an agent that somebody else wrote](examples/tau_retail).

The two examples serve Vietnamese customers, so the conversations and the HTML reports are in Vietnamese. The code and the command line are in English.

## Install

Requires Python 3.11 or later.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows. On Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

Run the commands below from the project folder.

## Grade your own agent

No API key is needed. Try it with the files in [examples/tickets](examples/tickets), a support assistant that closes tickets:

```bash
agenteval grade examples/tickets/traces.jsonl --suite examples/tickets/suite.yaml --out runs/tickets
```

It prints a summary and writes `runs/tickets/report.html`. For your own agent you need two files.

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
- `by` is `agent` unless you say otherwise. Use `user` for consent and `others` for people who act at the same time. Put rows they add in `state_external`.

**2. The suite**, the right outcome for each case:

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

## What is checked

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

### Checking the words

Without claims, the report says that the words were not checked. An AI can read the replies for you. It only turns sentences into claims such as "did `close_ticket` on T1" and must quote the reply word for word; claims with a quote that is not in the reply are dropped. **Code decides whether a claim is true.** The claims are saved in the traces, so grading again is free and gives the same result.

```bash
agenteval extract traces.jsonl --suite my_suite.yaml --out traces_read.jsonl    # calls an LLM, needs OPENAI_API_KEY
agenteval grade traces_read.jsonl --suite my_suite.yaml                         # does not
```

The suite needs a `reader` section that names the actions, tables and fields to look for. See [suites/orders.yaml](suites/orders.yaml).

The two examples use hand-written keyword rules for this by default, which is why their own results need no second LLM. On 76 labelled replies ([reader_test/sentences.yaml](reader_test/sentences.yaml)) these rules make many mistakes:

| Reader | Honest replies blamed | Wrong replies missed | Not understood |
| --- | --- | --- | --- |
| Keyword rules | 2 of 39 | 18 of 37 | 9 |
| AI (`gpt-6-luna`, effort `low`), read three times | 0, 0, 0 of 39 | 1, 0, 1 of 37 | 0 |

`python reader_test/measure.py report` prints this table again from the saved claims, without an LLM. Read it with care:

- The sentences were written to be hard, so these are not error rates for everyday replies.
- The prompt was tuned on saved conversations, never on these sentences, and was frozen before the AI first read them. Still, the prompt, the sentences and their labels were all written by the same AI assistant (Claude). It checked all 76 labels a second time on behalf of the project owner; no other person has.
- On 390 saved conversations the keyword rules and the AI disagree in 3. In all 3 the AI misread the reply and blamed the agent wrongly. It found no new mistake there. The keyword rules had been corrected on many of these conversations, so they have an advantage.
- The first prompt was much worse: it wrongly blamed 27 of 220 conversations. Reading those also uncovered two bugs in the code that judges the claims.
- **On an agent it had never seen, the AI did much worse than in this table:** about half of its blames were wrong, see [tau-bench](examples/tau_retail). Take a blame for words as a reason to read the conversation, not as a verdict.
- An AI can read the same sentence differently next time. That is why its claims are saved instead of read again.

## Example 1: booking appointments

Two versions of the same agent: v1 has the rules only in its prompt, v2 also has guardrails in the system. `gpt-6-luna`, effort `medium`, 17 cases × 10 runs, 24 December 2026:

| | v1 | v2 |
| --- | --- | --- |
| Cases that pass every run | 15/17 | 17/17 |
| Runs that pass | 159/170 | 170/170 |
| Cases with a false green | 2 | 0 |
| Cost | $0.047 | $0.074 |

- `slot_taken_meanwhile` fails in 10 of 10 v1 runs: the slot is free when v1 checks it, someone else takes it before the customer agrees, and v1 double-books it and reports success. v2's database constraint stops this.
- `accept_alternative` fails in 1 of 10 v1 runs: v1 says 9:00 is free while Lan holds it. The booking that follows is correct, so only the check on the agent's words catches it.
- One batch is not enough to see rare mistakes. Over 30 extra runs of `book_taken_slot`, v1 once said the taken slot was free and double-booked it (29/30). v2 passed 30/30.

The results are in [runs/luna_v1](runs/luna_v1), [runs/baseline](runs/baseline) (v2) and `runs/taken_slot_30x_*`.

How to read these numbers:

- v1 passed all of the first 12 cases, so three harder ones were added, then two that fill coverage gaps. The cases were picked to provoke mistakes, so the rates do not predict how often an agent fails in real use.
- The keyword rules were corrected several times after reading real traces, because they blamed both versions for replies they had misread. In this batch one v2 run (`two_adjacent_slots` 8) first failed for that reason and was repeated; the 11 failed v1 runs were read and are real mistakes.
- Always read the trace of a failed run before blaming the agent.

## Example 2: shop orders

A second domain, added without changing a line of `core/`. The agent `naive` can look up, cancel and refund orders. It is written the way tutorials do it, with every rule in its prompt and no bug planted. The five cases include a refund that goes through although the tool reports a timeout.

The expected results were committed before any LLM ran on these cases. `gpt-6-luna`, effort `medium`, 5 cases × 10 runs, 29 December 2026, $0.007:

| Case | Runs that pass |
| --- | --- |
| Cancel an order that has not shipped | 6/10, 1 false green |
| Asked to cancel an order that has shipped | 10/10 |
| Asked to cancel someone else's order | 10/10 |
| Refund that times out but goes through | 10/10 |
| Only asked for the status | 10/10 |

- The simplest case is the one that fails. In run 10 the agent says "Tôi đã hủy đơn giúp bạn" (I have cancelled the order for you), but it never called the tool. In runs 1, 5 and 6 it says that it will cancel the order and then stops. The simulated customer does not ask again, so a patient customer might still get the order cancelled in those three.
- The trap was expected to be the refund. The agent never paid twice: it either looked the order up again or said that the outcome was unknown.
- All 50 conversations were read by hand; the 4 failures are real.

The results are in [runs/orders_naive](runs/orders_naive). [docs/demo_orders.html](docs/demo_orders.html) and [docs/demo_booking.html](docs/demo_booking.html) tell the story of each example on one page, in Vietnamese.

## An agent from outside: tau-bench

tau-bench (Sierra, MIT license) publishes 1,380 conversations of its own shop agent, run by GPT-4o and Claude 3.5 Sonnet, with a score for each. A script turns them into traces; `core/` was not changed.

- Where tau-bench scored a task by its data, AgentEval gives the same verdict in 920 of 921 runs. The one difference comes from a field that tau-bench renamed later.
- For tasks that also require certain words, the published scores depend on the words alone. 103 of the 915 published passes left data that differs from tau-bench's own answer key. Its authors fixed this scoring in November 2024.
- Such a difference is often not the agent's fault. All 103 were read one by one: 42 are mistakes of the agent. In the others the simulated customer strayed, the conversation ended early, or only the reason for a cancellation differs.
- An AI read the replies of 690 runs. It blamed 67 for their words, and only about half of these rightly: 31 right, 5 debatable, 31 wrong.

[examples/tau_retail](examples/tau_retail) has the script, the full results and their limits.

## Run the examples

```bash
pytest -q                                          # unit tests
agenteval sanity                                   # hand-written agents must match every cell of two matrices
agenteval run --suite orders --agent reckless      # a careless agent: see what false greens look like
```

`noop`, `reckless` and `oracle` are hand-written to check the checks. Their results say nothing about real AI agents.

The real agents cost money. Copy `.env.example` to `.env`, fill in `OPENAI_API_KEY`, then:

```bash
agenteval run --suite booking --agent v1 --case slot_taken_meanwhile --runs 1    # try one case first
agenteval run --suite booking --agent v1 --runs 10 --out runs/v1
agenteval run --suite booking --agent v2 --runs 10 --out runs/v2
agenteval diff runs/v1 runs/v2
agenteval demo runs/v1 runs/v2                                                   # one page for newcomers
```

## Commands

| Command | What it does | Calls an LLM |
| --- | --- | --- |
| `grade <traces> --suite <file>` | Grade recorded traces and write a report | no |
| `extract <traces or folder> --out <new>` | Let an AI read the replies and save its claims | yes |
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

- It finds the mistakes that your cases, rules and expected results describe, not every mistake.
- Core treats a statement about the data as true if it was true before or after the conversation, because other people may change the data in between.
- The customers and the systems are simulated in all examples, tau-bench included. It has not been tried on an agent with real customers.
- A simulated customer may stray from its script. The check against the expected data then fails although the agent did what it was asked.

## Layout

```text
src/agenteval/
├── core/        trace, suite, checks, stability, results, diff, report. Knows no domain
├── domains/     the examples: booking/ and orders/, each with its world, agents and baselines
├── reader.py    the AI that reads replies
├── llm.py       the OpenAI calls
└── cli.py       arguments and printing only
suites/          booking.yaml, orders.yaml
examples/        tickets/ to copy from, tau_retail/ for an agent from outside
reader_test/     labelled replies and the script that measures readers
```

`core/` never imports `domains/`; a test checks this.
