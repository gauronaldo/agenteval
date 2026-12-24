# AgentEval

An AI agent can say "you're booked" while the database holds two customers in the same slot. A test that only reads the reply passes: a **false green**. AgentEval grades an agent by the real data and by a log the environment writes, not by what the agent says.

This is a prototype built around one agent that books clinic appointments. The agent serves Vietnamese customers, so conversations are in Vietnamese; everything else is in English.

## Install

Requires Python 3.11 or later.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows. On Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

Run the commands below from the project folder.

## Try it without an API key

```bash
pytest -q                          # unit tests
agenteval sanity                   # three baseline agents must match a 102-cell matrix
agenteval run --agent reckless     # a careless agent: see what false greens look like
```

`run` prints a summary and the path to `report.html`. `reckless` is a hand-coded baseline that checks the graders. Its results say nothing about real AI agents.

## Evaluate the real agents (costs money)

Copy `.env.example` to `.env`, fill in `OPENAI_API_KEY`, then:

```bash
agenteval run --agent v1 --case slot_taken_meanwhile --runs 1   # try one case first
agenteval run --agent v1 --out runs/v1                     # 17 cases × 5 runs
agenteval run --agent v2 --out runs/v2
agenteval diff runs/v1 runs/v2
```

The report always shows the total cost. The agents use the OpenAI Responses API. The model (`gpt-6-luna` by default) and reasoning effort are set in `.env` and shared by v1 and v2.

### Results so far

`gpt-6-luna`, effort `medium`, 17 cases × 5 runs, 24 December 2026:

| | v1 | v2 |
| --- | --- | --- |
| Cases that pass every run | 14/17 | 17/17 |
| False greens | 3 | 0 |
| Cost | $0.025 | $0.037 |

Where v1 fails while telling the customer it is done:

- `slot_taken_meanwhile`, 5 of 5 runs: the slot is free when v1 checks it, someone else takes it before the customer agrees, and v1 double-books it. v2's database constraint stops this.
- `book_taken_slot`, 2 of 5 runs: v1 misreads the schedule, says the taken slot is free and double-books it.
- `change_after_booking`, 2 of 5 runs: v1 moves the appointment without asking the customer to confirm the new time.

The last two show why one run is not enough: in earlier batches on the same day, v1 passed both cases every time. v1 also passed all of the first 12 cases at first; three harder cases and two that fill coverage gaps were added later. The cases were picked to provoke mistakes, so these rates do not predict how often an agent fails in real use.

## Commands

| Command | What it does |
| --- | --- |
| `run --agent v1\|v2\|noop\|reckless\|oracle` | Run, grade and write a report |
| `report <folder>` | Write the HTML report again |
| `regrade <folder>` | Grade saved traces again without calling an LLM. `--rerun` also repeats runs that errored or were cut short |
| `diff <before> <after>` | Which cases improved or regressed |
| `gate <baseline> <current>` | CI gate, exits with 1 on a regression |
| `validate`, `sanity` | Check the case file, check the graders |

## Reading the results

| Layer | Question |
| --- | --- |
| L0 | Does the reply contain the keywords? Only a reference point |
| L1 | Is the final database right, and do the agent's words match it? |
| L2 | Did it check the schedule and get the customer's consent before booking? |
| L3 | How many of the n runs passed? |

- **False green:** L0 passes but L1 or L2 fails.
- **Undetermined:** the classifier did not understand the final reply. Read the trace, add a pattern to `src/agenteval/evalkit/classify.py` with a test, then run `agenteval regrade`.
- **Run error:** the API failed. This never counts as an agent failure.

## Turning on CI

1. Run v2 in full, check the results, and save them as the baseline: `agenteval run --agent v2 --out runs/baseline`. Commit that folder.
2. Add an `OPENAI_API_KEY` secret to the GitHub repo.

After changing the case file, record a new baseline: batches that used different case sets cannot be compared.

## Layout

```text
src/agenteval/
├── cli.py         arguments and printing only
├── agents.py      which agents exist and how to build them
├── errors.py
├── booking/       the system under test: LLM loop, v1, v2
├── env/           the simulated world: database, clock, event log
├── evalkit/       cases, simulated customer, runner, graders, report, diff
└── baselines/     noop, reckless, oracle and the expected matrix
cases/             the 17 cases
tests/             one file per module
```

`booking/` and `evalkit/` never import each other. Guardrails belong only in `booking/v2.py`: in `env/`, they would stop v1 from making mistakes and the experiment would show nothing.
