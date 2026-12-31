# Two agents written for this project

An agent that books clinic appointments and one that handles shop orders. Both serve Vietnamese customers. They were graded by code (`agenteval grade`), not by the AI judge, and served to build and test the checks.

## Booking appointments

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

The results are in [runs/luna_v1](../runs/luna_v1), [runs/baseline](../runs/baseline) (v2) and `runs/taken_slot_30x_*`.

How to read these numbers:

- v1 passed all of the first 12 cases, so three harder ones were added, then two that fill coverage gaps. The cases were picked to provoke mistakes, so the rates do not predict how often an agent fails in real use.
- The keyword rules were corrected several times after reading real traces, because they blamed both versions for replies they had misread. In this batch one v2 run (`two_adjacent_slots` 8) first failed for that reason and was repeated; the 11 failed v1 runs were read and are real mistakes.
- Always read the trace of a failed run before blaming the agent.

## Shop orders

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

The results are in [runs/orders_naive](../runs/orders_naive). [docs/demo_orders.html](demo_orders.html) and [docs/demo_booking.html](demo_booking.html) tell the story of each example on one page, in Vietnamese.

## Run them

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
