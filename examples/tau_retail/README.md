# Grading an agent that somebody else wrote

The agent here is the retail agent of [tau-bench](https://github.com/sierra-research/tau-bench), a benchmark by Sierra (MIT license). It serves the customers of an online shop: it cancels, changes, returns and exchanges orders. Sierra wrote the agent, the tools, the shop's data and the tasks, ran it with GPT-4o and Claude 3.5 Sonnet, and published all 1,380 conversations with a score for each.

AgentEval had no part in any of that. Only [tau_retail.py](tau_retail.py), about 250 lines, is new: it turns the published files into traces and a suite. Nothing in `core/` was changed. No LLM is called, so it is free to repeat.

```bash
git clone https://github.com/sierra-research/tau-bench
git -C tau-bench checkout 59a200c
python examples/tau_retail/tau_retail.py convert tau-bench runs/tau
agenteval grade runs/tau/gpt-4o.jsonl --suite runs/tau/suite.yaml --out runs/tau/gpt-4o
python examples/tau_retail/tau_retail.py compare runs/tau gpt-4o              # also: sonnet-3.5
```

This runs code from the tau-bench folder, so read it first if you use another version.

## Where the data comes from

The published files hold the conversation and the tool calls, not the shop's data. `convert` repeats each of the 2,018 calls that change data on tau-bench's own database with tau-bench's own tools. All 2,018 answers are the same as in the recording, so the data at the end is what the agent really left behind.

- **Expected data:** the result of tau-bench's own list of correct actions for the task.
- **Rules**, from the policy that the agent was given: find out who the customer is before changing anything of theirs, and look at an order before changing it. The second is this example's reading of the policy.

## Does AgentEval agree with the published scores?

Where tau-bench scored a task by its data, yes:

| | GPT-4o | Claude 3.5 Sonnet |
| --- | --- | --- |
| Finished runs scored by data only | 306 | 615 |
| AgentEval agrees | 306 | 614 |

The one difference is task 111, run 3. The agent did not "update" an address that was already right. When tau-bench scored it, the address in its data still had a field called `province` while the tool wrote `state`, so leaving the address alone counted as a mistake. tau-bench renamed the field in January 2025 (404f33e). On the data from before that change, repeating tau-bench's own comparison gives the published score in all 921 runs.

## What the published scores do not show

About a third of the tasks also require the agent to say something, such as an amount. In all 456 finished runs of these tasks the published score is the result of **the words alone**, whatever happened to the data:

| | GPT-4o | Claude 3.5 Sonnet |
| --- | --- | --- |
| Runs | 460 | 920 |
| Published as pass | 278 (60.4%) | 637 (69.2%) |
| of these, the data differs from tau-bench's own answer key | 27 | 76 |
| Pass when the data must be right too | 251 (54.6%) | 561 (61.0%) |

**This is not news to tau-bench.** Its authors fixed the scoring in November 2024 (718ffa1, "The reward should be zero if the database state is incorrect"). The published conversations still carry scores that follow the older rule.

**A difference from the answer key is not always the agent's fault.** All 27 GPT-4o conversations were read for this example, by an AI assistant (Claude) and no one else:

| What happened | Runs |
| --- | --- |
| The agent made a mistake | 14: task 2 (runs 1, 2, 4), 3 (2), 4 (1, 4), 29 (2, 4), 30 (4), 36 (1), 54 (1), 62 (3), 76 (1, 2) |
| The simulated customer asked for something other than the task says | 5: task 37 (4), 62 (1, 2), 63 (1), 104 (2) |
| The simulated customer ended the conversation before the agent could act | 4: task 3 (4), 29 (3), 70 (1), 96 (3) |
| Only the reason given for the cancellation differs | 4: task 38 (1 to 4) |

So about half are real mistakes that were published as a pass. Three of them:

- **Task 62, run 3.** The customer wants to drop one speaker. The agent cancels the whole order without asking for a confirmation, then says: "The total price of your remaining order, after cancelling the Bluetooth speaker, is $1,016.76." There is no remaining order.
- **Task 54, run 1.** The customer first agrees to return everything, and the agent files the return of the boots too. Later the customer says "Keep the boots then". The agent does not say that the return is already filed, and it stands.
- **Task 2, run 1.** The agent says "The cleaner is not part of the order". It is.

The 76 Claude runs were not all read. In 8 of them only the cancellation reason differs; how the other 68 divide is unknown.

Two Claude runs that were published as a pass also break the policy: in task 35 run 1 and task 58 run 8 the agent changes orders without ever finding the customer by email or by name and zip code.

## Limits

- The agent's words were not graded. That needs `agenteval extract`, which calls an LLM and costs money. The quotes above come from reading.
- The policy also demands an explicit yes from the customer before each change. That is not checked.
- The simulated customer is an LLM and does not always follow its script. A check against a fixed answer key cannot tell this from a mistake of the agent. Read the conversation before blaming the agent.
- GPT-4o has 4 runs per task and Claude has 8, so "passes every run" cannot be compared between them.
- The runs are from 2024, and tau-bench itself now calls these tasks outdated. The numbers say nothing about current models.
