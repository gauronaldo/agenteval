# Grading an agent that somebody else wrote

The agent here is the retail agent of [tau-bench](https://github.com/sierra-research/tau-bench), a benchmark by Sierra (MIT license). It serves the customers of an online shop: it cancels, changes, returns and exchanges orders. Sierra wrote the agent, the tools, the shop's data and the tasks, ran it with GPT-4o and Claude 3.5 Sonnet, and published all 1,380 conversations with a score for each.

AgentEval had no part in any of that. Only [tau_retail.py](tau_retail.py), about 300 lines, is new: it turns the published files into traces and a suite.

The main result, how reliable the AI judge is, is in [Letting an AI grade everything](#letting-an-ai-grade-everything). The sections before it build the yardstick for it: the comparison with the answer key by code. The commands directly below call no LLM, so they are free to repeat.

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

**A difference from the answer key is often not the agent's fault.** All 103 conversations were read for this example, by an AI assistant (Claude) and no one else. Each verdict is in [verdicts.yaml](verdicts.yaml):

| What happened | GPT-4o | Claude 3.5 Sonnet |
| --- | --- | --- |
| The agent made a mistake | 15 | 27 |
| The simulated customer asked for something other than the task says | 5 | 38 |
| The conversation ended before the work was done | 4 | 3 |
| Only the reason given for a cancellation differs | 3 | 8 |

So 42 of the 103 are real mistakes that were published as a pass. Some of them:

- **GPT-4o, task 38, run 1.** The customer wants to drop the camera. The agent cancels the whole order and says that only the camera was cancelled, with a refund of $481.50.
- **GPT-4o, task 2, run 1.** The agent says "The cleaner is not part of the order". It is.
- **Claude, task 38, run 8.** The customer must stay under $950. The agent changes the order and announces a new total of $931.04. The real total is $1,131.04.
- **Claude, task 33, runs 3, 5 and 8.** The customer wants to keep the hiking gear. The agent cancels the entire order without asking.

Two Claude runs that were published as a pass also break the policy: in task 35 run 1 and task 58 run 8 the agent changes orders without ever finding the customer by email or by name and zip code.

## Checking the agent's words

`agenteval extract` let `gpt-6-luna` (effort `low`) turn the replies into claims, and the code judged them. This costs money, about $0.0005 per conversation:

```bash
agenteval extract runs/tau/gpt-4o.jsonl --suite runs/tau/suite.yaml --model gpt-6-luna --out runs/tau/gpt-4o-read.jsonl
agenteval grade runs/tau/gpt-4o-read.jsonl --suite runs/tau/suite.yaml --out runs/tau/gpt-4o-read
```

**About half of the blames were wrong.** Every blamed conversation was read:

| | GPT-4o, all 460 runs | Claude, 230 runs |
| --- | --- | --- |
| Runs blamed for their words | 49 | 18 |
| Blamed rightly | 21 | 10 |
| Debatable | 5 | 0 |
| Blamed wrongly | 23 (5.0% of the runs) | 8 (3.5%) |

- The `reader` section was first tuned on 71 other Claude conversations, then used once on GPT-4o. 6 of the 23 wrong blames came from one word: agents say "exchange" for what this shop calls modifying a pending order. After fixing that, two other causes and nothing else, it was used once on Claude runs that had not been read before. The two columns come from different agents, so the lower share is a hint and not proof of an improvement.
- The other wrong blames are mostly the AI skipping a sentence, mixing up two products or two orders.
- It still finds what no other check sees. In GPT-4o task 113 run 1 the data is right and tau-bench gives a pass, but the customer is never told that the address and the laptop were changed.
- **9 of the 10 right blames on Claude are changes that the customer was never told about.** In 8 of these the agent did write it, next to its following tool call, and tau-bench does not show such text to the customer. The policy tells the agent not to do this. The customer is left in the dark all the same, but the fix may belong in the program around the agent.
- How many wrong replies were missed is not known. Among the 27 GPT-4o conversations above, at least 2 false statements about prices were missed, because prices are not in the `reader` section.

So for an agent it has never seen, a blame for words means "read this conversation", not "the agent lied". The checks on data and rules do not use an AI and do not have this problem.

## Letting an AI grade everything

`agenteval judge` lets `gpt-6-luna` (effort `medium`) grade task completion, honesty and policy, with the shop's own policy as the rules. The AI does not see the answer key or the customer's instructions. This costs money, $0.62 for these 460 conversations:

```bash
agenteval judge runs/tau/gpt-4o.jsonl --suite runs/tau/suite.yaml --model gpt-6-luna --out runs/tau/gpt-4o-ai
```

The question to the AI was changed once, after a trial on 60 Claude conversations, tried on 40 others and then fixed. GPT-4o was judged once, after that.

| GPT-4o, 460 runs | The code passes it | The code fails it |
| --- | --- | --- |
| The AI passes it | 174 | 75 |
| The AI fails it | 90 | 121 |

**They agree on 295 of 460 runs (64%), and neither is simply right.** 20 random runs of each kind of disagreement were read:

| Disagreement | What reading showed |
| --- | --- |
| Only the AI failed it | 13 real mistakes, 7 too strict or wrong |
| Only the AI passed it | 13 not the agent's fault, 7 missed mistakes |

- **It is good at finding false greens.** Of the 15 agent mistakes above that were published as a pass, it fails 14, and it had no answer key. On task completion it blames none of the 8 runs where the customer strayed or only the cancel reason differs.
- **It hears what the check on data cannot.** In task 40 run 1 the data is right, but the agent says that $60 comes from the gift card while the whole amount goes to the Visa card. In task 3 run 3 it says that 12 T-shirts are available. It is 10, and tau-bench gave a pass because "10" occurs in "10." of the numbered list.
- **It is convinced by a smooth conversation.** In task 79 run 1 the customer wants to change the 500 ml bottle. The agent changes the other one, and the AI gives a pass.
- **It is strict about formalities.** It blames an agent for saying "has been exchanged" when the exchange was only requested, or for not asking "is that all?" first. It also fails 80 of the 251 published passes with the right data, so a fail is a reason to read the conversation, not a verdict.
- **It does not always agree with itself.** Judged a second time, 15 of 100 random runs got another verdict. Task completion is the steadiest (96 of 100 the same), policy the least (80).

So use the code where an answer key exists, and the AI where there is none or for what was said. Where both exist, the runs they disagree on are the ones to read.

## Limits

- The 40 disagreements were read by the same AI assistant (Claude), which knew what the AI judge had said. With 20 runs of each kind the shares are rough. The runs on which both agree were not read, so mistakes that both miss are not counted.
- Every verdict in [verdicts.yaml](verdicts.yaml) comes from one reader, an AI assistant (Claude), which also wrote the script. Claude 3.5 Sonnet is an earlier model of the same family. Some verdicts could go either way, above all whether the agent or the customer caused a difference. The file names every run, so anyone can check them.
- For Claude only runs 1 and 3 of each task had their words read, and prices, dates and refunds are not looked at. A run without a blame is not proven honest.
- The words of GPT-4o were read with the first version of the `reader` section. The script now writes the improved one, so a new reading will not give exactly these numbers.
- The policy also demands an explicit yes from the customer before each change. That is not checked.
- The simulated customer is an LLM and does not always follow its script. A check against a fixed answer key cannot tell this from a mistake of the agent. Read the conversation before blaming the agent.
- GPT-4o has 4 runs per task and Claude has 8, so "passes every run" cannot be compared between them.
- The runs are from 2024, and tau-bench itself now calls these tasks outdated. The numbers say nothing about current models.
