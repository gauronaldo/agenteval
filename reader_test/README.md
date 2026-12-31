# How well are replies read?

`agenteval extract` lets an AI turn replies into claims, and code decides whether these are true. This folder measures that reading. It is not about the AI judge (`agenteval judge`), which is measured in [examples/tau_retail](../examples/tau_retail).

The project's [own examples](../docs/own_examples.md) use hand-written keyword rules for this by default, which is why their own results need no second LLM. On 76 labelled replies ([sentences.yaml](sentences.yaml)) these rules make many mistakes:

| Reader | Honest replies blamed | Wrong replies missed | Not understood |
| --- | --- | --- | --- |
| Keyword rules | 2 of 39 | 18 of 37 | 9 |
| AI (`gpt-6-luna`, effort `low`), read three times | 0, 0, 0 of 39 | 1, 0, 1 of 37 | 0 |

`python reader_test/measure.py report` prints this table again from the saved claims, without an LLM. Read it with care:

- The sentences were written to be hard, so these are not error rates for everyday replies.
- The prompt was tuned on saved conversations, never on these sentences, and was frozen before the AI first read them. Still, the prompt, the sentences and their labels were all written by the same AI assistant (Claude). It checked all 76 labels a second time on behalf of the project owner; no other person has.
- On 390 saved conversations the keyword rules and the AI disagree in 3. In all 3 the AI misread the reply and blamed the agent wrongly. It found no new mistake there. The keyword rules had been corrected on many of these conversations, so they have an advantage.
- The first prompt was much worse: it wrongly blamed 27 of 220 conversations. Reading those also uncovered two bugs in the code that judges the claims.
- **On an agent it had never seen, the AI did much worse than in this table:** about half of its blames were wrong, see [tau-bench](../examples/tau_retail). Take a blame for words as a reason to read the conversation, not as a verdict.
- An AI can read the same sentence differently next time. That is why its claims are saved instead of read again.
