# One call against orchestration, on two GLM models (January 2027)

These are the results of [a protocol](../../PROTOCOL-2027-01.md) that was published before any data
was collected. Everything ran on 2 January 2027 with Volante 0.11.1.

**The answers in the `.runs.jsonl` files were written by AI models**: GLM-5.3-Flash and GLM-5.4 from
Z.ai, called through its API. They are here as evidence, not as code to use.

## Main result

**No difference was shown.** Over 19 goals with GLM-5.3-Flash, orchestration scored 0.053 more than
one call [95% interval -0.058 to +0.163]. So the largest gain the interval still allows is 0.163.

| GLM-5.3-Flash | One call | Orchestration | Agentic |
|---|---|---|---|
| Mean score, from 0 to 1 | 0.947 | 1.000 | 0.947 |
| Goals solved in full, of 19 | 18 | 19 | 18 |
| Cost | $0.14 | $0.79 | $0.36 |
| Cost, against one call | 1.0x | 5.5x | 2.5x |
| Median time for a goal | 122 s | 633 s | 227 s |

One call already solved 18 of the 19 goals in full, so almost nothing was left to gain. With the
spread found here, 19 goals have an 80% chance of showing a real difference of 0.156. A smaller one
can exist without being seen.

## The one goal that differs

`guardkit` asks for 24 functions in one module.

- **One call** wrote all 24. One docstring has an example with `"""` in it, which ends the docstring
  too early. Python cannot load the file, so the score is 0. With that one example replaced, the
  module passes every hidden test. That was checked afterwards and does not count.
- **Orchestration** gave the functions to two workers. One of them made the same mistake in the same
  function. The next worker had to join the two halves and run the result. It reported the mistake
  and corrected it. The score is 1.
- **The agentic arm** used all 65,536 tokens that this study allows for a call before it gave an
  answer. The score is 0.

So a second look helped here. Each arm ran once, so this does not say how often it would.

Finding such a mistake does not take orchestration. Volante's verifier was run afterwards on the
saved answer of the single call, with three checks taken from the goal. It reported
`checks could not run: SyntaxError: unterminated string literal (detected at line 584)`.

## GLM-5.4 on the six `wide` goals

These goals need edits in several files of a small project. **None showed a difference.** Five of
the six were measured, and all five have full marks in every arm. With only ties, the interval has
no width and proves nothing more.

| GLM-5.4, 5 goals | One call | Orchestration | Agentic |
|---|---|---|---|
| Mean score | 1.000 | 1.000 | 1.000 |
| Cost | $0.12 | $1.95 | $0.49 |
| Cost, against one call | 1.0x | 15.8x | 4.0x |
| Median time of a goal | 37 s | 254 s | 68 s |

The sixth goal, `gradekit_kind`, was not measured: the cap was reached while it ran. What it had
answered by then is in the file, but it is not scored.

## Each suite

| Suite | Goals | Arm | Mean | Minus one call | 95% interval | Better, equal, worse | Cost, against one call |
|---|---|---|---|---|---|---|---|
| `eval` | 9 | orchestration | 1.000 (one call 1.000) | +0.000 | +0.000 to +0.000 | 0, 9, 0 | 4.4x |
| `eval` | 9 | agentic | 1.000 (one call 1.000) | +0.000 | +0.000 to +0.000 | 0, 9, 0 | 2.3x |
| `depth` | 2 | orchestration | 1.000 (one call 0.500) | +0.500 | -5.853 to +6.853 | 1, 1, 0 | 4.0x |
| `depth` | 2 | agentic | 0.500 (one call 0.500) | +0.000 | +0.000 to +0.000 | 0, 2, 0 | 1.9x |
| `repo` | 8 | orchestration | 1.000 (one call 1.000) | +0.000 | +0.000 to +0.000 | 0, 8, 0 | 10.9x |
| `repo` | 8 | agentic | 1.000 (one call 1.000) | +0.000 | +0.000 to +0.000 | 0, 8, 0 | 4.0x |
| all | 19 | orchestration | 1.000 (one call 0.947) | +0.053 | -0.058 to +0.163 | 1, 18, 0 | 5.5x |
| all | 19 | agentic | 0.947 (one call 0.947) | +0.000 | +0.000 to +0.000 | 0, 19, 0 | 2.5x |
| `wide`, GLM-5.4 | 5 | orchestration | 1.000 (one call 1.000) | +0.000 | +0.000 to +0.000 | 0, 5, 0 | 15.8x |
| `wide`, GLM-5.4 | 5 | agentic | 1.000 (one call 1.000) | +0.000 | +0.000 to +0.000 | 0, 5, 0 | 4.0x |

Two `depth` goals are too few for a useful interval.

## Other results

- Only two answers scored below 1, both on `guardkit`. Both were read, and both were graded rightly.
- Ten goals ask for tests and a README. Every answer to them had both, in every arm.
- Orchestration always gave an answer.

## How it ran

- **One round.** The protocol allows up to three. After the first, US$1.14 of the US$2.60 for pass 1
  was left, and a second round needed US$1.56. Nothing was missing from the first.
- **Calls.** Pass 1 made 249 calls. None failed, none was cut off by a time limit, and none had to
  wait for a free slot. One reached its length limit: the agentic answer to `guardkit`.
  Pass 2 made 85 calls, one at a time, and none failed.
- **Cap of pass 2.** It was US$2.87. The pass ended at US$2.91, because a call that is under way
  still finishes.
- **Spending.** US$4.57 of the US$5, computed from the tokens that the API reported and the list
  prices.

| What | US$ |
|---|---|
| Check runs on `slugify` | 0.16 |
| Trial runs on other goals, before version 0.11.1 | 0.20 |
| Pass 1 | 1.30 |
| Pass 2 | 2.91 |

Five calls of the trial runs were stopped by hand and reported no tokens. They are not in the table.
They can have cost US$0.16 at most, and the cap of pass 2 was lowered by that amount.

## Limits

[The protocol](../../PROTOCOL-2027-01.md#known-limits) lists those that were known before. These
matter most for reading the result:

- Every goal ran once in each arm.
- The goals are easy for a model like this. The result says nothing about harder ones.
- Claude Code, an AI agent, prepared the study, ran it and read the answers that scored below 1.

## Every goal

Each cell gives one call, orchestration and agentic, in that order.

| Goal | Score | Cost in US cents | Time in seconds |
|---|---|---|---|
| **GLM-5.3-Flash** | | | |
| `slugify` | 1.00, 1.00, 1.00 | 0.8, 3.9, 1.1 | 221, 741, 165 |
| `roman` | 1.00, 1.00, 1.00 | 1.2, 4.4, 2.9 | 335, 828, 421 |
| `calc` | 1.00, 1.00, 1.00 | 1.1, 4.1, 5.0 | 306, 648, 559 |
| `csv_stats` | 1.00, 1.00, 1.00 | 0.9, 2.6, 2.4 | 251, 455, 263 |
| `json_flatten` | 1.00, 1.00, 1.00 | 1.1, 2.5, 1.2 | 309, 486, 156 |
| `textkit` | 1.00, 1.00, 1.00 | 0.4, 8.7, 1.9 | 117, 1095, 220 |
| `ledger` | 1.00, 1.00, 1.00 | 1.1, 1.8, 0.6 | 298, 375, 97 |
| `toolbelt` | 1.00, 1.00, 1.00 | 0.4, 3.2, 1.8 | 122, 617, 261 |
| `debug_gauntlet` | 1.00, 1.00, 1.00 | 0.9, 3.7, 1.6 | 275, 633, 234 |
| `guardkit` | 0.00, 1.00, 0.00 | 2.6, 8.0, 3.3 | 717, 1388, 938 |
| `resolve` | 1.00, 1.00, 1.00 | 1.1, 7.0, 3.8 | 302, 1041, 425 |
| `shopcart_shipping` | 1.00, 1.00, 1.00 | 0.4, 6.0, 1.3 | 119, 894, 227 |
| `deployctl_layers` | 1.00, 1.00, 1.00 | 0.4, 2.9, 0.9 | 119, 517, 164 |
| `recordkit_field` | 1.00, 1.00, 1.00 | 0.2, 2.7, 1.4 | 39, 556, 267 |
| `httpkit_method` | 1.00, 1.00, 1.00 | 0.3, 4.4, 1.0 | 54, 752, 113 |
| `unitkit_unit` | 1.00, 1.00, 1.00 | 0.5, 6.4, 1.6 | 122, 1150, 221 |
| `authkit_role` | 1.00, 1.00, 1.00 | 0.3, 2.4, 1.2 | 66, 407, 133 |
| `feedkit_source` | 1.00, 1.00, 1.00 | 0.2, 2.0, 1.1 | 41, 371, 143 |
| `gradekit_kind` | 1.00, 1.00, 1.00 | 0.4, 2.3, 2.1 | 87, 472, 267 |
| **GLM-5.4** | | | |
| `recordkit_field` | 1.00, 1.00, 1.00 | 2.0, 25.4, 10.4 | 27, 242, 73 |
| `httpkit_method` | 1.00, 1.00, 1.00 | 2.9, 90.7, 5.1 | 43, 635, 51 |
| `unitkit_unit` | 1.00, 1.00, 1.00 | 3.0, 32.5, 21.7 | 40, 336, 246 |
| `authkit_role` | 1.00, 1.00, 1.00 | 2.5, 30.3, 8.0 | 37, 254, 68 |
| `feedkit_source` | 1.00, 1.00, 1.00 | 2.0, 16.2, 4.2 | 26, 117, 39 |

## Files

| File | What it holds |
|---|---|
| `flash-1-eval.json`, `flash-1-depth.json`, `flash-1-repo.json` | Scores, cost and settings of pass 1 |
| `glm54-wide.json` | The same for pass 2 |
| `check.json` | The last check run before pass 1, with the final code |
| `*.runs.jsonl` | Every answer in full, one line for each arm and repeat, written by the models |

The report can be printed again without a key and without cost:

```bash
uv run python -m eval.run --report eval/artifacts/2027-01/flash-*.json
```
