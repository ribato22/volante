# Does orchestration help with current models? Protocol, January 2027

Written before any data was collected. The history of this file shows when it was published
and every change since. Changes made after the first paid run are also listed at the end.

This link to [the results](artifacts/2027-01/README.md) was added when both passes had ended.

## Question

For a coding goal, is the answer better when Volante plans tasks, runs workers and combines
their results (`--orchestrate`) than when the same model answers in one call?

The comparisons published here so far used `gpt-4o-mini`, and `gpt-4o` for one goal. No gain from
orchestration survived re-measurement, and it usually cost 6 to 10 times as much as one call.
This study repeats the comparison with two current GLM models from Z.ai.

## What is already known

- The nine `eval` goals below are easy. In August 2026, single calls to `gpt-4o-mini` passed every
  hidden test in 44 of 45 runs. Orchestration has almost nothing to gain there, but it can lose.
- On 1 January 2027, in an unpublished test of a skill, Claude Code worked on the `repo` and `depth`
  goals as an agent with Haiku 5.5, three times each. It solved 25 of the 26 runs that could be
  graded. So one call to a current model may already solve most of these goals too.
- This project has run neither of the two models on any of these goals.

## What is compared

Each repeat of a goal runs three arms, one after the other, with the same model in every role.

| Arm | What runs |
|---|---|
| baseline | The goal as written, in one call |
| orchestration | Volante's engine: plan, workers, synthesis |
| agentic | One model that can run Python, for at most 8 turns |

The engine is version 0.11.0 with the fixes listed as unreleased in the
[changelog](../CHANGELOG.md) of the commit that adds this file. Some of them were made for models
like these, from Z.ai's documentation and before any run: the engine's limits on time and length
were raised, a worker that runs out of time is no longer started again, and a model's reasoning is
sent back to it between tool calls. Nothing was tuned on the goals.

Both models always think. They do it at Z.ai's default effort, which is `max`. Every call asks for
temperature 1, Z.ai's default, so that it does not differ between the arms. In normal use Volante
asks for 0 when it plans and for 0.7 otherwise.

The arms also differ in these ways:

- **Time.** The engine gives planning, each worker and the synthesis 15 minutes each, and a worker
  that uses them up loses its task. The other two arms have no limit.
- **Length.** Planning and synthesis may write 32,768 tokens, thinking included. Every other call
  may write 65,536. That is half of what the models allow, so that one endless answer cannot use up
  the budget.
- **Prompt.** The baseline gets the goal alone. (`volante GOAL` adds a short system prompt.) The
  agentic arm is also told where its files are and to check its work. On the `eval` and `depth`
  goals it is told to write tests and a short README as well. Of those goals, only `guardkit` does
  not ask for them itself.

An answer that the engine loses to its own limits counts as 0, because a user would not get one
either. Python that a model runs while it works runs in Docker: it has the standard library, no
network, and only its own files.

On the `repo` goals the answer is a set of files. There, orchestration joins the workers' files
without another model call (`--synthesis assemble`). That suits such goals best, and the earlier
comparisons did the same. It can only be chosen from Python: on the command line, a last call
always writes the whole answer. The other goals use that default.

## Goals and scores

All 19 coding goals in this repository, as they are in the commit that adds this file.

| Suite | Goals |
|---|---|
| `eval` | 9 small programs, written from nothing |
| `depth` | 2 harder modules, written from nothing |
| `repo` | 8 changes to a small existing project; 6 of them (`wide`) need edits in several files |

The score of an answer is the share of the goal's hidden tests that it passes, from 0 to 1. A
`repo` goal has two sets of them, one for the change and one for what the project could do before.
Its score is the product of the two shares. A goal's score in an arm is the mean over its repeats.

Ten goals also ask for tests and a short README. Whether an answer has them is reported, not
scored. Earlier comparisons gave 15% for each on the `eval` and `depth` goals, counted as present
when the words were there. So scores from before 2027 cannot be compared with these.

## Size and budget

| Pass | Model | Goals | Repeats | Budget |
|---|---|---|---|---|
| 1 | `glm-5.3-flash` | all 19 | up to 3 | US$2.60, with the check run |
| 2 | `glm-5.4` | the 6 `wide` goals | 1 | the rest |

The budget is US$5 for everything. Every process stops sending calls once it has spent its cap. A
call already under way still finishes, so a pass can end above its budget. US$0.30 is kept back for
that. It pays for nine calls of GLM-5.3-Flash at full length, the most that pass 1 has open at a
time, or for one of GLM-5.4. So pass 2 runs one worker at a time (`--fan-out 1`).

Pass 1 runs in rounds, and a round runs every goal once. The caps of the first round are in the
commands below. After each round, in this order and while the US$2.60 lasts:

1. What is missing runs again with the same flags, suite by suite: goals that a cap left out, and
   repeats that an outage took, each of these once.
2. A further round starts, up to the third, if what is left covers a cap for every suite. That cap
   is now what the suite cost in its dearest round, plus a fifth.

So the cost decides how many repeats there are, and the scores never do. Pass 2 runs its goals in
the order of the suite. A goal that never ran is listed as not measured.

To save time, a suite can be split over several processes by goal (`--goal ID`). Each then gets the
cap of the suite times its share of the goals.

A call that the engine's time limit ends, or whose connection breaks, reports no tokens. When the
budget is checked, each of these counts as an answer of full length, unless Z.ai's billing page
shows what was really spent.

Before pass 1, the goal `slugify` runs once on `glm-5.3-flash` to check the key, the prices, the
accounting, and that the agentic arm runs code and goes on from the result. A few calls of one line
show how many the account may have open at a time. None of these answers is used. If the account
allows fewer than three, pass 1 runs fewer workers at a time too. That changes how long
orchestration takes, not what it is asked.

With the spread between goals seen in the last `wide` comparison (standard deviation 0.075), 19
goals have an 80% chance of showing a real difference of 0.05, and 6 goals one of 0.11. The report
prints the figure for the spread that is really found.

## Main result

One number: orchestration minus baseline in pass 1, averaged over the 19 goals, with its 95%
interval (Student's t). The goal is the unit, so a goal counts once however often it ran.

| Interval | What will be written |
|---|---|
| entirely above 0 | orchestration helped |
| entirely below 0 | orchestration hurt |
| contains 0 | no difference was shown, and the largest gain the interval still allows |

If the baseline's mean is 0.95 or more, the result also says that one call already solves these
goals. Such a result says little about harder ones. If every goal ties, the interval has no width
and proves nothing. The result then only says that no goal showed a difference.

## Other results

These are descriptive and will be labelled so: the same difference for each suite and for GLM-5.4,
agentic minus baseline, the number of goals better, equal and worse, the cost of each arm, the
time, how often an answer had the tests and the README that were asked for, and how often
orchestration gave no answer.

## Calls that fail

- A call that fails in an outage is tried again for up to 160 seconds. Within the engine, its own
  limits can end that sooner.
- A connection that is silent for 300 seconds counts as an outage. So does an answer that the
  connection ended, not the model. A call that is still writing when the engine's 15 minutes are
  over does not: that is the engine's own limit.
- If a call is lost to an outage, that repeat is not scored in any arm, even if the engine
  recovered. It runs once more after its round, as described above.
- No goal is dropped for any other reason.

## Defects

- **In the harness.** Every answer that scores below 1 is read, in every arm, to tell a wrong answer
  from one that was graded wrongly. A grading defect is fixed, and the saved answers of all arms
  are graded again. If answers were lost, the pass runs again. The first result is published as
  void, with the reason.
- **In the engine**, for example calls cut off by its own time limit. The first result stands,
  because it is what a user would have got. If a repeat with the fix fits the budget, it is
  published next to it and labelled.
- A low score is not a defect.

## Publication

The result is published whatever it is: the tables, what was really spent, and every arm's full
answers in `eval/artifacts/2027-01/`, marked as written by the models.

## Known limits

- The tool, the goals and the harness come from the same project. Claude Code, an AI agent, prepared
  this study, runs it and reads the answers.
- The goals and their hidden tests are public, so a model may have seen them. That would help
  every arm.
- The six `wide` goals have one shape: add one field through every layer of a project.
- The hidden tests of those six were compared with the goal text, rule by rule. For the other 13
  only a reference solution was checked.
- One repeat on GLM-5.4 means its interval rests on the spread between goals alone.
- One provider, one effort level, and the same model in every role. This says nothing about
  mixing a strong model with cheap ones.
- The cost is computed from the tokens the API reports and the list prices of 2 January 2027, in
  US dollars per million tokens: GLM-5.3-Flash $0.15 in and $0.50 out, GLM-5.4 $1.40 and $4.40. The
  discount for cached input is left out, which makes the real bill lower. A call that the engine's
  time limit ends, or whose connection breaks, can be billed but reports no tokens. The report says
  how many there were. The cost of their arm is too low by what they cost, and only orchestration
  has such a time limit.
- The suites can run side by side, and the speed of the API changes with the hour. So the times are
  only a rough guide.
- `httpkit_method` was corrected on 1 January 2027, because its hidden tests checked rules that its
  text did not state. Its earlier scores cannot be compared with the new ones.

## Commands

These need Linux or macOS, with Docker running. Finished answers are graded outside Docker, so use a
machine or a container you can throw away. Set no other provider's key: the harness uses every model
it finds.

```bash
out=eval/artifacts/2027-01
export OPENAI_COMPAT_BASE_URL=https://api.z.ai/api/paas/v4 OPENAI_COMPAT_KEY=...
export OPENAI_COMPAT_TOOLS=true OPENAI_COMPAT_CONTEXT=1000000 OPENAI_COMPAT_MAX_OUTPUT=65536

# GLM-5.3-Flash
export OPENAI_COMPAT_MODEL=glm-5.3-flash OPENAI_COMPAT_NAME=glm-5.3-flash
export OPENAI_COMPAT_COST_IN=0.00015 OPENAI_COMPAT_COST_OUT=0.0005

# The check before pass 1
uv run python -m eval.run --suite eval --goal slugify --k 1 --max-cost-usd 0.05 \
  --json $out/check.json

# Pass 1, first round. Later rounds have other file names and caps.
uv run python -m eval.run --suite eval  --k 1 --max-cost-usd 0.75 --json $out/flash-1-eval.json
uv run python -m eval.run --suite depth --k 1 --max-cost-usd 0.40 --json $out/flash-1-depth.json
uv run python -m eval.run --suite repo  --k 1 --max-cost-usd 1.40 --json $out/flash-1-repo.json \
  --synthesis assemble
uv run python -m eval.run --report $out/flash-*.json

# Pass 2: GLM-5.4. LEFT is US$5 less everything spent so far, and less US$0.30.
export OPENAI_COMPAT_MODEL=glm-5.4 OPENAI_COMPAT_NAME=glm-5.4
export OPENAI_COMPAT_COST_IN=0.0014 OPENAI_COMPAT_COST_OUT=0.0044
uv run python -m eval.run --suite wide --k 1 --max-cost-usd LEFT --json $out/glm54-wide.json \
  --synthesis assemble --fan-out 1
```

## Changes after the first paid run

These were made on 2 January 2027, after the check runs and before pass 1.

- **The engine is version 0.11.1.** It has the fixes described above and one more change, for workers
  that use tools. They are now told three things: what the Docker container lacks, when one turn is
  left, and that only their last message is passed on, not the files they wrote. The check on
  `slugify` and trial runs on other goals had shown that models did not know this. The agentic arm
  uses the same worker, so it is told the first two as well. Nothing else in the engine that a model
  can notice was changed after a model had run.
- **The check ran more than once.** In the first run, the Docker that runs the models' code could not
  see the workers' files, so their code did not run. That was a fault of this setup, not of Volante
  or the harness. The second run had that corrected. After the change to the engine, the check was
  repeated until it had run once in full with the final code. That took a cap of US$0.10 instead of
  US$0.05. No answer of these runs is used, and everything spent counts towards the budget.
- **At most five calls are open at a time.** That is what the account allows for GLM-5.3-Flash. Pass 1
  runs two suites side by side, and a sixth call waits until another has ended. The wait counts
  towards the engine's time limits. The report says how long the waits were.
- **A figure that is not defined is `null` in a result file.** It was `Infinity`, which is not valid
  JSON. No score changes.
