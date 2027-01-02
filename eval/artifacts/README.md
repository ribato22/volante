# Benchmark artifacts

Raw output from `eval/`, kept so every number quoted in the README and CHANGELOG can
be checked against the run that produced it. Nothing here is read at runtime — the
files the engine and the docs actually reference (`measurements.json`,
`quality-profiles.json`) stay at the repository root.

The newest comparison is in [2027-01](2027-01/README.md). It uses two GLM models, and
[its protocol](../PROTOCOL-2027-01.md) was published before any data was collected.

Scores in the files below cannot be compared with it. They give 0.15 each for tests and a
README on single-file goals, and now only the hidden tests count. `httpkit_method` was also
corrected, because its hidden tests checked rules that its text did not state.

A `winner` or `verdict` of "baseline" in these files is often an equal score: a tie went to the
cheaper arm. `python -m eval.run --report FILE` prints such a goal as a tie.

## Three-arm comparisons

Each file is one `compare_arms` run: **baseline** (one model, one turn) against
**orchestration** (plan → workers → synthesis) and **agentic** (one model with a
tool loop), over the 9 coding goals in `eval/tasks.py`.

Read them in the order they were produced, not the order the names suggest — the
names are historical and `results-final.json` was **not** the last run:

| order | file | volante | k | verdict | note |
|---|---|---|---|---|---|
| 1 | `results.json` | 0.3.0 | 5 | baseline | first full run |
| 2 | `results-after-fix.json` | 0.3.0 | 5 | baseline | after the agentic-loop livelock fix |
| 3 | `results-k5.json` | 0.3.0 | 5 | baseline | orchestration takes 1 goal |
| 4 | `results-final.json` | 0.3.0 | 5 | baseline | orchestration takes 0 |
| 5 | `results-nudge2.json` | 0.3.0 | 5 | baseline | after the second stall nudge; orchestration takes 1 |
| 6 | `results-0.4.1.json` | 0.4.1 | 5 | baseline | re-run after 38 engine fixes; verdict unchanged, 9-0 |

The 0.4.1 re-run exists because every earlier comparison was produced by 0.3.0, and
several defects fixed since then penalised the arms that lost — codex discarding a
paid correct answer, a garbled CLI reply accepted as complete, a failed required tool
counted as satisfied. The verdict did not move: baseline 0.993, orchestration 0.721,
agentic 0.618, and baseline wins all nine goals at a seventh of the cost.

**Do not read the orchestration means as comparable between runs.** A targeted A/B on
the three goals that moved most found a within-condition standard deviation of 0.43 —
the same goal, the same code, temperature 0, scoring `[0.0, 0.3, 1.0]` on one arm and
`[1.0, 0.0, 0.0]` on the other. The orchestration arm is bimodal: it either completes
the goal or fails it outright. At k=5 nothing finer than about ±0.2 is measurable, so
the 0.919 → 0.721 movement between 0.3.0 and 0.4.1 is very probably noise. What the
suite does support is the coarse result: baseline is consistently near 1.0 with small
variance, and orchestration is not.

Every run reaches the same verdict: **baseline wins**. The README states the limits
that verdict carries — baseline scores 1.00 on 7 of 9 goals, so on most of this
suite there is no headroom to win at all.

## Calibration re-checks

`measurements-glm-recheck.json` — `glm-4.5-flash`, code arm only, k=5, measured
2026-07-30 with the `null` encoding introduced in 0.4.1.

It exists to answer one question: were `glm`'s eight zeros in `measurements.json`
the model failing, or our own client failing? **The model.** 44 of 45 runs were
graded and 1 was unmeasured, so `reliability_score` is 0.978 — the first time that
field has been measurable at all, because before 0.4.1 the harness could not emit
the `null` its own consumer documents.

The score moves 0.704 → 0.795, which is sampling variance between k=3 and k=5 rather
than decontamination, and the ranking does not change: `glm` is still last at code
by a wide margin, and `debug_gauntlet` fails 0/5 — a real, reproducible capability
limit, not an artefact.

`measurements-k5.json` — the k=5 capability map as a calibration input: three models,
12 goals, every entry naming the goal it came from. It is the only measurements file
here in the current format; the 2026-07-29 and 2026-07-30 files predate the `goal`
field and `--calibrate` warns that their breadth cannot be verified. The per-run goal
assignment for those runs was never recorded, so labelling them now would fabricate
the provenance these artifacts exist to preserve.

All measurement files were re-keyed to the `openai-compat/<wire>` ids the runtime
actually registers. Only the keys changed; every score is byte-identical to the run
that produced it. The old `{prefix}/{wire}` keys matched no configured model, which is
the 0.8.0 startup failure preserved in artifact form.

## depth suite (2026-07-31): where orchestration loses, and why

`results-depth-0.4.1.json` (`--synthesis assemble`) and `results-depth-summarize.json`
(`--synthesis summarize`), both `--suite depth --k 3`, planner `openai/gpt-4o-mini`.

On the `resolve` goal, scoring the CODE only (the composite mixes in has_tests and
has_readme, which every arm earns and which hide the result):

| | code score |
|---|---|
| manual decomposition, n=28 | **0.790** |
| baseline | 0.396 – 0.562 |
| a constant answer, reads nothing | 0.250 |
| Volante orchestration, `summarize` | 0.292 |
| Volante orchestration, `assemble` | 0.132 |

A hand-written three-call decomposition of this goal beats baseline by +0.225
(paired t=4.73, p<0.001, 22/28). Volante's own orchestration scores at or below a
constant answer. The gap is the ENGINE, not the goal.

The cause is one `Supervisor.plan()` call away, and it is not subtle:

```
[1] one_shot code   Implement the resolve function in solution.py
[2] one_shot write  Write pytest test cases ...           deps=[1]
[3] one_shot write  Create a README ...                   deps=[1]
```

Task 1 carries the entire difficulty in a single worker call, so it is baseline with
extra steps; tasks 2 and 3 produce artifacts the code score does not measure. The
decomposition that wins splits the *problem* (pattern matcher / precedence resolver /
assemble), which is what makes the matcher correct — 19 of 28 baseline runs get the
goal's own worked example wrong, and none of them factor the matcher out.

CORRECTION, from checking three more goals instead of generalising from one. This was
first written as "the planner decomposes by deliverable, not by sub-problem". That is
wrong. Given `toolbelt` (five named functions) it emits five code tasks plus tests plus
README; given `guardkit` (twenty-four named functions) it emits twenty-four. It
decomposes by sub-problem perfectly well.

What it decomposes by is the goal's own ENUMERATION. `resolve` names ONE function, so
it plans one code task. The separable structure in this goal — pattern matching versus
precedence resolution — is INSIDE that single named deliverable, and nothing in the
planning prompt asks the model to look there. The prompt spends its words on the JSON
schema and the one_shot/agentic choice and says nothing about how to split work.

So the defect is narrower than first stated, and correspondingly the fix is narrower:
the planner never decomposes a single hard deliverable by its internal structure. It is
not choosing deliverables over sub-problems; it is only ever mirroring the list it was
given.

`assemble` is additionally wrong here and its own docstring says why: it does not
reconcile the parts, so concatenating solution + tests + README yields a module that
fails more cases than a one-line stub.

So the honest reading of every "baseline wins" result this project has published is
narrower than it looked. It is not evidence that decomposition does not help. It is
evidence that THIS PLANNER, on goals shaped like a library deliverable, produces a
plan with no isolation benefit to collect.

### The gap is the plan, and only the plan

Before changing anything, the ceiling was measured: feed Volante's OWN synthesis the
ideal decomposition (a matcher artifact and a precedence artifact, produced by the same
model at temperature 0) and score what comes out, n=6.

| | code score |
|---|---|
| ideal plan + `Synthesizer` (a model call) | **0.819** |
| ideal plan + `ArtifactAssembler` (concatenation) | **0.819** |
| manual three-call decomposition, n=28 | 0.790 |
| Volante's real orchestration | 0.292 |

Both strategies produce genuinely different text — 4,996 characters of rewritten module
versus 2,718 characters of concatenation — and score identically, because both preserve
the semantics of the two parts they were given. That is the point: synthesis is not
where anything is lost.

So the whole 0.292 -> 0.819 gap sits in the plan. Nothing downstream needs changing,
and any fix that does not change what `Supervisor.plan()` emits cannot help.

### Attacking the planner gap: what does not work (2026-07-31)

The gap above is entirely in `Supervisor.plan()`. Seven candidate revisions of
`_PLAN_SYSTEM` were written and screened on real plans for six goals — inserted before
the "no prose" sentence so the JSON contract stays closest to the output. They ranged
from abstract principle ("a deliverable named once is not automatically one task") to
difficulty-gated ("before emitting a task you would label hard, check whether it
splits") to concrete shape ("when a function needs a non-trivial helper, plan the
helper as its own task").

**All seven failed.** Not one produced a `resolve` plan with a matching task separate
from a precedence task, and three inflated the trivial controls (`calc` 1→2 code
tasks, `roman` 2→3). Every plan reproduced the three deliverables the goal names in
its closing sentence.

The mechanism, from a direct probe: asked *"list the separable sub-problems — the parts
that could be implemented independently"*, the same model at temperature 0 answers
"Pattern Matching / Rule Filtering / Precedence Handling / Output Formatting" — exactly
the decomposition that wins. **The capability is there; the single planning turn
suppresses it**, because the goal's closing deliverable list dominates the same turn
that would have to do the analysis.

Two-stage planning (analyse, then plan against goal + analysis) does produce the right
split for `resolve`. Two things then went wrong:

- **The analysis stage cannot abstain.** Told to answer `NONE` when the deliverable is
  one straightforward function, it returned four sub-problems for `slugify` (a 5-line
  function) as readily as for `resolve`. It never abstains, on any goal.
- **End to end, n=4, it is not conclusive.** `resolve` moved 0.344 → 0.453 but both
  arms contain 0.000 runs, against a spread that wide. Two-stage produced the two
  highest scores seen (0.958, 0.854) and two zeros.

One assumption of ours was refuted and is worth recording: over-decomposition did NOT
hurt the score. `slugify` scored 1.000 under both one-stage and two-stage planning
despite being split into four code tasks. The cost of the extra calls is real; the
quality penalty we assumed is not there.

What would settle it: higher n, and a diagnosis of the 0.000 runs (a successful run
whose final answer scores nothing suggests the assembled module sometimes lacks a
usable `resolve`, which would be a pipeline defect independent of planning).

Nothing was shipped from this. Recorded so the seven dead candidates are not written
an eighth time.

### The grading bug was the story (2026-07-31)

Diagnosing the 0.000 runs found a defect in the SCORER, not in Volante. `extract_python`
took the first ```python block and closed it at the first ``` — which, when the model
embeds the requested README inside a triple-quoted string containing a ```bash example,
lands mid-string-literal. The extracted code ends in an unterminated string, fails to
import, and all 48 cases fail. Six saved orchestration outputs, re-scored:

    run 0   0.000 -> 0.396      run 3   1.000 -> 1.000
    run 1   0.000 -> 0.000      run 4   0.000 -> 0.000
    run 2   0.417 -> 0.417      run 5   0.000 -> 0.875
                                mean    0.236 -> 0.448

It is not neutral between the arms. It punishes whoever emits ONE self-contained block
carrying code plus docs — the shape a synthesis pass produces — so it hit orchestration
far harder than baseline and read as a capability difference.

Re-measured on `resolve` with the fixed scorer, same model, temperature 0, n=8:

| arm | mean | stdev | min | max |
|---|---|---|---|---|
| baseline | 0.414 | 0.007 | 0.396 | 0.417 |
| orchestration, current planner | **0.620** | 0.322 | 0.000 | 0.958 |
| orchestration, two-stage planner | 0.604 | 0.340 | 0.000 | 0.917 |

**The direction reverses.** Orchestration was recorded at 0.292 against a baseline of
0.396–0.562; corrected, it is 0.620 against 0.414 — ahead on 6 of 8 runs.

Two honest limits on that. The difference is +0.205 with t=1.81 (df≈7), so it is NOT
significant at n=8: baseline is astonishingly consistent (stdev 0.007) while
orchestration swings from 0.000 to 0.958, and that spread is what costs the p-value.
Settling it needs more n, and reducing the spread is worth more than raising the mean.

And the planner change this investigation set out to build is **unnecessary**: two-stage
planning scores 0.604 against 0.620, a difference of -0.016 (t=-0.09). The seven failed
prompt candidates and the two-stage design were all chasing a gap that the scorer had
manufactured.

Every orchestration number published before commit cd94390 is a LOWER BOUND. The new
extraction returns the first candidate that parses, and falls back to the old behaviour
when none does, so by construction new >= old.

### Reliability, and the first significant win (2026-07-31)

The corrected scorer left orchestration ahead but not significantly: the mean was fine,
the SPREAD was the problem. Two runs in eight emitted a module that does not parse —
for someone who just wants working output, the worst possible failure, because the
answer looks complete and is a Python file with prose in it.

Root cause, from the two failing outputs: asked for a module plus tests plus a README,
the model put all three inside ONE python fence — once as raw markdown after a
`# README.md` comment, once inside a `"""` it never closed because the README carried
its own fence.

Two changes, each measured on `resolve`, n=8, same model, temperature 0:

| | mean | stdev | broken | vs baseline |
|---|---|---|---|---|
| baseline | 0.414 | 0.007 | — | — |
| orchestration, as it was | 0.620 | 0.322 | 2/8 | t=1.81, not significant |
| + file-layout rule | 0.654 | 0.315 | 1/8 | t=2.15, not significant |
| + verify-and-retry | **0.742** | **0.212** | **0/8** | **t=4.38, p<0.005** |

The layout rule helps and cannot guarantee — an instruction is probabilistic. What
closes it is verifying the model's own claim: a block it TAGGED ```python must actually
parse, checked with `ast`, one retry if it does not, and the first answer kept if the
retry is no better. Same shape of guarantee as `ensure_complete_response` — verify what
the provider asserted about its output, do not judge the content.

This is the first time orchestration beats a single strong model on this project at
p<0.005. It was not won by making the answers better; it was won by removing the
failures. Mean rose 0.620 -> 0.742 while stdev fell 0.322 -> 0.212, and it is the
second number that bought the significance.

### Execution verification: safe, not yet economical (2026-07-31)

Every gate that asked the MODEL to judge quality failed — difficulty labels, abstention,
self-check. Execution does not ask. Derive `assert` statements from the goal, run them
in the sandbox Volante already ships, and read the exit code.

First probe, `resolve` and `slugify`, 9 runs: perfect separation. Every `resolve` answer
(scores 0.396–0.458) failed its checks; every `slugify` answer (1.000) passed. On the
same 0.417 answers, the model's own self-check had replied `OK`.

Then the number that decides whether it can be a default — a check that wrongly PASSES a
wrong answer stops the engine and hands over something broken. Across all 11 code goals,
2 runs each:

| | count |
|---|---|
| passed and correct | 8 |
| failed and wrong | 4 |
| false positive (expensive, safe) | 10/22 |
| **FALSE NEGATIVE (dangerous)** | **0/22** |

Mean score when the check passed: **1.000**. The safety property holds — it never
approved a wrong answer.

The economics do not, yet. A 45% false-positive rate would escalate nearly half of
already-perfect answers, which costs more than always orchestrating. Counting individual
assertions shows why: the derived checks are mostly right and contain a minority of
wrong ones (0-29% fail). And the failing FRACTION does not separate the cases —

    resolve   score 0.417 (wrong)    5/20 failed   25%
    calc      score 1.000 (right)    2/12 failed   17%
    csv_stats score 1.000 (right)    1/8  failed   12%
    guardkit  score 0.978 (wrong)    2/26 failed    8%

25% versus 17% is not a threshold, it is an overlap. So "escalate when checks fail" is
the wrong shape.

What the evidence points at instead is the shape 0.5.0 already proved: the `ast` check
did not GATE anything, it fed the error back and repaired once, taking unparsable output
from 2 runs in 8 to 0 in 8. Applied here that means always run the cheap path, always
run the derived checks, and hand any failures to a single repair pass — which tolerates
wrong assertions, because a model shown a bad assertion can dismiss it. Cost is then flat
(~3 calls) rather than a bet on a classifier that does not exist.

Unmeasured, and the reason nothing is built yet: whether a repair pass shown its own
failing assertions actually improves the score, and whether it ever makes it worse.

### The repair pass does not work either (2026-08-04)

Following the evidence from the gate experiment, the proposed shape was: always take the
cheap path, run the derived checks, and hand any failures to one repair pass — tolerant
of wrong assertions, because a model shown a bad check can dismiss it.

Measured across all 11 code goals, 2 runs each, 16 repairs actually triggered:

| policy | mean delta | improved | regressed |
|---|---|---|---|
| A — always take the repair | **-0.126** | **0** | 3 (worst -1.000) |
| B — take it only when fewer assertions fail | +0.000 | 0 | 0 |

**Zero improvements in sixteen repairs.** Policy A is actively harmful: `textkit` went
1.000 -> 0.000 twice, a working module rewritten into a broken one on the strength of a
single wrong assertion. Policy B is safe and is exactly a no-op — the repair never
reduced the failing-assertion count (1->1, 3->3, 20->20, 19->19), so B never takes it and
the extra call buys nothing.

The `resolve` row is the one that matters most. With 19-20 of its assertions failing and
an answer genuinely scoring 0.417, the repair pass still changed nothing. So this is not
merely "the evidence was bad". Shown exactly what fails, the model cannot fix it.

That is consistent with everything else measured about this goal: baseline scores below
0.50 on 15 of 16 runs, its own self-check replies `OK`, and now a repair pass with
concrete failing checks moves it 0.000. **Decomposition remains the only intervention
that has ever improved it** (+0.289, p<0.005).

Four designs are now dead: difficulty-gated planning, planner abstention, model
self-check, and repair-with-evidence. What survives is narrower and worth stating
precisely — execution verification is a reliable DETECTOR and a useless ACTUATOR. It
never approved a wrong answer in 22 runs, and it cannot drive a fix.

### The headroom was model weakness (2026-08-04)

The decisive test, and it goes against this project. `resolve` was built because
baseline failed it and orchestration did not. Run the same goal on a stronger model in
the same family, one batch, n=6 per arm:

| model | baseline | orchestration | orchestration cost |
|---|---|---|---|
| `openai/gpt-4o-mini` | 0.497 | 0.476 | 2.2x |
| `openai/gpt-4o` | **0.958** (stdev 0.000) | 0.941 | 7.6x |

gpt-4o solves it alone and deterministically. Orchestration makes it slightly worse for
7.6x the money. What decomposition was closing is a gap a better model does not have.

And the same batch reversed the headline result on mini: orchestration 0.476 against
baseline 0.497. Pooling every measurement taken after the scorer and reliability fixes:

    orchestration  n=25  0.653   batches: 0.742 · 0.721 · 0.656 · 0.476
    baseline       n=25  0.494   batches: 0.414 · 0.492 · 0.708 · 0.497

The pooled gap is +0.159, not the +0.289 published at p<0.005 from a single batch of 8.
Between-batch drift is larger than the effect. **There is currently no reliable evidence
that orchestration beats a single call on this suite**, and the README has been corrected
to say so.

Two things this does NOT invalidate, because they were never comparisons between arms:
the reliability work (unparsable output 2 in 8 -> 0 in 8) and the detector (`--verify`,
0 false negatives in 22). Those are properties of the engine.

The methodological lesson is the expensive one. Four batches of n=6-8 looked like a
result and were not. On a metric whose between-batch drift is this large, a single batch
cannot support a p-value, and quoting one was an error of ours — the third time in this
project that a published number had to be corrected downward after re-measurement.

### Work larger than one response: the last structural argument also fails (2026-08-04)

Every goal before this fits in a single reply, so decomposition never had a STRUCTURAL
reason to win — only a quality reason, and that one is dead. This is the regime where a
single call cannot compete by construction. Measured on gpt-4o-mini (max_output_tokens
8192): 20 functions -> all 20 in 2,379 tokens; 45 -> all 45 in 5,198; **90 -> eleven
functions in 1,402 tokens and a clean end_turn.** It does not truncate, it gives up.

Instrument validated first: a correct factory implementation scores 1.000, the
eleven-function partial scores 0.133, an empty module 0.000. Compression is deliberately
allowed — the family is regular, so a model that spots the rule and writes a factory
wins in one response, and that would be the better answer.

**Volante failed this goal before producing anything.** The planner enumerated one task
per function, exhausted its own output budget mid-array, and the run died:

    failed_task  __planning__
    error_code   incomplete_output   provider stopped with 'max_tokens'

`_MAX_PLAN_TASKS = 32` existed the whole time and did not help: it VALIDATES the array
after the model writes it, and the model never got that far. Worse, `ensure_complete_
response` was called OUTSIDE the plan retry loop, so the one failure a corrective
follow-up is most likely to fix was the only kind that skipped recovery entirely. Both
are now fixed — the cap is stated in the prompt, and a length failure is retried with an
instruction that names the actual problem.

With the run no longer dying, n=4 paired:

| arm | mean | vs baseline |
|---|---|---|
| baseline | 0.300 | — |
| orchestration, `summarize` | 0.208 | -0.092 [CI -0.231, +0.048] NOT significant |
| orchestration, `assemble` | 0.050 | -0.250 [CI -0.303, -0.197] significant |

So in the one regime built to favour it, orchestration ties at best and loses at worst.
Note also that BOTH arms fail the goal badly — 0.30 against a reachable 1.000. Volume
defeats them both; it does not separate them.

That closes the last structural argument this project had. What survives is unchanged
and does not depend on any comparison between arms: the reliability work, the detector,
the router, and an eval that now reports what it could and could not have detected.

### Verify-then-escalate: the detector is not precise enough to route on (2026-08-04)

The two halves were separately measured and had never been connected: the detector
never approved a wrong answer (0 false negatives in 22), and a stronger model in the
same family is worth +0.462 on a goal the weak one fails. Policy: answer cheap, run the
derived checks, escalate to the strong model only when they fail.

Three goals (two a cheap model aces, one it fails), n=3 each, paired in one session:

| policy | score | cost | vs always-cheap |
|---|---|---|---|
| always cheap | 0.806 | $0.0184 | 1.0x |
| always strong | 0.923 | $0.0951 | 5.2x |
| **escalate** | **0.923** | **$0.0907** | **4.9x** |

Escalation reaches always-strong quality at 94% of always-strong cost. That is not a
policy, it is always-strong with extra steps. The cause is the false-positive rate
already measured at 45%: **escalation fired on 6 of 9 runs**, including every `roman`
run, where the cheap model had already scored 1.000.

One row refutes the premise underneath the whole idea:

    roman   cheap 1.000   strong 0.429   escalate 0.429

The stronger model is not uniformly better, and escalation follows it down. And the
comparison is underpowered anyway: +0.117 [CI -0.166, +0.400], where this design could
only have detected ±0.392 — most of the variance is BETWEEN GOALS, not between
policies, which is a flaw in the measurement as much as in the policy.

So the detector cannot be routed on at 45% false positives. It remains what it was
measured to be and nothing more: a report the user reads, where a failing check is often
the check being wrong and the text is legible enough to tell. Making escalation pay needs
the false-positive rate down around 10%, and THAT is the next number to move — not
another policy on top of a detector this noisy.

### The detector gets precise, by learning to say "not enough evidence" (2026-08-04)

The 45% false-positive rate had killed five policies in a row, so the failures were read
one by one instead of guessed at. Almost none was the CODE being wrong:

    column_widths([["one","two","three"],["four","five","six"]]) == [4, 5, 5]   # is [4,4,5]
    wrap_text("a" * 10, 5) == ["a","a","a","a","a","a","a","a","a","a"]         # is ["aaaaa","aaaaa"]
    from_roman(to_roman(n)) == n                                               # NameError: 'n'

The model was working out its own expected values and getting them wrong. So it is now
told not to calculate at all: copy every expected value from the goal, and write nothing
where the goal states nothing.

That alone traded one failure for a worse one:

| derivation | false positives | FALSE NEGATIVES |
|---|---|---|
| free-form | 4/7 = 57% | 0/2 |
| grounded | 0/7 = 0% | **1/2** |

Grounding cut `resolve` from 21 checks to 1. It passed that one and scored 0.875 — a
false negative, the single outcome that must never happen, and precisely what made the
detector worth having.

The fix is a third state rather than a better threshold. Below three grounded checks the
goal did not state enough to judge, and the honest report is "not enough evidence", not
"fine". Failures still count at any count: thin evidence cannot confirm, but it can
refute. On the same data that gives 0/7 false positives AND 0/2 false negatives, with
two goals honestly marked inconclusive.

Confirmed through the real Runtime, though on a small sample — 3 of 7 runs failed for
unrelated provider errors, leaving four:

    csv_stats  1.000   1 check   -> not enough evidence
    toolbelt   1.000   6 checks  -> passed
    slugify    1.000   5 checks  -> passed
    resolve    0.938   1 check   -> not enough evidence

For a caller who does not write tests, "your goal states no expected result, so this
could not be checked" is more useful than either a false alarm or a false assurance —
and it names the one thing they can do about it.

### Forbid the calculation, not the derivation (2026-08-04)

Grounding assertions in the goal's literal text fixed the false-positive rate and cost
12% of goals their verdict entirely — `csv_stats` kept one check, `resolve` kept one,
and one check cannot confirm anything. The rule was too blunt: it forbade DERIVING an
expected value, when the failures only ever came from COMPUTING one.

The distinction is visible in the failures themselves. The model transcribes correctly
and calculates wrongly:

    slug("Hello World") == "hello-world"          direct substitution — right
    column_widths(...) == [4, 5, 5]               had to count — wrong, is [4,4,5]
    wrap_text("a" * 10, 5) == ["a"] * 10          had to wrap — wrong

So the rule now permits an assertion the goal's stated rules decide by direct
substitution, and forbids any that needs arithmetic, counting, sorting, merging, or a
multi-step transformation.

Measured across 8 goals — and the false-negative test was rebuilt, because it had been
resting on two goals total. Every goal now also runs against a DELIBERATELY BROKEN copy
of its own answer:

| derivation | false positives | inconclusive | FALSE NEGATIVES |
|---|---|---|---|
| literal-only | 0/8 | 1/8 = 12% | 0/8 |
| **direct-substitution** | **0/8** | **0/8** | **0/8** |

The loosened rule dominates: as safe, with nothing left unverifiable.

Stated limit: the injected defect is coarse — the first function returns a constant — so
FN=0 is measured against an easy target. It is a floor on the property, not a proof that
subtle errors are caught. The one subtle case that has been observed (`resolve` at 0.875)
was reported inconclusive rather than passed, which is the correct behaviour but is a
single data point.

An earlier version of this measurement reported FN 0/7 while the mutation silently never
applied — the regex missed return annotations, so every "broken" answer was the original.
The number was meaningless and looked fine. It is recorded here because a measurement
that no-ops is worse than one that fails.

### The detector misses subtle defects, and that decides its status (2026-08-04)

FN=0 had been measured against one coarse injection: the first function replaced by a
constant. Catching that is a low bar, and promoting a feature on it would be the same
mistake this project has already retracted three times. So the injections were made to
resemble a real edit — a boundary moved by one, a guard deleted, a normalisation
dropped, a comparison inverted.

One rule keeps it honest: a mutation only counts if the HIDDEN reference suite scores it
lower. If graded behaviour is unchanged it is not a defect, and passing it is correct.
Four mutations were excluded on that basis.

| defect class | real | caught |
|---|---|---|
| case-folding dropped | 2 | 2 |
| boundary `<=` -> `<` | 2 | **1** |
| boundary `>=` -> `>` | 1 | 1 |
| off-by-one | 1 | 1 |
| **total** | **6** | **5 = 83%** |

**One subtle defect escaped.** A clean report is therefore evidence, not a guarantee,
and `--verify` stays opt-in and out of any automatic decision. Six is far too small to
attach a rate to; what it establishes is that a miss is possible, which is the only
thing that needed establishing.

The measurement design has low yield and that is worth recording for whoever repeats it:
of 56 mutation attempts, most patterns did not appear in the code at all, and four of
those that did left the graded behaviour untouched. Getting a usable sample this way
needs defects generated per goal against its actual logic, not regex substitutions.

### A single-call path, and what it costs to skip it (2026-08-04)

Until now Volante always planned, decomposed and synthesised. Its own eval says that
does not pay, so `--direct` keeps the half that does — the router still enforces hard
capabilities, ranks the eligible models and records the decision — and drops the rest.

Nine goals, 2 iterations each, both arms in the same session so drift cancels:

| | mean | total cost |
|---|---|---|
| direct | 0.885 | $0.0119 |
| orchestrated | 0.989 | $0.1097 (**9.2x**) |

    orchestration - direct: +0.104 [95% CI -0.036, +0.244] NOT significant
    smallest effect 18 pairs could detect: ±0.198

Direct matched orchestration on 8 of the 9 goals and BEAT it on `debug_gauntlet`
(1.000 against 0.800) — the goal most likely to need a tool loop, which the direct path
cannot do at all. It lost only on `calc`.

Read the asymmetry rather than the means. The cost difference is not a statistical
claim: it is money that was spent, 9.2x of it. The quality difference is a claim, and
this design cannot support it — the interval includes zero in both directions, so what
was established is "no detectable difference above ±0.198", not "the arms are equal".

That asymmetry is the argument for changing the default, and it is left as a decision
rather than taken here: charging 9.2x for a benefit that has never been demonstrated is
a poor default, but flipping one on a non-significant result would repeat the overreach
this project has already had to correct three times. The flag exists; the numbers are
published beside it.

### The capability map, and whether routing on it beats a guessed tier (2026-08-04)

`--calibrate` withholds `overall_score` unless every task type is measured, so a
coding score cannot stand in for research ability. That guard is correct and it is why
calibration had never changed a routing decision here: the suite covered `code` and
`analyze` only. With `write` and `research` goals added, the field is emitted and the
router uses it.

Three models across three families, 12 goals, k=5 — 180 baseline calls:

| | analyze | code | research | write |
|---|---|---|---|---|
| gpt-4o-mini | 0.167 | **0.998** | 1.000 | 0.817 |
| gpt-4o | **0.367** | 0.956 | 1.000 | 0.817 |
| deepseek-chat-v3.1 | 0.333 | 0.836 | 1.000 | **0.833** |

The cheapest model is the best at code, and the 17x dearer one is not. Routing on the
map versus routing on a declared tier, scored as mean loss against the best available
model per goal:

    tier (guessed), no profile                 0.0333
    the profile a real `--calibrate` produces  0.0333
    tier set to what the map shows, + profile  0.0018

**A correction, and it is ours.** An earlier version of this section reported 0.0017
for the measured profile. That figure came from constructing `ModelQualityProfile`
directly in a test script, where `confidence` defaults to **1.0**. The profile
`--calibrate` actually writes carries **confidence 0.25**, and the router blends a
profile with the declared tier prior in proportion to it:

    gpt-4o-mini   measured 0.7454 x 0.25 + tier-3 prior 0.75 x 0.75 = 0.7489
    gpt-4o        measured 0.7848 x 0.25 + tier-4 prior 1.00 x 0.75 = 0.9462

The declared tier carries 75% of that component and decides. Measured against the
REAL profile the routing loss is 0.0333 — identical to using no profile at all.

**A second correction, same number.** This section previously published **0.625**,
which is what the old rule returned by counting RUNS. Confidence now counts DISTINCT
GOALS, and this suite holds exactly one goal each for `analyze`, `write` and
`research` — so the honest figure is 1/(1+3) = **0.25**, and re-running the suite
cannot raise it. The old rule made repetition look like breadth: five runs of the one
`analyze` goal returned 0.17 every single time, zero variance and therefore zero new
information, yet they moved confidence from 0.25 to 0.625. Thirty repeats reached
0.9, the ceiling meant for thick evidence, from a single observation. The profile
values themselves are unchanged; only the weight the router gives them was overstated.

The blend is deliberate rather than a defect: a small sample should not override
declared metadata. But the consequence has to be stated plainly, and it is now
stronger than it looked. **Measuring does not beat a wrong tier here** — and no amount
of re-running fixes that, because confidence is goals/(goals+3). Reaching near 1 needs
roughly 27 DISTINCT GOALS per task type, not 27 runs.

So the map's value is telling you which tier to DECLARE, not overriding it. Setting
mini to tier 4 and gpt-4o to tier 3 — what the measurements say — gives 0.0018, the
benefit the profile alone cannot deliver, at no extra cost.

**The k=2 figures are withdrawn** (tier 0.0604, map 0.0075). They were quoted with a
warning that most of the gap came from `calc`, which had swung 0.96 -> 0.38 between two
measurements of the same thing — and they carried the same confidence=1.0 flaw as the
k=5 pair. At k=5 `calc` is stable (sd 0.04) and nine of the twelve goals have sd exactly
0.00, so the MEASUREMENTS are sound. It was the routing comparison built on top of them
that was not.

What survives from all of it: the capability map itself. gpt-4o-mini really is the best
of these three at code, the 17x dearer model really is not, and that is what a user
should act on — by declaring tiers that match it.

Two limits stay:

`research` scores 1.000 for all three models even after being rewritten around traps
where the first-guess answer is wrong (eval vs ast.literal_eval, random vs secrets,
hash() vs hashlib). It satisfies the coverage requirement and carries no signal. Six
of twelve goals score 1.00 for everyone — these three models are largely equivalent,
and the routing gain lives in `calc`, `debug_gauntlet`, `roman` and `analyze`.

And the map is only evidence about THIS suite. A profile calibrated here describes
how these models handle small coding and text tasks, not a general ranking.

### Does per-task routing beat just using the best model? (2026-08-04)

The map's whole promise is that no single model is best at everything. Tested directly
against the k=5 data, picking the best model PER TASK TYPE against always using the
single best model overall:

    always deepseek-chat-v3.1   0.8075
    always gpt-4o               0.8987
    always gpt-4o-mini          0.9140   <- best single
    route per task type         0.9320   (+0.0180)

Read no further and the +0.0180 looks like the case for routing. It is not, for two
reasons, and the picks were chosen using the very data that scored them.

Broken down per task type, paired over every run:

    code      9 goals, 45 runs   mini 0.9982 wins outright — routing adds nothing
    research  1 goal,   5 runs   all three score exactly 1.000 — no signal at all
    write     1 goal,   5 runs   deepseek +0.0220  [95% CI -0.1133, +0.1573]  NOT shown
    analyze   1 goal,   5 runs   gpt-4o   +0.1940  [95% CI +0.0996, +0.2884]  real

So `write` is noise — routing on it is fitting the sample. Essentially the entire
+0.0180 comes from ONE goal, `delivery_log`. And that goal's interval is narrow only
because the runs barely move: mini scored 0.17 five times out of five, gpt-4o 0.33 four
times and 0.50 once. A near-zero variance makes any constant gap "significant", but it
generalises to nothing beyond this one goal — there is no second `analyze` goal to
disagree with it.

Worse, both numbers are failures. 0.17 is one of six checks passed; 0.33 is two of six.
Routing `analyze` to gpt-4o moves the user from a wrong answer to a wrong answer.

**The honest verdict: across these three models, per-task-type routing is not
demonstrated to be worth anything.** The one statistically real win is on a goal every
model fails, and three of the four task types are measured by a single goal each — one
of which (`research`) is saturated and another (`write`) is noise. This is a limit of
the INSTRUMENT, not a result about routing: the suite cannot currently measure three of
the four task types it routes on. Whether routing pays needs a genuinely heterogeneous
inventory and more than one goal per type; neither exists here yet.

### One tier cannot hold the map (2026-08-04)

Acting on a capability map means declaring tiers that match it, because at k=5 the
profile alone does not outweigh a tier that disagrees. The obvious way to derive those
tiers — rank models by their overall score — was implemented, measured, and thrown
away:

    guessed tiers                 0.0333
    tiers from the overall score  0.0333   (reproduces the guess exactly)
    tiers from the `code` row     0.0018
    tiers from the `analyze` row  0.0333

`overall_score` is the macro-average across four task types. gpt-4o-mini measured
0.998 at code against gpt-4o's 0.956, and 0.167 at analyze against 0.367 — averaged,
analyze drags mini BELOW gpt-4o and the suggestion reproduces the guess it was meant
to replace. Nine of the twelve goals are code, so ranking by code gives the whole
benefit and ranking by analyze gives none.

There is no single tier that is right for both. `--calibrate` now prints the ranking
PER TASK TYPE and says to pick the row matching the work you actually run:

    task        deepseek-chat-v3.1        gpt-4o     gpt-4o-mini
    analyze                 tier 3        tier 4          tier 2
    code                    tier 2        tier 3          tier 4
    research                tier 4        tier 4          tier 4
    write                   tier 4        tier 4          tier 4

The `research` and `write` rows are flat, which is the table admitting those goals do
not separate these models — the same limit recorded above, now visible where a user
makes the decision rather than buried in an artifact.


## Does orchestration pay on WIDE repo work? (2026-08-05)

`results-wide-k3.json` — six wide goals, three arms, k=3, `--synthesis assemble`,
planner and baseline `openai-compat/openai/gpt-4o-mini`.

A wide goal is one change that must land in SIX files whose parts are independent:
different files, no ordering, no shared reasoning. Six parallel workers could each own
one. It is the only shape where decomposition has a structural case at all — a
sequential change has nothing to split, so asking the question there has a fixed answer
before the measurement.

| goal | baseline | orchestration | agentic |
|---|---|---|---|
| `recordkit_field` | 0.00 | **1.00** | 0.00 |
| `httpkit_method` | 0.44 | **0.55** | 0.00 |
| `unitkit_unit` | **0.89** | 0.61 | 0.00 |
| `authkit_role` | 1.00 | 1.00 | 0.00 |
| `feedkit_source` | 0.00 | **0.56** | 0.00 |
| `gradekit_kind` | **1.00** | 0.88 | 0.00 |

    orchestration - baseline: +0.211  [95% CI -0.293, +0.715]  n=6 GOALS
    the interval INCLUDES zero. Smallest effect six goals could have detected: ±0.684
    cost: baseline $0.0192, orchestration $0.1852 — 9.6x

**Three wins each, and the interval includes zero. Orchestration is not demonstrated
to help, on the shape built to favour it, at nearly ten times the price.**

What the per-goal table shows is sharper than the mean. Orchestration wins exactly
where the baseline scores ZERO (recordkit 0.00 → 1.00, feedkit 0.00 → 0.56) and loses
where the baseline is already good (unitkit 0.89 → 0.61, gradekit 1.00 → 0.88). It is
not better thinking; it is a different failure profile.

### It is not a token budget, and that matters

The obvious reading of "the single call scores 0.00 on a six-file change" is
truncation, which would have a much cheaper fix than orchestration: raise `max_tokens`,
or loop a continuation. Measured directly, that reading is WRONG.

    recordkit_field  stop='end_turn'   733 output tokens
    feedkit_source   stop='end_turn'   861 output tokens
    unitkit_unit     stop='end_turn'  2013 output tokens

Every one stopped VOLUNTARILY, far under an 8000-token ceiling. The model was not cut
off. It emitted files that keep the function it edited and silently drop the rest —
`parse.py` without `parse`, `render.py` without `table` — and considered the answer
complete. Raising the budget cannot fix a model that already thinks it has finished.

**CORRECTION, and it is mine.** The sentence that stood here said the mechanism was
"a worker asked for ONE file emits that file whole." That is WRONG, and diagnosing the
goals orchestration LOST is what showed it. On `gradekit_kind` the orchestrated answer
produced all six files, every one correctly labelled, and dropped every function in
five of them — `weights.py` without `weight_of` or `weighted_total`, `transcript.py`
without `render`, `row`, `header`, `_mark` or `_cell`. It scored 0.0096.

Both arms truncate. Orchestration truncates less often, and that difference is the
whole of the +0.211. It is not a different capability and not a different budget.

### One sentence removes the failure, and it costs 1.4x rather than 9.6x

If the failure is an ambiguity about what "give me the file" means, saying what
complete means should fix it without any orchestration at all. Measured, k=3, one
sentence appended to the plain single-call prompt:

    each block must be the file's COMPLETE current contents — every function and
    constant it has now, including the ones you did not change. A file that keeps only
    the part you edited is not a smaller answer, it is a broken module.

| goal | plain | + one sentence | functions lost, plain -> nudged |
|---|---|---|---|
| `recordkit_field` | 0.028 | **1.000** | 5, 13, 13 -> 0, 0, 0 |
| `feedkit_source` | 0.000 | **0.842** | 6, 8, 8 -> 0, 0, 0 |
| `unitkit_unit` | 0.752 | 0.819 | 0, 1, 1 -> 0, 0, 0 |
| `httpkit_method` | 0.440 | 0.547 | 0, 0, 0 -> 0, 0, 0 |

Output grew from ~805 to ~1227 tokens on the goals that were failing — about 1.4x,
against orchestration's 9.6x.

**The score interval does not carry this claim and is not offered as if it did.** Over
four goals the difference is +0.497 [-0.261, +1.255], which includes zero, as does
every comparison at this sample size. What carries it is the MECHANISM: functions lost
went 5-13 to zero, on every run of every goal, with no overlap between the two
conditions. That is a direct observation, not a noisy mean.

The same sentence is now in Volante's own worker prompt (`src/volante/projector.py`),
conditional on the task changing a file that already exists so it binds nothing for a
task producing prose. Re-measured after the change, twice each:

    gradekit_kind    0.0096 -> 0.8125     0 functions lost
    recordkit_field  1.0000 -> 1.0000     0 functions lost

`gradekit` still scores below its baseline of 1.00, so orchestration's loss there is
NOT only truncation — the remaining gap is something else and is not yet explained.

### The agentic arm scored 0.00 on all eighteen runs

Four ended in a terminal error. The rest are the same escaping loop recorded above:
the model writes files with a triple-quoted `f.write(...)`, a body containing a join
on a newline breaks the inner string, and it rewrites the same broken file until the
loop is exhausted. Twenty iterations did not help. Do not read its zeros as capability.

### One row from the first run of this suite is WITHDRAWN

The first pass reported `httpkit_method  agentic  BASE 0.00  ORCH 0.00  AGEN 0.27`,
which reads as "the agentic arm beats both others here". httpkit's prompt never stated
the answer format, so every arm answering in TEXT emitted unlabelled fences and scored
zero, while the agentic arm — which writes to disk and needs no format — kept its
partial credit. A harness artifact wearing a capability result. It is now the fifth
check in `eval/repo_goal.py`, and no gate check that existed at the time could see it.

### Limits, stated rather than buried

**All six goals are ONE archetype** — "add one item to N per-item tables." Six
instances of one shape are not six independent samples of repo work, so the interval
above is narrower than it looks, and a result across all six would support
"orchestration helps on wide pattern-completion in a six-file stdlib repo" rather than
"orchestration helps."

**Six goals is still too few.** Going from three to six moved the interval from
[-1.101, +1.768] to [-0.293, +0.715] — real progress, and still not enough to exclude
zero at an effect this size. The smallest effect six goals can detect is ±0.684, and
the measured difference is +0.211.

**Raising k will not help.** Within-goal spread is small and the interval is driven
almost entirely by between-goal variance. More runs of the same six goals buy nothing.


## The wide-goal result, once both arms read the same instruction (2026-08-05)

`results-wide-fair.json` — the same six wide goals, three arms, k=3, re-run after the
completeness sentence was added to the goal text every arm sees.

**This supersedes `results-wide-k3.json`, and the +0.211 reported there is withdrawn.**
That run compared a single call given a weak instruction against orchestration given a
better one. The difference it measured was the instruction.

| goal | baseline | orchestration | baseline before the instruction |
|---|---|---|---|
| `recordkit_field` | **1.00** | 1.00 | 0.00 |
| `httpkit_method` | 0.44 | 0.44 | 0.44 |
| `unitkit_unit` | **0.89** | 0.87 | 0.89 |
| `authkit_role` | 1.00 | 1.00 | 1.00 |
| `feedkit_source` | **0.84** | 0.84 | 0.00 |
| `gradekit_kind` | **1.00** | 0.81 | 1.00 |

    orchestration - baseline: -0.034  [95% CI -0.113, +0.045]  n=6 GOALS
    smallest effect six goals could have detected: ±0.107
    cost: baseline $0.0218, orchestration $0.1994 — 9.2x

    baseline wins 6, orchestration 0.

**On wide repo work — the shape built specifically to favour decomposition —
orchestration provides no measurable benefit over a single call, at 9.2x the price.**

Note what the interval is doing here, because it is not the usual complaint. Earlier
comparisons were inconclusive because they were underpowered: an interval of
[-0.293, +0.715] cannot rule anything out. This one is [-0.113, +0.045] against a
detectable effect of ±0.107. It is a NARROW null, not an absent measurement.

### Where the apparent advantage went

The last column is the whole story. Adding one sentence to the prompt moved the single
call from 0.00 to 1.00 on `recordkit` and from 0.00 to 0.84 on `feedkit`, and changed
nothing on the four goals it was already handling. Those two goals were the entire
+0.211 orchestration was credited with.

The sentence names the specific failure rather than restating the requirement:

    Each block must be that file's COMPLETE current contents — every function and
    constant it has now, including the ones you did not touch. A file reduced to the
    part you changed is not a shorter answer, it is a broken file.

The prompt already said "the complete contents of every file you changed" and models
truncated anyway, dropping 5 to 13 functions per answer while stopping voluntarily at
`end_turn` with 6000 tokens of headroom left. They were not short of room and not short
of ability. "Give me the file" was ambiguous and they resolved it the cheap way.

**So the honest conclusion for the engine is narrow and it is negative.** On this
suite, the value orchestration appeared to add over a single call was the value of a
better instruction, available at about 1.4x the output tokens instead of 9.2x the cost.

### What this does NOT say

It does not say decomposition never helps. It says that on SIX goals of ONE archetype —
"add one item to N per-item tables", stdlib-only, six files, everything visible in the
prompt — a single well-instructed call matches a planned, routed, multi-worker run.
Goals with genuine cross-file reasoning, a repo too large to show, or work needing
tools are all outside what was measured.

It also does not excuse the agentic arm, which scored 0.00 on all eighteen runs with
ten terminal errors — the escaping loop documented above, unchanged.

## The depth-aware routing estimate, measured against the suite (2026-08-14)

The router's default input-token estimate now rises when a task description names
files ("Read src/parser.py ...") or warns the input is large ("the whole
repository"), so small-window models are priced for the content a named artifact
will actually put in front of them. `eval/depth_route.py` simulates the real Router
against the measured k5 suite — no providers, no spend — and the first run found a
bug and fixed it, which is the whole method in one paragraph.

**The defect the measurement caught.** The first draft counted any
slash-separated word pair as a file reference. Three of the twelve suite goals
write either-or notation with slashes — "min/max", "10/4", "int/str/None" — and all
three received a spurious estimate uplift (4096 to 8192 tokens). Decisions did not
move on this suite (every model is 128k and the medium-difficulty target of 32768
dwarfs the +16k cap), but on a mixed-window inventory those prose slashes would
have pushed small-window models into the truncating pool for no reason. The
reference rule now requires a dotted filename after the slash, which drops all
three false positives and keeps `src/parser.py`. The regression test pins it.

**The invariance result, after the fix.** Routing every measured goal under the old
engine behavior (the old estimate passed explicitly, which is exactly what the router
ran before the change) and the depth-aware default — same inventory, same difficulty
as the direct path:

    estimates moved:    0/12
    decisions changed:  0/12
    mean loss per goal: 0.1244 old vs 0.1244 new

The suite's goals do not name files, so the heuristic is inert here by
construction — the number above is the honest null result: the change did not
disturb existing routing on the measured suite. The 0.1244 loss is the "route
against declared metadata" baseline published above, reproduced by a fresh
simulation rather than restated from memory.

**The mechanism, where the heuristic can act.** One trivial goal, a mixed-window
inventory (a tier-4 8k-window model that outranks everything on metadata, a tier-3
32k model, a tier-3 128k model):

    plain               est=   256 -> small/8k   (truncation: no)
    one file            est=  2304 -> small/8k   (truncation: no)
    three files+large   est= 14592 -> mid/32k    (small/8k truncating, rank 1 -> 3)

Naming three files costs 2x2048 + 4096 tokens of estimate, which crosses the 8k
model's usable input: it is flagged `requires_truncation` and demoted below the
32k candidate, whose headroom is untouched. That is the intended behavior — and it
is a mechanism demonstration, not a quality claim: the synthetic window-size models
have no measured scores, and the loss metric deliberately stops at metadata.

**The scope, stated rather than assumed.** Depth only moves decisions for tasks
whose descriptions actually carry these signals, and only where the raised target
exceeds the difficulty floor: on `trivial`/`easy` tasks (targets 4096/8192) a
file-naming goal can flip a small-window candidate; on `medium`/`hard` (32768/131072)
the difficulty target already dominates, and the +16k cap means a description can
never push the estimate past the hard-difficulty target. The router still does not
know real file sizes — the estimate is a lower bound, and the Projector re-checks
the real prompt at execution time.

## The circuit breaker, measured against the runtime's own admission policy (2026-08-14)

`eval/breaker_sim.py` counts provider calls against a model in a permanent
outage (every attempt fails transiently), driven by the REAL `CircuitBreaker`
with an injected clock and the runtime's per-candidate retry policy — no
providers, no network, no spend.

    scenario                                no breaker  breaker  avoided
    10 tasks, 30s apart, max_retries=2              30       15     50%
    100 tasks, 10s apart, max_retries=2            300       51     83%
    100 tasks, 5s apart, max_retries=0             100       10     90%

The saving is exactly the tasks whose candidate is skipped: the task that
opens the breaker still pays its full retry budget (the breaker is checked per
candidate, not per attempt), and each post-cooldown probe also pays its budget
before the next failure reopens the breaker. What the breaker stops is the
tasks in between — the ones that would otherwise have paid the full budget
against a model already known to be down.

No failure rate was assumed in the three rows: every row simulates a model
that fails 100% of attempts, which is the honest worst case for the repeated
consumption the breaker exists to stop. The breaker's own defaults (threshold
2, cooldown 60s) are product defaults, not measured claims; the avoidance
numbers above hold for those defaults and degrade predictably with a higher
threshold or longer cooldown.

## Checks for an error, and small local models (2027-01-02)

Two of the [example runs](../../docs/example-runs.md) flagged a right answer. Both goals state an
error, and the prompt did not say how to check one. So `qwen2.5-coder:7b` made up
`assert median([]) == ValueError` and `assert parse_duration('5x') raises ValueError`, which fail
whatever the answer does. Only one of the eleven eval goals of August 2026 speaks of an error, so
the measurements above could not show this.

A goal that speaks of an error now adds one line to the prompt. It asks for
`assert raises(ValueError, lambda: f(x))`, where `raises` is a helper that Volante defines. Each
model wrote its checks once per goal and prompt, at temperature 0. The same answers then ran against
both sets of checks in Docker. The last two columns say how many were flagged, passed, or left at
"not enough evidence". Two answers with the same code count once.

| Checks from | Goals | Answers | 0.12.0 | 0.12.1 |
|---|---|---|---|---|
| Four small local models | 46 that state an error | 289 right | 252 / 24 / 13 | 114 / 158 / 17 |
| | | 225 broken | 205 / 10 / 10 | 216 / 1 / 8 |
| | | 80 that ignore the error | 60 / 14 / 6 | 78 / 0 / 2 |
| | 22 that state none | 70 right | 22 / 40 / 8 | 18 / 42 / 10 |
| | | 70 broken | 68 / 0 / 2 | 67 / 0 / 3 |
| `claude-sonnet-5-6` | 27 that state an error | 38 right | 0 / 22 / 16 | 0 / 34 / 4 |
| | | 38 broken | 22 / 4 / 12 | 38 / 0 / 0 |
| | | 20 that ignore the error | 0 / 18 / 2 | 20 / 0 / 0 |
| | 12 that state none | 12 right | 0 / 9 / 3 | 0 / 9 / 3 |
| | | 12 broken | 12 / 0 / 0 | 12 / 0 / 0 |

No check from Sonnet flagged a right answer. With the old prompt it left the error out, though, and
18 of 20 answers that ignore the error passed.

A goal that states no error gets the same prompt as before. Its numbers moved a little because a line
that is no Python no longer counts as a check.

Checks from a small model still flag about a third of the right answers. Of the 132 left, 59 met a
check with a wrong expected result, 49 a name that does not exist, and 26 an error expected from a
valid input. Some met more than one of these, and a few failed for another reason. On goals that
state an error, before and now:

| Model | Right answers flagged |
|---|---|
| `qwen2.5-coder:7b` | 62, then 16 of 73 |
| `llama3:8b` | 63, then 19 of 72 |
| `mistral:7b` | 72, then 30 of 72 |
| `phi3:mini` | 55, then 49 of 72 |

Most of the gain is in the small goals. For the ten larger ones that state an error, these models
flagged 61 of 81 right answers, and still flag 53.

Some details of the change come from these runs and from nine more small goals:

- The line is left out when a goal speaks of no error. When every goal had it, `qwen2.5-coder:7b`
  wrote checks for errors that were not in the goal, and flagged all 22 right answers to the ten
  larger goals without one. Without the line it flagged 10.
- Words such as "x raised to the power n" and "the mean squared error" do not count as an error. On
  five such goals the four small models flagged 11 of 20 right answers with the line, and 3 without.
- Small models write `ValueError` even when the goal names no error, or when it says "exits with an
  error". So a name that is not in the goal becomes `Exception`, and there an exit counts too. A
  `NameError` does not, or an answer without the function would pass.
- A generator runs only when something reads it, so `raises` asks it for one value. Without that, a
  right generator looked as if it raised nothing.

There are 68 goals. Thirty are small: the six of the example runs, and 24 that were written for this
measurement, with their right answers, before any check was seen. The 18 of them that name an error
count twice. The second time they say "raises an error", and an answer with an error class of its own
is right too. The larger goals are the eleven of `EVAL_SUITE` and `DEPTH_SUITE`, and nine of those
again with an error rule added. Their right answers are the GLM answers of January 2027 with full
marks, and a wrapper adds the error. A broken answer has one change, most often in the error rule, or
a first function that returns 0.

Limits:

- One broken answer that was flagged before passes now: `to_roman` with the checks of `phi3:mini`.
  All its old checks failed with a `NameError`, which would have flagged any answer.
- Sonnet wrote its checks in one conversation that held all goals, outside Volante. The 18 goals that
  say "raises an error" are not in its rows, because it got them only with the new prompt. There it
  flagged none of 34 right answers, and all 18 broken ones.
- Of the local models, only `qwen2.5-coder:7b` got the eleven larger goals as they are.
- Many answers share a goal, and each model wrote its checks once per goal, so these counts do not
  give a rate for other goals.

Last, the six goals of the example runs went through the CLI six times with each version, with
`qwen2.5-coder:7b` and Docker. 0.12.0 flagged 9 of its 15 right answers, and the new version none of
its 13. The first half of these runs used an earlier commit of the change.
