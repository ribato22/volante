# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.12.3] - 2027-01-03

**A new README, on GitHub and on the PyPI page. Volante runs as 0.12.2 did.**

### Changed
- **The README opens with a picture of what Volante does.** A goal goes to a model that is out of
  quota, and the next one answers. Three lines of code lead to a first answer, the everyday commands
  are in one block, and what was measured is a table of four questions.
- The README now says three things that it left out. `--verify` checks Python only. A ChatGPT plan
  counts as 0 in `credit_usd`, because Codex reports no cost. And when a model is down, the next one
  can be an API that costs money.

## [0.12.2] - 2027-01-03

**Volante has an icon, and its descriptions use plain words. It runs as before.**

### Added
- The Claude Code plugin and the Claude Desktop bundle have an icon. It is a steering wheel, which is
  what the word "volante" means. The drawing is in [docs/icon.svg](docs/icon.svg).

### Changed
- **The documentation tells you to install Volante before you add the Claude Code plugin.** The first
  start of the MCP server downloads about 50 MB, and Claude Code waits 30 seconds for a server. At
  20 Mbit/s the first start failed and the second one worked. At 5 Mbit/s three in a row failed,
  because the download of Python began again each time. After
  `uv tool install --python 3.12 "volante[mcp]"` the plugin uses that installation and downloads
  nothing.
- PyPI, the plugin list in Claude Code, the MCP Registry and Claude Desktop describe Volante in plain
  words. They used terms such as "orchestration control plane" and "hard-capability filtering".

## [0.12.1] - 2027-01-02

**The MCP server starts on computers with an older default Python, and `--verify` can check an
error that the goal states.**

### Changed
- **The README is short.** It had 1,041 lines, and the first command stood on line 174. Now it says in
  fewer than 200 what Volante is for, how to start, what was measured, and when to use something else.
  The old text moved to [docs/engine.md](docs/engine.md) in full.
- [docs/example-runs.md](docs/example-runs.md) shows seven complete runs with a small local model. Three
  of the answers are wrong, and `--verify` found two of them. In two other runs the answer was right
  and a check was wrong.
- When no model is set up, the message links to the list of settings.
- 0.3.0 is yanked on PyPI. It was the last release that allowed Python 3.11.0 to 3.11.9, so pip
  installed it there without a word. Now pip stops with an error.

### Fixed
- **The MCP server starts on computers with an older default Python.** `uvx` runs a package on the
  first Python it finds, and when it is asked for `volante[mcp]` it does not look for a newer one.
  Where the first one is older than 3.11.10, as on Ubuntu 22.04 and Debian 12, the server never
  started. That was so for the Claude Code plugin, the MCPB bundle, the Smithery and MCP Registry
  entries, and every command in the documentation. They now ask for Python 3.12, and `uvx`
  downloads it when it is missing, also next to a newer one. Where uv may not download anything,
  install Python 3.12 first. If you added the server by hand, put `--python 3.12` in front of
  `--from`.
- **`--verify` can check an error that the goal states.** Nothing told the model that writes the
  checks how to say that an input raises an error. Small models made something up, such as
  `assert f('5x') raises ValueError`, and such a line fails whatever the answer does. Claude Sonnet
  left the error out, so an answer that ignored it passed. Now the check reads
  `assert raises(ValueError, lambda: f('5x'))`.
  - With checks from four small local models, 114 of 289 right answers to goals with an error were
    flagged. 0.12.0 flagged 252. Checks from Claude Sonnet now find all 20 answers that ignore the
    error. Before, 18 of them passed.
  - When the goal does not name the error, any error will do. A goal that speaks of no error gets the
    same prompt as before.
  - A check that is no Python is left out. Checks that only expect errors count as "not enough
    evidence", because none of them looked at a result.
  - Over all goals, checks from these small models still flag about a third of the right answers.
    [The measurement](eval/artifacts/README.md#checks-for-an-error-and-small-local-models-2027-01-02)
    has all numbers.

## [0.12.0] - 2027-01-02

**An answer with broken Python goes back to the model once, and orchestration was compared with one
call again on current models.**

### Added
- **An answer with broken Python goes back to the model once.** In the comparison below, one call
  failed one goal of 19: an example in a docstring held the quotes that end it, and Python could not
  load the file. When a Python file in an answer does not parse, Volante now shows the same model
  the faulty line and asks for the whole answer again. A `notice` in the summary says so.
  - The second answer is used only when its Python parses and no code block, class or function is
    missing from it. Otherwise you get the first one, and the notice gives the line and the reason.
  - An answer that parses costs no second call. Of the 75 answers saved in that comparison, the
    check picks out only the broken one. It uses the Python that Volante runs on.
  - In the library, your `on_text` also gets a sentence from Volante about it. While the second
    answer is written it gets empty texts, so that it can still stop the run.
  - What this does to the results has not been measured.
- **Orchestration was compared with one call again, on current models.**
  [The protocol](eval/PROTOCOL-2027-01.md) was published first, and
  [the results](eval/artifacts/2027-01/README.md) hold every answer. With GLM-5.3-Flash, one call
  solved 18 of 19 goals and orchestration all 19, at 5.5 times the cost: +0.053 [95% interval -0.058
  to +0.163], so no difference was shown. With GLM-5.4, five goals were all ties at full marks, at
  15.8 times the cost. Each goal ran once, and the goals are easy for current models.
  `volante --help` now quotes this comparison next to the older one.

### Fixed
- **Orchestration keeps the complete answer it has.** Synthesis already asked again when Python in
  its answer did not parse. When that second call failed or ran out of time, the run lost the first
  answer with it. And a second answer that parsed was always used, even if it left files out.
- **Orchestration says that it asked again.** Two complete answers used to stream in a row, without
  a word about why. Now only the first one streams, and the result has the same `notice`.
- **Orchestration no longer pays for a second call over a console session or a signature in a
  README.** The check took them for broken files. It would have picked out two valid answers of the
  same 75.

## [0.11.1] - 2027-01-02

**Models that think first get the time they need, and workers that use tools hear what they need
to know.**

### Changed
- **The evaluation scores hidden tests only.** On single-file goals, 30% of the score was for tests
  and a README that were merely present, even in an answer that solved nothing. New scores cannot
  be compared with the ones published before.
- **The evaluation waits out an outage instead of scoring it.** It can also stop at a cost
  (`--max-cost-usd`), and it saves every answer as soon as it is paid for. What it could not
  measure is listed.
- **Every call of the evaluation asks for temperature 1**, so its arms differ in structure alone.
  Orchestration used to run at 0 and 0.7, the other arms at 0.
- **An equal score in the evaluation is a tie.** It counted as a win for the cheaper arm, so a table
  of equal scores ended in `VERDICT: BASELINE`. That line is gone. The report gives the mean of each
  arm and the interval of the difference.

### Fixed
- **Orchestration gives a model that thinks at length time to finish.** Planning, each worker and
  the synthesis may now take 15 minutes each, and a plan or a synthesis 32,768 tokens. The limits
  were 2 to 10 minutes and 8,192 tokens. Current models think before they answer, some for more
  than ten thousand tokens, and were cut off and billed. A worker that ran out of time was also
  started twice more on the same model. Its task now goes to the next model.
- **An answer from a subscription may take 15 minutes too.** `claude` and `codex` were stopped after
  two minutes in all, also when one call was the whole run. `CLAUDE_CODE_TIMEOUT` and
  `CODEX_TIMEOUT` set another limit, in seconds.
- **Claude keeps its reasoning between tool calls.** In agentic tasks, Volante sent Claude's turns
  back without their thinking blocks. No request failed, but Claude lost the reasoning that had
  led to each tool call. Volante now needs version 0.47 or later of the `anthropic` package, the
  first that supports thinking.
- **Models that think first work through an OpenAI-compatible endpoint.** GLM was checked against
  Z.ai's API. What the others need comes from their documentation and was checked against a local
  server.
  - In agentic tasks, Volante sends back the reasoning that GLM, Kimi and DeepSeek want returned,
    and the signature that Gemini puts on a tool call. Kimi, DeepSeek, and Gemini 3 and 4 reject
    the next request without it, so such a task ended at its second turn. When the context of a
    small local model is full, the oldest reasoning is left out first.
  - Kimi K3 accepts no temperature but 1. It says so in words that Volante did not recognise, and it
    is the default `MOONSHOT_API_KEY` model, so every call to it failed.
  - An answer that is not streamed may take 15 minutes. It was cut off after two, and billed.
  - When a server reports no usage, the estimate of the cost counts the thinking too.
- **A worker that uses tools is told when one turn is left.** It has 8 turns, and when it still
  used a tool in the last one, its task failed and all its work was lost.
- **It is told to hand over its files.** Only its last message reaches the next worker and the final
  answer. Nobody said so. In one run, a worker only described the tests it had written, and the next
  one had to write them again.
- **It is told what it can run.** In Docker, `run_python` has the standard library and no network. A
  model spent most of its turns looking for `pytest`.
- **`volante --orchestrate` prints whole lines.** Models send a few characters at a time, and each
  piece had its worker's label in front of it, so nobody could read the live output. Each turn of a
  worker now starts on a new line, in the Web UI as well.
- An error that an OpenAI-compatible server sends in the middle of an answer counts as an outage. A
  worker tries again, and other calls go to your next model. It used to end the run.
- An account without balance at Z.ai or DeepSeek is not retried. Volante goes on to your next model.
- A run that the sandbox stops for printing too much always reports exit code -9. On a busy
  machine it sometimes reported 255.
- The README quotes the false-alarm rate of the `--verify` prompt that ships: it flagged 0 of 8
  correct answers. The 45% quoted before was measured with the first version of that prompt.

## [0.11.0] - 2027-01-01

**One model call by default on every surface, and Windows support.**

### Changed
- **`volante_run` answers in one model call.** The MCP tool used to plan a task DAG, run it
  and synthesise the result for every goal. Across 72 paired runs that cost 8.8x as much as
  one call and was not measurably better. Pass `orchestrate: true` for the old behaviour. You
  need it when the goal has to run code, read a file or fetch a URL, which one call cannot do.
- **The Web UI answers in one call too.** Tick **Orchestrate** for the old behaviour. On a
  subscription-only setup the planning probe now waits for the first orchestrated run instead
  of running at every start.
- **`--model` and `--provider` decide who answers.** They only ever set the planner, which the
  default one-call path does not have, so they were ignored there. Now only the models you name
  are used, for failover and `--verify` as well. When none of them can take the goal, Volante
  says why and exits with code 2 before it sends anything.
- **One call sends your goal once, and whole.** It went out twice, and each copy could fill only
  half of the model's context, so a long goal lost its middle without a word. A model too small
  for the goal is now skipped. When none is large enough, Volante says so and sends nothing.
- **A streamed answer is printed once.** The CLI used to repeat it under `FINAL:`. That heading
  now appears only when more than the answer was streamed, as in an orchestrated run. A script
  that looks for it needs `--no-stream`, or better `--json`.
- **`VOLANTE_MAX_SUBSCRIPTION_CALLS` covers one-call runs**, and the call that writes the
  `--verify` checks counts toward it.
- **The Claude Code plugin no longer ships the `orchestrate` skill.** It told agents to split
  work across models, which is what the measurement argues against. `/volante:run` stays.
- **Only the SDK you need is loaded.** Volante loaded both the Claude and the OpenAI one at every
  start. With only Ollama or OpenAI-compatible models, a start on a Windows machine went from 2.9
  to 0.8 seconds. With only Claude it went from 3.0 to 2.5.

### Added
- **A one-call entry point for library users:** `make_direct_runtime_factory` and
  `Runtime.aanswer`. `aexecute` still plans and orchestrates.

### Fixed
- **Running code, piped output and subscription CLIs work on Windows.** The test suite now runs
  there in CI.
  - `--verify` and `run_python` never worked there, and `--verify` was billed all the same. Both
    now run through Docker Desktop. `VOLANTE_SANDBOX=subprocess` relies on POSIX process groups,
    so it is refused on Windows.
  - Output sent to a pipe or a file is UTF-8. It crashed on the first character outside the
    legacy code page.
  - A `claude` or `codex` that npm installed is found, and `claude` gets the variables without
    which it has no network. Checked with `claude`, not yet with `codex`.
  - Stopping a subscription CLI also stops the processes it started.
- **A cut-off answer no longer ends the run.** It raised an error after the call had been
  billed, and the usage ledger never heard of it. Now the next ranked model is asked and every
  call is recorded. When no model finishes, you still get the text of the best-ranked one that
  was cut off, marked as unfinished: `partial_text` in `--json` and on `RunResult`.
- **A one-call Claude answer may take longer than two minutes** through MCP, `--json` and
  `--no-stream`. Those asked for an unstreamed reply, which is silent until it is finished, and
  the 120-second limit on silence cut it off. Every Claude call now streams between Volante and
  Anthropic, so a proxy behind `ANTHROPIC_BASE_URL` has to support streaming. Orchestrated runs
  keep their own time limits.
- **An overload or a dropped connection in the middle of an answer counts as an outage.** An
  orchestrated run tries the next model instead of failing.
- **`--verify` looks for a sandbox before it pays for the checks.** The first download of the
  sandbox image no longer counts against the time limit of the code it runs, and
  `.runs/<id>/` is removed afterwards. When there was nothing to check it says so, instead of
  staying silent about a verification you asked for and paid for.
- **Only a missing price is reported as one.** Every run on Ollama or Codex ended with a warning
  that the cost shown was not what you were charged, which was false. The warning now names only
  card-billed models that ran without a configured rate.
- **`--json` explains the routing of a one-call run**: every candidate with its score or the
  reason it was rejected. `--prefer` is reported as you set it, not always as `quality`.
- **A run that finds every model in its cooldown after repeated failures says so.** It reported
  "no configured model could answer", as if the setup were wrong.
- **The Web UI keeps the text it had streamed** when a run fails or the connection drops.
- **Codex answers made of several messages keep the line breaks between them** while they stream.

### Security
- **On Windows the CLI and the MCP server no longer start a program found in the current
  folder.** Windows looks there before `PATH`, so a cloned repository could bring its own
  `docker.exe` and have it run.

## [0.10.1] - 2027-01-01

**Claude API calls work again on a fresh install.**

### Fixed
- **Every Claude API call from a fresh install failed before it was sent.** `anthropic`
  2.0.0 (2026-10-21) removed `temperature`, which Volante passed on every call, so
  `ANTHROPIC_API_KEY` users got a `TypeError`. With an older SDK the request went out and
  Claude 4.7 and later rejected it with a 400. Volante no longer sends it. Subscription
  use through `claude -p` does not go through this SDK and was not affected.
- **OpenAI reasoning models work through the OpenAI-compatible slots.** When a model
  answers that it does not support `max_tokens` or `temperature`, Volante switches to
  `max_completion_tokens` or drops the temperature, sends the request again, and remembers
  for the rest of the process. Every other endpoint still gets both parameters.
- **Claude 5.1, 5.2, 5.5 and 5.6 models have real limits and prices.** They used the
  fallback for unknown models: answers cut at 8,192 tokens, and priced at the top of the
  table. Sonnet 5 is now counted at $2 in and $10 out per million tokens, not $3 and $15:
  Anthropic dropped the announced increase.
- **Planning, synthesis and the `--verify` checks leave room for a model that thinks
  first.** Thinking counts toward the output limit and every Claude 5 model thinks.
  Planning was limited to 2,048 tokens, synthesis to between 2,048 and 8,192 depending on
  the artifacts, and the checks to 900. All three are now 8,192, still bounded by what the
  model allows.
- **A sandbox timeout holds on Python 3.13.** It overran by five seconds when the code
  under test left a process holding its output open.
- The README's MCP install commands pinned 0.9.0 throughout 0.10.0. A contract test now
  checks every documented pin.

### Changed
- **The default Claude API model is `claude-opus-5-6`**, was `claude-opus-4-8`: $4 in and
  $20 out per million tokens instead of $5 and $25. It requires 30-day data retention
  unless Anthropic lets your organisation use it without. On zero data retention, set
  `ANTHROPIC_MODEL=claude-opus-5-5`, which costs the same.
- **Claude models older than 4.7 run at Claude's default temperature.** They accept the
  parameter, and with an older SDK Volante asked for 0 when planning and writing checks and
  0.7 otherwise.
- `anthropic` and `openai` now have upper bounds (`<3`, `<4`), and a weekly CI run puts both
  adapters through the newest allowed releases.

## [0.10.0] - 2026-08-15

**Routing sees depth, calibration learns from real use, and the wallet is protected.**

### Added
- **The routing estimate now sees context DEPTH, not just the difficulty label.** The
  default `estimated_input_tokens` rises (bounded, +16k cap) when a task description
  names file paths — each distinct reference costs a 2k-token content allowance,
  because a named artifact enters the prompt as content, not as a path — or uses
  explicit size language ("large file", "the whole repository", "multiple files").
  A small-window model is now flagged `requires_truncation` for a depth-heavy task
  where it previously scored full marks on context headroom, and the trace says when
  the target was raised above the difficulty floor. Deliberately conservative: the
  router still does not know the real file sizes, and the Projector re-checks the
  actual prompt at execution time.

  **Measured against the eval suite, and the measurement found a defect in the first
  draft.** `eval/depth_route.py` simulates the real Router against the k5 suite with
  no providers and no spend. The first rule counted ANY slash-separated word pair as
  a file, and three of the twelve suite goals write either-or notation with slashes
  ("min/max", "10/4", "int/str/None") — all three got a spurious uplift that would
  push small-window models into the truncating pool on a mixed-window inventory.
  The reference rule now requires a dotted filename after the slash (so `src/parser.py`
  counts and "min/max" does not), and the regression test pins it. After the fix,
  routing every measured goal with both estimators produced **0/12 decisions changed
  and identical mean loss (0.1244)** — the honest null result: the heuristic is inert
  on goals that do not name files, and it does not disturb existing routing. The
  mechanism demonstration (one trivial goal, an 8k-window model outranking everything
  on metadata): naming three files raises the estimate from 256 to 14592 tokens,
  flags the 8k model `requires_truncation`, and demotes it from rank 1 to rank 3
  behind a 32k candidate. Full numbers: `eval/artifacts/README.md`.

- **Verified runs from real use are now calibration evidence, automatically.** Every
  `--verify` run that answered in one call appends an observation to a feedback
  ledger (`~/.volante/feedback.jsonl`, `VOLANTE_FEEDBACK_FILE`, blank disables it),
  and `--calibrate` merges the default ledger on its own when it exists —
  `--calibrate-feedback LEDGER` adds other ledgers, `--no-calibrate-feedback`
  disables the merge entirely. Only runs whose derived checks **all passed** are
  graded (score 1.0): that is the detector's verdict-like output, while a flagged run
  is wrong 45% of the time about the answer — its checks are wrong, not the code — so
  it is set aside and counted by reason (`checks_failed`, `too_few_checks`, ...).
  Attribution is single-model only: a run is credited to the one executed model of
  the direct path, and a run whose producing model cannot be identified is not
  recorded. Goals are deduplicated across ledgers and the measurements file, because
  `confidence` counts DISTINCT goals and a goal verified twice is the same claim
  twice. The ledger tolerates a corrupt line (skipped, counted, warned) rather than
  failing calibration.
- **Real-usage evidence goes stale, and the merge says so.** Observations older than
  90 days are discarded from the merge (`VOLANTE_FEEDBACK_MAX_AGE_DAYS`, 0 for no
  cutoff): the ledger describes a model as it runs today, and a slot can be re-tuned
  or replaced. The count of runs set aside for age is reported next to the other
  discard reasons.
- **A circuit breaker keeps a model in a known outage from consuming calls again
  and again.** The old failure handling was sound but admission-bound: a model
  that starts timing out collected backoff retries on one task, was rerouted, and
  the next task probed it again. The breaker counts CONSECUTIVE failures per model
  (default 2, `VOLANTE_BREAKER_THRESHOLD`); once it opens, every call site — the
  Runtime's candidate loop, the agentic worker's retry loop, and the direct path —
  skips the model until the cooldown expires (default 60 s,
  `VOLANTE_BREAKER_COOLDOWN_SECONDS`), and the run trace says exactly that ("skip:
  ... circuit open") instead of burning another attempt. After the cooldown the
  model is probed once; one failure slams it shut again, one success resets the
  streak. What counts as an outage is the failure classes the engine already
  singles out for backoff or fail-fast reroute (timeout, retryable,
  candidate/provider unavailable); what does NOT count is depletion
  (`quota_exhausted`, a billing truth the run gate already handles) and empty or
  incomplete output (evidence for calibration, not circuit state). State is per
  process by design — the breaker protects the wallet within one session, and
  concurrent CLI/MCP/UI sessions each see their own outages.

  **Measured against the runtime's own admission policy.** `eval/breaker_sim.py`
  counts provider calls against a model that fails 100% of attempts, driving the
  real breaker with an injected clock and the runtime's per-candidate retry
  policy (no providers, no network): 30 → 15 calls for 10 tasks 30s apart with
  max_retries=2 (50% avoided), 300 → 51 for 100 tasks 10s apart (83%), and
  100 → 10 for 100 tasks 5s apart with max_retries=0 (90%). The residue is the
  opening task and one probe per cooldown, each paying the full retry budget —
  the exact floor a per-candidate gate can hold.
- **Every outage the breaker sees is also persisted**
  (`~/.volante/reliability.jsonl`, `VOLANTE_RELIABILITY_LOG`, blank disables it):
  one line per outage event with the model, the kind ("timeout",
  "provider_unavailable", "candidate_unavailable"), and a timestamp. The ledger is
  the raw material for folding real-usage reliability into calibration; folding it
  in is deliberately not done yet, because its merge semantics (weights against
  eval-time null runs) deserve the same measured design the feedback merge got.

## [0.9.0] - 2026-08-04

**Calibration counted the same goal twice.** `confidence` was computed from the number
of RUNS, so repeating one goal read as accumulating evidence. Measured: the bundled
suite's single `analyze` goal returned 0.17 on five runs out of five — zero variance,
therefore zero new information — yet confidence moved 0.25 → 0.625. Thirty repeats
reached 0.9, the ceiling reserved for thick evidence, from one observation. This was
reachable through the documented path: `eval.calibrate_models` runs exactly one goal
each for `analyze`, `write` and `research`.

### Changed
- **`confidence` counts DISTINCT GOALS, not runs** — `goals/(goals+3)`. The profile's
  claim is about a task TYPE, and the goal is the unit that claim generalises over;
  extra runs of one goal reduce measurement error within it but extend the claim to
  nothing. Broadening coverage now raises confidence and re-running does not.
- **Measurements may name the goal each run came from**, and `eval.calibrate_models`
  now records it: `{"goal": "slugify", "score": 1.0}`. A bare number is still accepted
  for hand-written and third-party files, but a task type recorded that way has
  unverifiable breadth — it keeps the run-count confidence it was written against and
  `--calibrate` warns that the figure may be overstated. Entries that mix labelled and
  unlabelled runs count as unverified: half a label cannot establish breadth.
- **A malformed entry is rejected rather than read past.** Reading an unknown key as
  "no goal" would silently discard exactly the breadth the field exists to record.

### Fixed
- **The published `quality-profiles-k5.json` overstated its own weight.** It claimed
  `confidence: 0.625`; the honest figure is **0.25**, because three of its four task
  types rest on one goal each. Every task score is byte-identical — only the weight the
  router gave them was wrong. The corresponding blend in `eval/artifacts/README.md` is
  corrected from 37.5% to 75% tier influence. This is the fifth number this project has
  had to correct downward, and the second on this same artifact.
- **Every measurements file is re-keyed to `openai-compat/<wire>`.** The 0.8.0 id fix
  applied to new runs; the files shipped in the repo still carried the old
  `{prefix}/{wire}` keys, so the worked example the README tells you to run produced a
  profile matching no configured model. Keys only; no score changed.

### Measured, and it does not flatter the feature
- **Per-task-type routing is not demonstrated to be worth anything** across the three
  models mapped at k=5. Routing scores 0.9320 against 0.9140 for always using the best
  single model, and that entire +0.0180 comes from ONE goal. Broken down: `code`
  (9 goals) is won outright by the best-overall model, `research` scores exactly 1.000
  for all three, `write` gives +0.0220 with a 95% CI of [-0.1133, +0.1573] — noise —
  and only `analyze` is real at +0.1940 [+0.0996, +0.2884]. That interval is narrow only
  because the runs barely move, and both its numbers are failing scores: 1 of 6 checks
  against 2 of 6. This is a limit of the INSTRUMENT — the suite cannot currently measure
  three of the four task types it routes on — not a result about routing.

## [0.8.0] - 2026-08-04

**The calibration workflow in 0.7.0 never worked.** Anyone following the documented
three steps got `ValueError: quality profiles reference unknown models` at startup,
every time. That is the reason for this release.

### Fixed
- **`--calibrate` produced ids the runtime does not register.** `eval.calibrate_models`
  built `openai_compat/...` while bootstrap registers `openai-compat/...`, so the
  profile named models that did not exist and the Registry rejected the file. Measuring
  worked, calibrating worked, and pointing Volante at the result failed at startup.
  Both sides now share one rule — `*_NAME` first — pinned by tests against bootstrap's
  own output for the default, named and numbered slots. Note the limit: a measurements
  file written by an older version still carries the old ids, so re-measure or re-key it
  before calibrating.
- **A shared profile could not be used anywhere but the machine that produced it.**
  Naming one model the current process does not configure rejected the whole file. A
  calibration describes the inventory it MEASURED, so entries matching nothing are now
  dropped and named in a warning, while a file where NOTHING matches still fails fast —
  that is the typo protection the check exists for.
- **A run priced at zero now says so.** The three-variable quickstart leaves
  `*_COST_IN`/`*_COST_OUT` unset, which prices every call at zero, so the footer read
  `billed_usd: $0.000000` while real money left the account — the only inaccuracy this
  meter can produce that LOOKS correct. The warning sits directly under the figure it
  qualifies and names the setting to fix it. (A table of default prices for known models
  was considered and rejected: a stale price shipped in a package misleads more than a
  zero that announces itself.)
- **The agentic tool rejection names the setting that fixes it.** `*_TOOLS` defaults to
  False, so an endpoint that supports tool calling is filtered out of every agentic task
  until declared. The default is deliberate; the message now says `set this model's
  *_TOOLS=1` rather than leaving the reader to find it.

### Added
- **`--calibrate` prints suggested tiers, per task type.** At k=5 a profile does not
  outweigh a tier that disagrees with it — the router blends them by confidence
  (n/(n+3)) and the tier still carries 37.5%. So the useful output of a calibration is
  also knowing what to declare. Ranking by the overall score was implemented, measured,
  and thrown away: it reproduced the guessed tiers exactly, because averaging across
  task types put the model that measured 0.998 at code BELOW one that measured 0.956.
  There is no single tier right for two task types, so the table is per type and the
  caller picks the row matching their work.
- **`write` and `research` goals**, so a profile can cover every task type — which is
  what `--calibrate` requires before it will emit `overall_score` at all. Both are
  graded mechanically and built against the attack that beat this suite's first draft:
  a RULES block listing what the checks look for IS an answer key. Nothing the checks
  reward appears in the prompt.

### Changed
- Published measurements for three model families at k=5 (`eval/artifacts/`), and a
  correction to the routing figures derived from them: the earlier 0.0017 came from a
  test script where `confidence` defaults to 1.0, and against the profile a real
  `--calibrate` writes the routing loss is unchanged from using no profile at all.


## [0.7.0] - 2026-08-04

**One call is now the default.** Volante has always planned, decomposed and synthesised,
and 72 paired runs of its own eval say that does not pay. The router — the half that
does pay — is untouched.

There is no 0.6.0 on PyPI. It was prepared, and then the measurement that motivated
`--direct` came back and changed the default underneath it, which is a breaking change
and deserves its own number rather than being smuggled into a minor one. Its contents
are below, under this version.

### Changed
- **One call is now the default; `--orchestrate` opts into the task DAG.** Volante has
  always planned, decomposed and synthesised, and its own eval says that does not pay.
  Measured across 72 paired runs, nine goals, both arms in the same session:

  | | mean | total cost |
  |---|---|---|
  | one call (router still choosing) | 0.935 | $0.047 |
  | orchestrated | 0.888 | $0.418 (**8.8x**) |

  The difference is -0.047 with a 95% CI of [-0.135, +0.041]. Read the upper bound
  rather than the mean: even at its best, orchestration is worth about +0.04 here, and
  it charges an order of magnitude for that. An earlier run of 18 pairs pointed the
  other way (+0.104) and could not resolve anything below ±0.198 — which is why the
  default was left alone then and is being changed now.

  The router is unchanged and still does the half that pays: hard capabilities enforced,
  eligible models ranked on metadata and evaluation evidence, decision recorded. What is
  dropped is the planning and synthesis around it. `--orchestrate` remains one flag away
  and is what a goal needing a TOOL LOOP still wants — running code, reading a file,
  fetching a URL — which a single call cannot do at all.

### Added
- **`volante --verify`: check the answer by RUNNING it.** Derives `assert` statements
  from your goal, executes them against the result in the sandbox Volante already ships,
  and reports which passed — printing the check TEXT rather than a pass/fail badge,
  because a failing check is often the CHECK being wrong and only the line shows that.
  Three states, including *not enough evidence* when the goal states no expected result,
  which is the honest answer for a goal that cannot be checked and names the one thing
  the caller can do about it. Measured: 0 false positives and 0 false negatives across 8
  goals against a coarse defect, 5 of 6 caught against edit-shaped ones — so a clean
  report is evidence, not a guarantee, and that limit ships in the docstring and in
  `--help`. Off by default: it costs one extra model call.
  It reports and does not act, and both exclusions are measured. Gating on it is
  impossible (the failing fraction does not separate a wrong answer from a wrong check),
  repairing from it is harmful (0 improvements in 16 attempts, 3 regressions, one
  1.000 -> 0.000), and escalating on it collapses into always using the strong model
  while inheriting the strong model's own bad days.

### Fixed
- **The planner died on large goals.** Asked for ninety functions it enumerated one task
  per function, exhausted its own output budget mid-array, and the whole run failed with
  `incomplete_output` before a single worker started. `_MAX_PLAN_TASKS` existed and could
  not help — it validates the array the model never finished writing. The cap is stated
  in the prompt now, and a truncated plan is retried with an instruction naming the
  actual problem. Narrow by design: only `max_tokens` is retried, because a content
  filter is not a plan that was too long.
- **`--synthesis assemble` produced unusable output on multi-file goals** — it stripped
  every fence and concatenated prose into the module. Fences and their language tags are
  kept now, which separates the files.

### Changed
- **The eval reports its own statistical power.** Arms were already run inside the same
  loop iteration, so every iteration was a matched triple — and the pairing was being
  thrown away by averaging each arm before comparing. Differences are now computed pair
  by pair with a t interval, and every report prints the interval AND the smallest effect
  the run could have detected. Without that second number, "we found no difference" and
  "we could not have seen one" print identically. Added after three published numbers had
  to be corrected downward, all of them point estimates from designs too small to support
  them.
- **The README leads with what survived measurement.** Orchestration does not reliably
  beat a single strong model — the +0.289 at p<0.005 published in 0.5.0 did not
  reproduce, and on the goal built to give decomposition headroom a stronger model in the
  same family scores 0.958 alone. The front page now says so, with a link to the full
  artifact, and the tagline is a router that checks its own answers.


## [0.5.0] - 2026-07-31

A minor bump rather than a patch for one specific reason: synthesis now makes an extra
model call when the answer it produced is broken, so a bill can change without the
caller changing anything. Everything else is a fix.

### Fixed
- **The evaluation scorer was marking working solutions as 0.000, and it was not
  neutral between the arms.** `extract_python` closed a fenced block at the first
  ``` even when that fell inside a string literal — which is exactly what happens when
  a model embeds the requested README inside its own module. The extracted code ended
  in an unterminated string, failed to import, and every test case failed. Re-scoring
  six saved orchestration outputs moved the mean from 0.236 to 0.448. Because it
  punishes ONE self-contained block carrying code plus docs — the shape a synthesis
  pass emits — it hit orchestration far harder than baseline, and read as a capability
  difference. The closing fence is now CHOSEN: candidates are tried in order and the
  first that parses wins, falling back to the old behaviour when none does, so
  genuinely broken code is still graded broken and every previously published
  orchestration number is a lower bound rather than a wrong one.
- **A CLI-agent call could hang forever, and the streaming path could not be cancelled
  out of it.** `Process.wait()` resolves only once every pipe transport disconnects, so
  a descendant that starts its own session — a `claude -p` hook, an MCP helper launched
  with setsid — keeps it pending after the child is dead. Every post-kill path then sat
  in an unbounded await, and the cleanup meant to ENFORCE the deadline outlived it. On
  the streaming path the awaits sat inside the `except` handlers, so an outer
  cancellation escaped into the `finally` and `Runtime.call_timeout` could not recover
  the run; Ctrl-C did not either, and the provider's concurrency slot stayed held.
  Measured with a 0.5 s deadline: still pending at 10 s. The settle is now bounded
  everywhere and closes the transport on expiry, which is what actually releases the
  wait.
- **A timed-out sandbox run overran its own deadline by a fixed ~10 seconds.** Same
  root cause, in the code that runs model-authored programs — and model code may
  daemonise anything. `Sandbox(timeout_s=0.3)` returned at 10.31 s, every time: two
  unrelated 5 s waits back to back. Now ~1.3 s worst case, healthy path unchanged.
- **A blank completion killed the whole run instead of trying the next model.** The
  rule was enforced in three places with two policies: synthesis failed over, while the
  worker and the agentic loop failed the run outright, discarding every sibling
  artifact already paid for. A model that terminates normally with no text has not
  rejected the request — refusals and truncations never reach that branch, because
  `ensure_complete_response` catches them first. `EmptyOutputError` now carries the
  condition for all three sites and Runtime reroutes on it without retrying in place,
  since at temperature 0 the same model returns the same nothing.
- **The Web UI leaked a concurrency slot whenever the stream body raised**, serving 429
  to everyone with nothing running until restart. Both unwind paths now release,
  idempotently — neither subsumes the other.
- **`--synthesis assemble` produced an unusable answer on any goal that also asked for
  docs.** It stripped every fence and concatenated the bodies, so a README's prose
  landed in the middle of the Python: 6 runs of 6 scored 0.000. Fences and their
  language tags are kept now, which separates the files — the same shape `Synthesizer`
  is instructed to produce.
- **The no-key demo recorded invented cash in the usage ledger** — $0.000676 of spend
  written to `~/.volante/usage.jsonl` for a provider that makes no network calls. The
  demo model is priced at zero now, because it costs zero.

### Added
- **Synthesis verifies the model's own ```python claim and repairs it once.** Asked for
  a module plus tests plus a README, the model would put all three inside one python
  fence — as raw markdown after a `# README.md` comment, or inside a `"""` it never
  closed. That is the worst shape a failure can take for a caller who just wants
  working output: the answer looks complete and is a Python file with prose in it. A
  block the model TAGGED python must now parse; if it does not, one retry carries the
  syntax error back, and the first answer is kept if the retry is no better. Narrow by
  design — it verifies only what the provider asserted, exactly like
  `ensure_complete_response`, and never syntax-checks a non-Python answer.
- **`prefer=cheap` now governs decomposition DEPTH, not just model choice.** Measured,
  n=5: on `slugify`, where one model already scores 1.000, it cuts cost from 10.6x
  baseline to 4.7x for identical output; on `resolve`, the goal with headroom, it costs
  0.20 of score and saves nothing. Opt-in for a measured reason — three attempts at
  deciding automatically all failed. The planner's difficulty labels give `resolve` the
  same profile as goals baseline already aces; told it may abstain it never does; shown
  its own answer it replies OK on work scoring 0.417.
- `EmptyOutputError` is exported alongside `IncompleteOutputError`.
- A second eval suite (`--suite depth`) carrying goals with measured headroom, and
  `--synthesis` on the eval runner.

### Changed
- **The MCP server builds its verified runtime factory once instead of per tool call.**
  The factory runs a live plan-gate probe — on a subscription-only setup a real
  `claude -p` spawn, measured at 5.03 s and one interactive-quota unit — so rebuilding
  it added +33% wall time and +33% quota to every `volante_run`, re-verifying what the
  previous call had verified seconds earlier.
- **`prefer` is a published enum and an invalid value is now free.** It shipped as a
  bare string validated inside `Router.__init__`, one line after the awaited preflight,
  so a guess like `"fast"` cost a real CLI-agent call and ~5 s before being rejected.


### Fixed
- **A CLI-agent call could hang forever, and the streaming path could not be cancelled out of it.**
  `Process.wait()` resolves only once every pipe transport has disconnected. The child runs in its
  own session so `killpg` reaches its descendants, but a descendant that starts ITS OWN session
  escapes that group while still holding the inherited stdout/stderr — which is what a `claude -p`
  hook or an MCP helper launched with `setsid` does. The child died on SIGKILL, the pipes stayed
  open, and every post-kill path then sat in an unbounded `await proc.wait()`: the cleanup that
  exists to ENFORCE the deadline outlived it, so the configured 120 s provider timeout silently
  became "however long some detached helper decides to live". Measured with a 0.5 s runner timeout
  inside a 0.5 s outer deadline: the non-streaming path defeated its own timeout but was still
  recoverable by the caller's; the streaming path — the one `CliAgentProvider.stream` uses — blew
  both and was still pending at 10 s. There the awaits sat inside the `except` handlers, so an
  outer `wait_for`'s CancelledError escaped into the `finally`, which then awaited a stderr drain
  nobody had cancelled: `Runtime.call_timeout` could not recover the run, Ctrl-C did not unwind it,
  and the provider's concurrency slot stayed held, blocking every later task on that provider. The
  settle is now bounded everywhere, and on expiry the transport is closed — which is what actually
  releases the wait, since it drops our ends of the pipes no matter who inherited the write ends.
- **A timed-out sandbox run overran its own deadline by a fixed ~10 seconds.** Same root cause,
  in the code that runs model-authored programs — and model code is untrusted by construction, so
  daemonising a helper is one line of it. `Sandbox(timeout_s=0.3)` returned at 10.31 s, every time:
  two unrelated 5 s waits running back to back. A sandbox timeout is a budget the agentic loop
  plans around, and that dead time was charged against the caller's own deadline. Now ~1.3 s worst
  case, with the healthy path unchanged.
- **A blank completion killed the whole run instead of trying the next model.** The rule "blank
  output must not count as a result" was enforced in three places with two different policies:
  synthesis failed over, while the worker and the agentic loop failed the run outright. Measured:
  one call to the first candidate, no retry, no reroute, and the healthy candidate the router had
  deliberately ranked behind it was never tried — the user pays for the run and gets an error
  instead of an answer. A model that terminates normally with no text has not rejected the request
  (a refusal, a content filter or a truncation never reaches that branch — `ensure_complete_response`
  catches every non-terminal stop reason first); it is model-specific, and the same request usually
  succeeds elsewhere. All three sites now raise `EmptyOutputError`, which is exported, and Runtime
  reroutes on it without retrying in place — at temperature 0 the same model returns the same
  nothing and each attempt is billed. The trace says `invalid_output`, not `provider_unavailable`:
  the provider answered, it answered with nothing, and the outage reason would send an operator to
  look at their endpoint instead of at the model.
- **The Web UI leaked a concurrency slot whenever the stream body raised.** The slot was released
  only by the response's background task, which Starlette runs after the body COMPLETES, so a
  `runtime_factory` that could not build its providers skipped it. At the default
  `max_concurrent_runs=2` the UI then served 429 to everyone with nothing running, until restart.
  Both unwind paths now release, idempotently — neither subsumes the other.
- **The no-key demo recorded invented cash in the usage ledger.** One browser run with no API
  keys appended `"billed_usd": 0.000676, "cost_estimated": false` to `~/.volante/usage.jsonl` for
  a provider that makes no network calls — a ledger README documents as real cash spent and
  `volante --usage` totals. The demo model is priced at zero now, because it costs zero.

### Changed
- **The MCP server builds its verified runtime factory once, instead of on every tool call.**
  `make_verified_runtime_factory` runs a LIVE plan-gate probe, which on a subscription-only setup
  is a real `claude -p` spawn — measured at 5.03 s and one interactive-quota unit. Rebuilding it
  per `volante_run` added +33% wall time and +33% quota to every invocation, re-verifying what the
  previous call had verified seconds earlier. The engine was already written for reuse and this was
  the only long-lived surface ignoring it. Memoised per objective, behind a lock so two concurrent
  calls on a cold cache cannot both run the gate.
- **`prefer` is a published enum, and an invalid value is now free.** It shipped as a bare string
  with its legal values named nowhere the calling agent could see them, and was validated inside
  `Router.__init__` — one line after the awaited preflight — so a guess like `"fast"` cost a real
  CLI-agent call and ~5 s before being rejected. The tool schema now carries the enum, the
  docstring names all four objectives, and validation happens before anything is built.

### Added
- **A second synthesis strategy: assemble the artifacts instead of writing about them.**
  Every orchestration run funnels its workers' output through one synthesis call, and that call has
  to be bounded — so the final answer could never be larger than what a single model response could
  have produced anyway, which removes the only structural reason to decompose the work. That is the
  right shape when the answer is ABOUT the work. It is the wrong shape when the answer IS the work:
  a module, a test suite, a document in parts. `ArtifactAssembler` concatenates the workers'
  artifacts with no model call, so the total is bounded by the sum of the workers' budgets rather
  than by one of them. Choose it with `make_runtime_factory(..., synthesis="assemble")`.
  Deliberately explicit rather than inferred from the artifacts: guessing wrong would silently turn
  a report into a concatenation, and only the caller knows what the goal produces. It does not
  reconcile the parts — two workers defining the same name, or contradicting each other, is the
  planner's problem, and a goal whose parts must be reconciled wants the summarising strategy.
  `Runtime` is now typed against a `SynthesisStrategy` protocol, which is what it always actually
  required: it calls `synthesize` and probes the two setters with `getattr`.

### Changed
- **A synthesis budget that follows the work, instead of a flat 2048-token cap.** Every run funnels
  through one synthesis call, so that cap was also a ceiling on Volante's FINAL ANSWER: no matter
  how much the workers produced, or how large the configured model was, the answer could never
  exceed ~2048 tokens. Measured directly — a model with a 1M context and a 128k output cap was
  still asked for 2048. Assembling 60k characters of artifacts inside 8k characters is not a
  summary, it is a loss, and it put the one class of work orchestration has a structural reason to
  win — work larger than a single response — out of reach architecturally rather than merely
  unmeasured. The budget now scales with the artifacts it has to carry (2048 floor, 8192 ceiling),
  and the ceiling keeps the guard the flat cap existed for: at realistic generation rates 8192
  tokens still finishes well inside Runtime's 180 s synthesis deadline, where a model's own 64k or
  128k ceiling would not. Ordinary goals are unaffected; a short answer still gets 2048.

## [0.4.1] - 2026-07-30

Seven defects, none of them from a scanner: they came from pointing a fan-out of
readers at the two surfaces the 0.4.0 security pass never reached, and then
reproducing every claim before acting on it.

**Upgrade if you use `CODEX_ENABLED=1` or the Web UI.** Codex could discard an
answer it had already paid for, and could not fail over when its token expired.
The Web UI rejected the reverse-proxy deployment 0.4.0 itself recommended, and a
single page reload could take a run slot away until restart.

The third fix is smaller but sharper: Volante's calibration harness could not emit
the `null` its own consumer documents, so `reliability_score` was unreachable from
this project's own pipeline — a measurement bug in the evidence the router routes on.

### Fixed
- **The calibration harness could not emit the `null` its own consumer documents.**
  `volante.calibrate` reads `null` in a score list as "this run produced nothing usable" and counts
  it toward RELIABILITY instead of grading it — deliberately, because grading a crash 0.0 makes the
  reliability component a copy of the quality component. The harness that writes those files
  recorded every exception as `0.0`, and `score_for` discarded the `measured` flag that
  `_score_reference` computes for exactly this distinction. So `reliability_score` was structurally
  unreachable from this repo's own pipeline, and no model in the published profiles has one. The
  same conflation already cost this project once: a 120 s client timeout recorded as a model
  failing to analyse. Calibration now writes `null` for a run that raised or could not be graded,
  the console summary reports unmeasured runs separately instead of averaging them as zero, and a
  measured wrong answer is still a graded `0.0` — the boundary both directions.
- **The Web UI rejected the reverse-proxy deployment 0.4.0 had just blessed.** `require_same_origin`
  compared `scheme://host` verbatim, and behind a TLS-terminating proxy the browser sends
  `Origin: https://host` while the app is served over http — uvicorn only rewrites the scheme from
  `X-Forwarded-Proto` when the peer is in `forwarded_allow_ips` (default `127.0.0.1`). So every
  Docker, k8s or CDN deployment got `403 Cross-origin run creation is forbidden` on the exact
  configuration `VOLANTE_UI_TRUST_PROXY=1` was added to support. It compares HOSTS now, which is
  where the CSRF property came from; a different host is still refused.
- **One page reload could take a run slot away permanently.** `active += 1` ran in the handler and
  `active -= 1` in the SSE generator's `finally`. A client that disconnects before the first
  iteration leaves that generator merely ABANDONED, so its `finally` waits on CPython finalizing
  it — measurably, not theoretically: the same probe returned the slot with an explicit
  `gc.collect()` and never returned it without one. At the default `max_concurrent_runs=2` two
  reloads wedged the UI until restart. The slot is now released by the response's background task,
  which Starlette runs after its task group unwinds on the disconnect path too.
- **A single high byte in a header was a 500 instead of a 401.** `hmac.compare_digest` raises
  `TypeError` on a `str` holding a character above U+007F, and uvicorn decodes header bytes as
  latin-1 — so `Authorization: Bearer \xfc` escaped the guard as a traceback. Both guards compare
  bytes now, which keeps the comparison constant-time and makes every byte sequence a comparison
  rather than an exception.
- **Codex threw away answers it had already paid for.** `is_error` treated any standalone
  `{"type":"error"}` event as fatal. Captured live, codex emits a run of ten of them —
  `Reconnecting... N/5 (unexpected status 401 ...)` — WHILE RECOVERING, as it falls back from
  WebSockets to HTTPS, and then finishes the turn normally. Splicing one verbatim into an
  otherwise-normal successful run made `complete()` raise on an exit-0 run that had produced the
  right answer and spent real tokens. The terminal event decides now: `turn.failed` is a failure,
  `turn.completed` is not, and a mid-stream error followed by a completion is what it looks like.
- **Losing a Codex token mid-run killed every task instead of rerouting.** The auth capture matched
  none of the substrings `classify_error` looked for — the wire says `401 Unauthorized: Missing
  bearer`, never "codex login" — so an expired token produced a bare `codex exec failed (exit 1)`
  with every reroute flag false. The same condition on `claude_code` reroutes and the run survives.
  It now matches the phrasing the wire actually uses and carries the reroute lever its sibling
  adapter already used for this.
- **A failing Codex run reported only its exit code.** The real cause sits on stdout inside the
  `turn.failed` envelope and reached nobody — including the genuinely useful "The model is not
  supported when using Codex with a ChatGPT account". Errors now carry the message codex gave.
- The error path is no longer marked PROVISIONAL. It was guessed from a success-only capture and
  labelled as such since it was written; it is now pinned by two dated live captures, and the guess
  was wrong in the expensive direction.

## [0.4.0] - 2026-07-29

A security release, and the largest one so far: eight fixes under Security, all of
them from validating a scan's 33 unvalidated leads by hand and reproducing each
before touching anything. Twenty-two distinct defects were in there; seven of the
scan's claims turned out to be true but overstated and are recorded at their real
weight rather than fixed at the weight they were filed.

**Upgrade if you use any of these:** a subscription CLI provider (`claude -p` or
`codex exec`) leaked a process per cancelled call and could pass off a truncated
answer as a complete one; `~/.volante/usage.jsonl` was world-readable and holds
your goal text; the Web UI served its bearer token over plain HTTP beyond
loopback; `fetch_url`'s size cap and timeout each bounded less than they said.

**Three behaviour changes to read before upgrading**, all deliberate: `fetch_url`
now refuses an origin that compresses after being asked not to; a garbled CLI
response now fails its task instead of quietly becoming the answer; and
`CliAgentAdapter.argv()` gained a required argument (see Breaking).

Minor rather than patch because of that last one, and because `CODEX_ENABLED=1`
now carries a documented limitation it did not admit to before.

### Breaking
- **`CliAgentAdapter.argv()` takes a `scratch_dir` keyword.** The provider creates a directory
  that lives exactly as long as one spawn and passes it in, so an adapter with prompt text to hand
  over has somewhere private to put it instead of putting it in argv (see the goal-in-argv fix
  below). Both shipped adapters take it; `CodexAdapter` ignores it. A third-party adapter written
  against the old signature raises `TypeError` at the first call rather than failing quietly.

### Security
- **The user's goal travelled to `claude -p` as a command-line argument.** Projector puts the goal
  in the system message, and that message was handed to the CLI as an argv element — where
  `/proc/<pid>/cmdline` is world-readable by default on Linux and any process inspection can read
  it. Goal text is not a credential, but it is the user's business problem, and it was legible to
  anyone who could run `ps`. It now travels through a 0600 file in a scratch directory that exists
  only for the duration of the spawn, via `--system-prompt-file` / `--append-system-prompt-file`.
  (Those flags are undocumented in `claude --help`'s option list; they were verified to exist
  against CLI 2.1.220 before being relied on.)
- **`CODEX_ENABLED=1` quietly widened the file-access boundary, and SECURITY.md said otherwise.**
  `ClaudeCodeAdapter` strips its child's tools outright (`--tools ""`, `--disallowedTools LSP`).
  `codex exec` has no equivalent: `--sandbox read-only` selects, in the CLI's own words, the policy
  for "executing model-generated shell commands" — it stops writes, not reads, and the child
  inherits `HOME`/`CODEX_HOME` because OAuth needs them. So an injected prompt on that path can
  ask the underlying agent to read files outside `read_file`'s root — verified live against
  codex-cli 0.145.0 by driving this adapter's own argv at a file under `$HOME` and getting its
  contents back, and `-c sandbox_permissions=[]` does not narrow it either. There is no flag that
  closes it, so it is now stated instead of implied: a warning naming the gap at registration, the
  asymmetry documented on the adapter, and a SECURITY.md row that no longer claims a boundary this
  path does not have.
- **The Web UI accepted a remote bind and then served the bearer token over plain HTTP.**
  `_webui_settings` refused a non-loopback host without `VOLANTE_UI_AUTH_TOKEN` — and then `main`
  printed an `http://` URL and called `uvicorn.run` with no certificate. The browser sends that
  token in an `Authorization` header on every run creation and every usage read, so anyone on the
  path could lift it and replay it: submit paid runs, read the ledger. The token was the control,
  and it authenticated over a channel that had none. A non-loopback bind now also needs a
  transport: `VOLANTE_UI_TLS_CERT` + `VOLANTE_UI_TLS_KEY` to serve TLS directly, or
  `VOLANTE_UI_TRUST_PROXY=1` to state that a TLS-terminating proxy is in front. Terminating at a
  proxy is the normal deployment and stays supported — what is no longer possible is arriving
  there by accident. The startup line now prints the scheme actually being served.
- **A streaming CLI provider kept its own unbounded copy of the whole stream.** The runner caps the
  raw stdout copy at 16 MiB with `_BoundedCapture`, and then `CliAgentProvider.stream` appended
  every decoded line and every text delta to two lists with no ceiling at all — so the runner's
  bound bounded nothing. Measured against a real subprocess: 283 MiB retained and a 927 MiB peak
  inside a four-second window; the default CLI timeout is 120 seconds. Retention now stops at the
  same 16 MiB (two copies of one stream, one ceiling), live progress still reaches `on_text`
  untouched, and — because an answer with its middle removed is not an answer — a run that trips
  the bound reports `output_limit` and is refused by the completeness guard rather than returned
  as a quietly shortened success. Same probe now retains 14.7 MiB and peaks at 82 MiB.
- **`fetch_url`'s `timeout_s` was a per-operation budget, not a deadline.** httpx applies its
  timeout to each connect/read/write separately, and the body loop had no total budget, so an
  origin that answered just inside the read timeout could hold the call open for as long as it
  liked — 12.17 s measured for 40 bytes against `timeout_s=0.5`, and the same shape scales to days
  at the 100 KB default. Name resolution was worse: `getaddrinfo` was awaited before the client
  existed, outside every budget there was. Resolution, connect and the whole body now run under a
  single deadline. (Cancelling a stalled resolver does not stop its OS thread, but it does hand
  the deadline back to the caller, which is what `timeout_s` promises.)
- **`fetch_url`'s size cap bounded what it kept, not what it allocated.** The body was read
  through httpx's DECODED iterator and each already-materialized chunk was then sliced to
  `max_bytes`. gzip reaches about 1030:1 and httpx yields one decoded chunk per raw network read,
  so a single ~64 KB read expanded into a ~67 MB allocation against a 100 KB cap: measured on a
  real socket, a 194 KB response produced a 67,299,560-byte chunk and a 151 MB peak. Under
  `VOLANTE_SANDBOX=docker` this tool is the only egress a model has, which is exactly where an
  allowlisted or compromised origin would use it. The request now sends `Accept-Encoding: identity`
  and the body is read RAW, so no decoder sits between the socket and the cap — and because asking
  is not the same as being obeyed, a response carrying a content coding anyway is refused by name
  rather than decoded. Same bomb, 3.3 MB peak. **Behaviour change:** an origin that compresses
  after being asked not to now returns an error naming the coding instead of a page. Refusing that
  also means a future decoder — brotli or zstd, which expand far harder than gzip — cannot be
  enabled under this tool by merely installing a package.
- **The usage ledger stored goal text with process-default permissions.** Every completed CLI, MCP
  and Web UI run appends up to 240 characters of the goal, the models chosen and the spend to
  `~/.volante/usage.jsonl` — and `mkdir`/`open` take their mode from the umask, so the ordinary 022
  produced a 0644 file inside a 0755 directory. On any host whose home directory is traversable,
  which is the default on most Linux distributions, other local accounts could read what users had
  asked Volante to do. New ledgers are now created 0600 inside a 0700 directory. An existing one at
  the DEFAULT path is tightened on the next run — fixing only creation would have left every ledger
  written before this release exactly as exposed as it was, which is all of them. A path set through
  `VOLANTE_USAGE_LOG` is left alone: that is the user saying where this goes, there are real reasons
  to point it somewhere group-readable, and re-tightening it would fight them on every run.

- **0.3.2 guarded writing model code to the workspace; reading it back was still unguarded.**
  The escape that release fixed was not "a write follows a symlink", it was "the workspace is
  storage the model controls" — and the eval harness then read `solution.py` and `test_*.py`
  straight back out of that same bind mount with `exists()` / `is_file()` / `read_text()`, every
  one of which follows a link. Model code could name any host file the host user can read as its
  own solution and have the trusted evaluator pull the contents into the scored result and the
  reported artifacts, in the read direction, past the same `--network none` / `--read-only`
  container that never saw the write. A `read_model_file` helper now sits beside
  `write_model_code`: `O_NOFOLLOW` so a link is refused, `O_NONBLOCK` plus a regular-file check
  so a planted FIFO cannot block the evaluator forever with no timeout anywhere near the call,
  and a byte cap so an unbounded read on a model-chosen path is no longer a model-chosen
  allocation. Nine new tests cover the read side; the seven added in 0.3.2 only covered writes.

### Fixed
- **Two defects found by attacking the fixes above rather than re-reading them.** The CLI runner
  reaped its child on a timeout and on cancellation, and `_stream_lines` carried a
  belt-and-suspenders `finally` for anything else — but `_communicate_bounded` did not, so on the
  complete path a reader raising, an `on_line` callback raising or a line past the stream limit
  still left the process running. The reaper now sits on the function that SPAWNS, where the
  obligation is created, instead of on one of the two branches beneath it. And the new
  read-the-ledger-backwards walk held each block's leading fragment until a newline completed it,
  so a file with no line breaks at all — a corrupt ledger, or `VOLANTE_USAGE_LOG` pointed
  somewhere unintended — reassembled itself in memory and the bound stopped binding: 80 MB peak
  for a 40 MB file. Lines past 1 MiB are now abandoned (a real record is kept under `PIPE_BUF`),
  and the test asserts the cost tracks the cap rather than a fraction of the file, because a
  fraction still passes for a reader that scales.
- **Nothing bounded how much work one model reply could ask for.** `max_iters` counts provider
  turns, not tool operations, so a single response requesting hundreds of tool calls ran all of
  them — 500 measured, sequentially, each `read_file` free to read 100 KB while the loop waits.
  A plan was the same shape one level up: the planner prompt asks for a minimal DAG, and a prompt
  is not an enforceable bound, so an inflated array became that many scheduled coroutines and,
  on a card-billed candidate, that many paid calls. Both are now capped at 32. Over-cap tool calls
  are REFUSED rather than dropped — a provider that receives a `tool_use` with no matching
  `tool_result` rejects the next request outright — and an oversized plan is fed back through the
  planner's existing retry as a correction it can act on. Neither is the resource exhaustion the
  scan described (both were already bounded by the model's own `max_tokens`); both were budgets
  nobody had chosen.
- **The VS Code tasks passed the typed goal through a shell.** Both `Volante: Run goal` tasks were
  `"type": "shell"`, which builds a command *line*; VS Code quotes an argument only when it
  contains a space, a quote or a backslash, so a goal like `a;id` reached the developer's shell
  unquoted and the `;` was read as a command separator. Every task is now `"type": "process"`,
  which hands argv to the OS, and a contract test fails if a shell task ever interpolates an input
  again. Self-inflicted rather than remote — but the fix is one word.
- **`read_runs(limit=N)` read the entire ledger before counting to N.** `readlines()` materialized
  every line of an append-only file that grows for the life of an install: 300,000 runs / 93 MiB
  on disk cost 110 MiB of peak memory to return five records, and the Web UI does that
  synchronously on its event loop. It now walks backwards in 64 KiB blocks and stops as soon as it
  has the records asked for — the same probe now peaks below a megabyte and returns in
  milliseconds. Not the denial of service the scan called it (300,000 runs is years of use), but a
  limit that bounded nothing was still a limit in name only.
- **Docker sandbox termination could hang forever on the `docker kill` client.** `_terminate`
  awaited that auxiliary process with no deadline, immediately above a `proc.wait()` that was
  deliberately bounded so "the timeout really bites". An unresponsive daemon leaves the client
  sitting there, and the timeout, output-limit and cancellation paths all stopped at that await
  instead — the bounded wait below it was never reached, and cancelling from outside only
  re-entered the same call. It now gets a five-second deadline and is killed if it misses it, so
  `_terminate` goes on to kill the `docker run` client that is actually holding the sandbox open.
  The existing tests covered a fast kill client that succeeded and one that failed; neither
  covered one that simply does not answer.

- **One malformed tool call from a model killed the whole task.** `{"arguments": "[]"}` is valid
  JSON that is not an object, and the OpenAI-compatible adapter stored whatever `json.loads`
  returned in a field declared to hold a dict. The agentic loop passed it straight to the tool,
  where `args.get(...)` raised `AttributeError` — an exception type neither the worker nor
  Runtime's per-candidate handlers look for, so it fell through to the general guard: task failed,
  no correction turn for the model, and no attempt at another candidate that might have formatted
  the call properly. A non-object argument list is now a tool error naming what arrived, which is
  a correction the model can act on, and it does not satisfy a `required_tools` declaration.

- **A required tool that only ever failed counted as having been used.** `required_tools` is how a
  planner states that a task genuinely NEEDS a capability — read this file, fetch this page — and
  the agentic loop recorded the tool name the instant `run()` returned, without looking at what it
  returned. Built-in tools report a policy denial, a malformed argument or an I/O failure as an
  `error: ...` string rather than raising, precisely so one bad call cannot abort the loop; the
  enforcement check could not tell those from real output. A task requiring trusted file evidence
  whose every `read_file` call was refused for escaping the read root therefore completed as a
  success, with `tools_used=('read_file',)` next to an answer that claimed to have read the file.
  Invoked and satisfied are now tracked separately: `tools_used` still reports what the loop
  touched, and the requirement check asks whether the capability was actually obtained. The two
  failures also read differently now — "never invoked" is a prompting problem, "every call returned
  an error" is a configuration one, and one message for both threw away the only useful signal.

- **A subscription CLI could report a truncated answer as a complete one.** `ensure_complete_response`
  exists so token exhaustion, refusals and partial output are never persisted as an artifact merely
  because they contain some text — and every path into the CLI-agent providers walked past it, because
  four separate places hard-coded `end_turn`. A stream whose CLI exited 0 without its terminal envelope,
  stdout that `--output-format json` could not parse, a `result` envelope with no `subtype`, and a
  `codex exec` run with no `turn.completed` event were all labelled "finished". The most visible one was
  the cooperative early stop, which the Anthropic and OpenAI-compatible adapters already label
  `early_stop` — the same event meant "incomplete" on one provider and "complete" on another. All four
  now report what actually happened (`no_terminal_result`, `unparseable_output`, `unknown`,
  `no_turn_completed`, `early_stop`), so the shared guard rejects them. The deliberate trade: a garbled
  CLI response now fails its task instead of quietly becoming the answer.

- **A cancelled CLI-agent call left the `claude`/`codex` child running, and the provider's own
  timeout had not started.** Both runner paths wrote the whole prompt and awaited
  `stdin.drain()` BEFORE entering the region that installs the deadline and the `killpg`
  cleanup. `drain()` blocks as soon as the prompt exceeds the ~64 KB pipe buffer and the child
  has not begun reading — and canonical prompts run to hundreds of kilobytes under the
  configured context budgets, so this needs no oversized request. An outer Runtime timeout then
  cancelled a coroutine whose only `finally` removed the temp workdir: the child was neither
  killed nor reaped, one leaked process per cancellation. The feed is now a task inside the
  deadline, so `timeout` covers it and both the timeout and cancellation handlers kill the
  process group. Running it CONCURRENTLY with the stdout/stderr drains also closes the mirror
  deadlock, where a child filling its stdout pipe blocks forever because nothing drains it while
  the runner is still filling stdin — reproduced at 24 MB of child output, above the point where
  the stream reader pauses its transport. Six tests now cover the feed: none did before.

- **The 3x Opus price the 0.3.1 release was named for was still live on the Claude Code path.**
  `claude_code_model_info` valued plan consumption at $0.015/$0.075 per 1k, so a subscription user
  reading `credit_usd` saw three times the value they had actually consumed. Worse, a test asserted
  those exact numbers — it was enforcing the bug, not guarding against it. Both now read the
  published $5/$25 per MTok, and the test is bound to the same fact table the registry is checked
  against so the two cannot drift apart again.
- **Seven of the nine rows in the Anthropic fact table were guarded by nothing** — including the
  flagship a user is most likely to configure. A table built to stop stale numbers that checks two
  of its nine rows is a guard in name only. All nine are now pinned on all four fields, with a
  membership test so a new row cannot be added without an expectation, and a unit-sanity test that
  fails if anyone pastes a per-MTok figure into a per-1k field.
- **`.env.example` handed out pre-0.3.1 Kimi numbers** as copy-pasteable overrides. Since env
  overrides beat the code, following the example would have silently reinstated the values the
  release had just corrected.

### Added
- **An unpriced model is now reported as unpriced, not as free.** The generic OpenAI-compatible
  slot defaults its rates to zero because it cannot know what an arbitrary endpoint charges — so a
  user pointing it at OpenRouter, DeepSeek or Groq got a confident `billed_usd: $0.000000` sitting
  on top of a real bill. A card-billed model with no configured rate now raises a capability
  notice that travels with the result, naming the models and the env vars to set. Locally-run
  models are excluded by both provider and id prefix: Ollama's zero is the truth, because
  inference runs on the user's own hardware and there is no vendor rate to convert.

### Changed
- **The synthesis instruction no longer shares a turn with the artifacts it governs.** Artifacts
  are worker output, and a worker's text can have come from a fetched page, a read file or a tool
  result — so concatenating "combine these results" with that content into one user message gave
  an injected instruction the same standing as the real one. The instruction is now a system
  message and says explicitly that everything under `Artifacts:` is data to be summarized, not
  directives to be obeyed. Stated at its real weight: synthesis is offered no tools, so the worst
  case was always a corrupted final answer rather than an action, and a determined injection can
  still talk a model round. There is no unforgeable delimiter available at this layer.
- **SECURITY.md's eval-scorer guarantee said more than the design gives.** "A solution cannot fake
  a passing score" describes the RESULT CHANNEL, which really is nonce-authenticated and
  process-separated. It does not describe the benchmark: the same table says `score_code` is not a
  sandbox for hostile code, and a solution that reads `eval/tasks.py` out of the repository can
  hard-code the expected answers — verified by doing it. The row now separates the two claims. The
  Docker row gained the image-tag caveat for the same reason: `python:3.12-slim` is mutable, and
  "requires a trusted Docker daemon" quietly assumed a trusted image too.
- **The package's comments and docstrings are now English** — 100 of them across 21 files, proven
  comment-only by comparing normalised ASTs before and after. The Indonesian sat on exactly the
  surfaces an outside contributor reads first: the provider contract, the runtime, the cost ledger.
  The four user-visible Indonesian STRING LITERALS are translated too, in a separate change because
  they are behaviour rather than documentation: two `ProviderError` messages a user reads when
  Claude Code is not logged in or out of quota, and the two truncation markers that appear inside a
  model's own prompt and in tool output. Tests asserting on the old text were updated with them. No
  Indonesian string reaches a user of the shipped package now.
- **The README now opens with `pip install volante`.** The Quickstart was `git clone`, `pip install`
  appeared once and only for the MCP server, and every CLI example used `uv run` — so a user
  arriving from the PyPI badge had no documented route to a working CLI.
- **The MCP startup error tells the two failure modes apart.** A missing extra and an incompatible
  `mcp` both raise `ImportError`, and the old message assumed the first — sending users whose `mcp`
  was merely too new to reinstall the extra they already had, in a loop with no exit.
- **The benchmark's rank-swap claim is stated at the weight the data carries.** The `analyze` half
  of it is one goal, not nine; that is now said in the sentence that makes the claim rather than
  left for a reader to discover in the artifacts.

## [0.3.2] - 2026-07-29

Two blockers, both found by an audit that attacked the code instead of reading it.
Anyone on 0.3.1 should upgrade; anyone who ran agentic goals under the Docker
sandbox should assume the workspace could reach files outside it.

### Security
- **The Docker sandbox could be escaped to an arbitrary host file write.** Model
  code was written with `Path.write_text`, which follows symlinks, into a workspace
  that PERSISTS across agentic iterations — so one tool call could plant
  `_snippet.py` as a symlink and the next wrote model-authored bytes straight
  through it. The escape travels through the bind mount rather than the container,
  so `--network none`, `--cap-drop ALL`, `--read-only` and `--pids-limit` never saw
  it, and a purely relative link to `.git/hooks/pre-commit` needed no knowledge of
  host paths. SECURITY.md called that mode "real isolation"; it was not. Writes now
  go through `write_model_code`, which unlinks any planted link without following it
  and opens with `O_NOFOLLOW | O_EXCL` so a link reappearing in the race window is
  an error rather than a silent redirect. The subprocess sandbox had the identical
  bug and is fixed the same way. Not one of the 1027 tests that existed touched a
  symlink; seven now do.

### Fixed
- **Every published MCP install path was dead.** `mcp` 2.0.0 (2026-07-28) removed
  `mcp.server.fastmcp`, which `volante_mcp` imports, and the dependency was declared
  as an unbounded `mcp>=1.2` — so `uvx`, the MCPB bundle, the Claude Code plugin,
  Smithery and the MCP Registry record all resolved the newest release and died at
  startup, one day before this release. The failure was invisible locally and in CI
  because `uv.lock` pinned an older `mcp`. Now `mcp>=1.2,<2`.
- CI installs the `[mcp]` extra from **live PyPI, unlocked**, and imports what the
  server actually imports. The wheel smoke test never installed that extra and every
  other job resolved through the lockfile, which is precisely why a released version
  could ship a server that could not start.

## [0.3.1] - 2026-07-29

A correctness release. 0.3.0 reported Anthropic costs three times too high and
defaulted to a Moonshot model the vendor had already retired; anyone running that
version should upgrade.

### Fixed
- **Anthropic model metadata was a generation out of date, and it cost users money.** The seeded
  `anthropic/claude-opus-4-8` row — and the byte-identical env defaults on the live bootstrap path —
  carried 200k context, 8,192 output tokens and $0.015/$0.075 per 1k. The published figures are 1M
  context, 128k output and $5/$25 per MTok, i.e. $0.005/$0.025 per 1k. Every `billed_usd` reported
  for that model, on the CLI, in `--json`, in the MCP footer and in `~/.volante/usage.jsonl`, was
  therefore exactly **3x too high**; routing scored `context_headroom` and `output_capacity` against
  a fifth of the real window, and the agentic loop budgeted context the same way. The old row
  back-converts to $15/$75 per MTok — still Anthropic's published price for Opus 4.1 — so it was
  carried forward from an older generation rather than re-derived.
- **The seeded Moonshot model no longer exists.** The `kimi-k2` series was discontinued on
  2026-05-25 and all five wire ids sit in the vendor's deprecated table, so the bootstrap default
  `kimi-k2-0711-preview` would fail against the live API. Replaced with `kimi/kimi-k3`
  (1,048,576 context, 131,072 output, $3/MTok cache-miss input, $15/MTok output). The stored input
  price is the cache-MISS rate: this schema holds one input price, and assuming cache hits would
  understate cold traffic tenfold.
- **The Ollama context window was a number no Ollama has ever defaulted to.** 8,192 matched no
  release; Ollama has been VRAM-tiered since v0.15.5, with 4k as the bottom tier, and the
  OpenAI-compatible shim cannot raise it from the client. Now 4,096 with a 1,024 output cap, and
  labelled in-code as a deployment floor we chose — not a vendor fact. Over-claiming here failed
  silently, because Ollama drops the oldest messages to fit rather than raising.
- **`fetch_url` could be pointed at internal addresses.** It checked the scheme and a domain
  allowlist, then let httpx do the rest — so an allowlisted name resolving to 169.254.169.254
  reached the cloud metadata service. This matters more since the sandbox began blocking its own
  egress, which leaves this tool as the only remaining way out. Now: `trust_env=False` (an ambient
  `HTTP_PROXY`/`ALL_PROXY` otherwise routed the connection to an unvalidated proxy and made every
  address check dead code), ports restricted to 80/443, every resolved address validated with the
  request failing closed if any single one is non-public, and the connection pinned to the address
  that was actually checked — with the `Host` header and TLS SNI still bound to the original
  hostname, so certificate verification is unchanged.

### Changed
- **The README now publishes the benchmark instead of describing its format.** It previously
  printed a placeholder table and stated that no numbers were published, while five real result
  artifacts sat in the repo. It now carries the actual run — `VERDICT: BASELINE`, orchestration
  winning 1 goal of 9 at 7.3x the cost and 4.7x the latency — together with the limits that make
  it a narrow result rather than a settled one.
- **Tests now guard vendor facts, not relations.** Every numeric assertion about a model used to be
  a bound or a comparison (`context_window >= 100_000`, `kimi.cost < opus.cost`), which infinitely
  many wrong numbers satisfy — the suite stayed green through all of the above. Vendor facts are
  now pinned to exact values in a table carrying its sources, separated from project policy, with a
  unit-conversion test that fails on a per-MTok/per-1k slip and a coverage test that fails when a
  seeded model records no source.
- **`requires-python` is now `>=3.11.10`** (was `>=3.11`). The `ipaddress` `is_private`/`is_global`
  correctness fix (gh-113171) landed in 3.11.10, and the new address checks depend on it, so this
  floor is a security boundary rather than a packaging preference.
- **Anthropic defaults are per wire model, not per family.** `ANTHROPIC_MODELS` can register Opus
  and Haiku side by side, so one shared default over-claimed a 200k model's window by 5x — and
  over-claiming context fails silently. Facts are now keyed by exact wire name, with an unknown
  model falling back to a floor that is deliberately wrong in the safe direction on both axes:
  capability below every listed model, price above every listed model.

### Security
- Beyond the `fetch_url` hardening above, an adversarial review of that hardening found three more
  holes in it, all now closed: IPv6 site-local `fec0::/10` passed every arm of the address policy
  (CPython reports it `is_private=False` **and** `is_global=True`, and Windows still ships
  `fec0:0:0:ffff::1` as a default DNS server); pinning to the first resolved address discarded the
  failover that connecting by name used to provide, so one dead `AAAA` record broke every fetch to
  a domain; and `httpx.InvalidURL` is not an `httpx.HTTPError`, so a model-supplied URL containing
  a tab or newline escaped the tool uncaught and aborted the run.
- **Retired model ids no longer ship in the install surfaces.** `smithery.yaml` and
  `mcpb/manifest.json` each pinned `kimi-k2-0711-preview` as an always-set default, so correcting
  `bootstrap.py` alone left the dead id live in two install paths whose source a user never sees;
  `.env.example` and the README's copy-pasteable override block carried the old Anthropic numbers,
  which would have silently reverted the pricing fix through a documented, supported mechanism.
  A test now fails if any of those four surfaces mentions a retired id.
- The synthesizer's output budget is clamped the way the supervisor's already was. With the real
  128k output cap now in the registry, half of a 1M window no longer bounded it, so a synthesis
  could request 128k tokens on a non-streaming call and cross the client timeout — failing after
  the tokens were generated and billed.

## [0.3.0] - 2026-07-27

### Added
- **Whole-inventory, evidence-aware routing.** Every explicitly configured model across Anthropic,
  OpenAI-compatible slots, Moonshot, Ollama, Claude Code, and Codex is evaluated for each task.
  Hard capability constraints run before a deterministic, explainable score; optional strict
  `ModelQualityProfile` JSON adds task quality, reliability, confidence, and evidence provenance.
  `quality`, `local`, `cheap`, and `cash_protect_quota` now have distinct semantics.
- **Auditable model selection.** `RunResult` carries complete per-task decisions (eligible and
  rejected candidates, score components, selected and actually executed model, objective, caveats).
  CLI, MCP, and Web UI expose the route trace, structured failure details, and physical
  subscription-call count. `volante --list-models [--json]` reports the full offline inventory.
- **Repeatable provider inventories.** `ANTHROPIC_MODELS`, `MOONSHOT_MODELS`, `OLLAMA_MODELS`,
  `CLAUDE_CODE_MODELS`, and `CODEX_MODELS` register multiple models while preserving singular env
  compatibility; optional parallel `*_NAMES` provide canonical ids, and strict per-model override
  JSON supplies heterogeneous hard capabilities, limits, tiers, and prices.
- **Usage observability.** A `VOLANTE_LOG` level knob surfaces engine diagnostics on stderr (e.g. VS
  Code's MCP "Output" pane), silent by default. Every CLI, Web UI, and MCP run best-effort appends
  one JSON line (status, cash vs plan credit, subscription calls, duration, selected models,
  truncated goal) to a usage ledger (`~/.volante/usage.jsonl`, `VOLANTE_USAGE_LOG`-configurable, empty
  disables). `volante --usage [--json]` prints it, and the Web UI gains an authenticated `/usage`
  dashboard (summary tiles + recent-runs table) so goals delegated from an IDE via MCP stay
  auditable. Records are truncated under `PIPE_BUF` for atomic concurrent appends.
- **Evidence-weighted routing + `--calibrate`.** A scoring component that says the same thing
  about every eligible model now gets ZERO weight, with its share redistributed to the
  components that carry information, and the decision trace names what was dropped. Previously
  `task_fit` (45 of 100) and `reliability` (4) were flat constants whenever no quality profile
  was configured — 49% of a "predicted quality" score that could not rank anything, while
  reading as evidence. The weighting is decided once per routing call, so all candidates stay
  comparable, and rankings are unchanged (a constant shifts every score equally).
  `volante --calibrate measurements.json` turns scores you measured into a strict quality-profiles
  file: per-task-type means, a macro-averaged `overall_score` so an unbalanced sample cannot drive
  it, `confidence` taken from the weakest-sampled task type and capped below 1.0, and a
  `reliability_score` only when you actually recorded failed runs (`null`), so it cannot become a
  copy of the quality score. The output is round-tripped through Volante's own strict loader before
  success is reported. The optional strength vocabulary that also activates `task_fit` is now
  documented in the README and `.env.example`.
- **In-band capability disclosure.** `RunResult.capability_notice` states when a run lacked a
  capability — code execution withheld for want of a sandbox, or running unisolated — and the CLI,
  `--json`, the MCP result footer, and the Web UI all show it on success as well as failure. A
  degraded answer (code that was never actually executed) is no longer indistinguishable from a
  full-capability one for callers who never see this process's stderr, such as an IDE MCP client.
- **Estimated-cost disclosure.** `RunResult.cost_estimated` reports whether any usage in the run was
  inferred because a provider returned no token counts, and every surface that prints a dollar
  figure now says so: the CLI summary and `--json`, the MCP result footer, the Web UI result panel
  and `/usage` table, and each usage-ledger record. Amounts Volante inferred are no longer
  indistinguishable from provider-reported ones.
- **Runtime safety invariants.** Strict task/plan validation, safe per-task workspace containment,
  model-aware context budgets, structured planning/task/synthesis failures, phase deadlines,
  authoritative cost propagation, and one physical subscription-call gate across planning,
  retries, worker/agent turns, and synthesis.
- **MCPB bundle (Claude Desktop + Smithery).** A one-file [`mcpb/`](mcpb/) manifest packs into a
  `volante-<version>.mcpb` (attached to each release) — open it in Claude Desktop for a one-click
  install with a provider-config UI, or upload it as a local server at smithery.ai/new. It wraps
  `uvx --from "volante[mcp]==0.3.0" volante-mcp`, so it runs locally (subscription CLIs +
  API keys work). Built/validated with a pinned `@anthropic-ai/mcpb`.
- **Multi-client MCP docs + Smithery manifest.** A [`smithery.yaml`](smithery.yaml) (stdio +
  provider config schema) for listing on [smithery.ai](https://smithery.ai), plus a README section
  with exact config for OpenAI Codex CLI (`codex mcp add …`), Gemini CLI, Cursor, Windsurf, and
  Cline/Roo. (These clients integrate MCP servers via config, not a plugin marketplace.)
- **Published to Smithery + a narrow orchestrate skill.** Volante is published to
  [Smithery](https://smithery.ai/server/ribato/volante) (`ribato/volante`, via the MCPB bundle). The
  Claude Code plugin also gains a tightly-scoped `orchestrate` skill that auto-delegates to
  `volante_run` **only** for large, multi-part goals (not simple tasks), to avoid over-invocation.
- **Claude Code plugin.** The repo doubles as a plugin marketplace
  (`.claude-plugin/marketplace.json` + [`plugins/volante/`](plugins/volante/)): one command
  (`/plugin marketplace add ribato22/volante` then `/plugin install volante@volante`) wires the Volante
  MCP server and a `/volante:run <goal>` slash command into Claude Code. Validated with
  `claude plugin validate`.

### Changed
- **Renamed: Baton → Volante.** The PyPI distribution moves from `baton-orchestrator` to
  `volante`, the importable package and CLI from `baton` to `volante`, the MCP server from
  `baton-mcp` to `volante-mcp`, its tool from `baton_run` to `volante_run`, and every setting
  from `BATON_*` to `VOLANTE_*`. A *volante* is the deep-lying midfielder who steers the
  game — literally "steering wheel" in Brazilian Portuguese — reading the whole pitch and sending
  the ball where it does the most good, which is the job this router does for models.
  The old name collided with several unrelated orchestration projects and could never hold the
  plain `baton` name on PyPI, which is why installs said `baton-orchestrator` while imports said
  `baton`. Existing `BATON_*` environment settings are still honored, with a deprecation notice,
  and will be dropped in a later release. Releases up to `0.2.1` remain published under
  `baton-orchestrator`; nothing is republished under the old name.
- **Code execution is now secure by default and fails closed.** `run_python` previously ran
  model-generated code in an unisolated subprocess by default, reachable on every CLI, Web UI, and
  MCP run — with the caller's filesystem and network. Volante now auto-selects the container sandbox
  when a Docker daemon answers, and when none does it withholds `run_python` entirely (the planner
  is never told it can execute code) instead of downgrading silently. The weak sandbox became an
  informed opt-in, `VOLANTE_SANDBOX=subprocess`, which warns on every start, and an unrecognized
  `VOLANTE_SANDBOX` value is rejected rather than treated as "subprocess". **Breaking for hosts
  without Docker:** agentic code-execution tasks stop being planned until you install/start Docker
  or opt in explicitly.
- **Public alpha positioning and routing claims.** Volante is now presented as a transparent,
  user-owned model router and orchestration control plane: usable through its CLI, library, Web UI,
  and MCP server while still explicitly alpha. Documentation describes quality as an evidence-based
  prediction after hard-capability filtering—not an empirically universal winner—and records that
  representative cross-provider benchmarks and automatic profile calibration remain future work.
  The documented regression suite is reported conservatively as 800+ tests.

### Fixed
- **`Runtime` reuse now fails loudly instead of misreporting.** A `Runtime` runs exactly one goal —
  its planner is non-re-entrant and its cost meter, subscription counter, and route trace are all
  per-run — but a second or overlapping `aexecute` used to report the first run's accumulated cost
  as if it were the new run's, or surface as an obscure `planning_error`. It now raises immediately
  with an actionable message; build a fresh `Runtime` per goal (which is what the runtime factory
  already returns on every code path).
- **Provider and tool boundaries.** SDK-internal retries are disabled so Volante owns retry policy;
  CLI-agent child environments use an explicit allowlist and hardened non-interactive flags;
  CLI/sandbox output and `fetch_url`/`read_file` input are bounded while streaming rather than after
  unbounded buffering. Agentic plans declare required tools and cannot claim success without
  actually invoking them.
- **Output and availability integrity.** Planning, workers, agent turns, and synthesis reject empty
  or non-terminal/truncated provider responses. Model/deployment-specific availability failures
  and provider-wide authentication, endpoint, timeout, or exhausted-transient failures reroute to
  the next ranked candidate and remain visible in the decision trace. Planning and synthesis now
  have bounded cross-provider phase fallbacks; malformed semantic requests still fail fast.
- **Web UI trust boundary.** Prompts move from query strings to bounded authenticated POST requests
  exchanged for opaque one-use SSE ids, with origin/host checks, concurrent-run limits, TTLs, and
  security headers. Non-loopback binding requires an access token.
- **Distribution configuration parity.** MCPB, Smithery, and the official MCP Registry manifest
  now use the engine's `OPENAI_COMPAT_KEY` contract, expose the required companion model id, mark
  secrets correctly, emit subscription toggles as exact `1`/`0`, and keep package/plugin/manifest
  versions in lockstep through automated contract tests.
- **Shared subscription planner gate.** CLI, MCP, Web UI, and the public async runtime-factory
  path now enforce the same live parse-plan check for subscription-only planners.
- **Release supply chain.** Releases now test/lint/type-check first, build and validate Python +
  MCPB artifacts, publish a GitHub Release, and then update the MCP Registry. The registry
  publisher is version/checksum pinned instead of executing an unverified `latest` download.

## [0.2.1] - 2026-07-24

### Added
- **Listed in the official MCP Registry.** Adds a validated [`server.json`](server.json) and a
  GitHub Actions workflow (`publish-mcp.yml`) that publishes it to
  `registry.modelcontextprotocol.io` via OIDC on each release, plus the required PyPI
  ownership marker (`mcp-name: io.github.ribato22/baton`) in the README. Clients can install
  Baton clone-free with `uvx --from "baton-orchestrator[mcp]" baton-mcp`.

## [0.2.0] - 2026-07-24

### Added
- **Installable MCP server.** `baton_mcp` now ships in the wheel with a `baton-mcp` console
  script, so an IDE AI agent can run it clone-free via
  `uvx --from "baton-orchestrator[mcp]" baton-mcp` (or `pip install "baton-orchestrator[mcp]"`
  then `baton-mcp`); `python -m baton_mcp` still works. Previously it ran only from a source
  checkout. Invoked without the `mcp` extra, `baton-mcp` now exits with an install hint instead
  of a traceback.
- **`quality` routing objective (now the default).** The router ranks eligible models by predicted
  fit from configured metadata (tier, required strengths, and tool support; ties broken toward the
  cash-free subscription option, then id). It is the objective wired into the CLI, Web UI, MCP
  server, and `make_runtime_factory` by default. `Router`/`route_ranked` now genuinely branch on
  `prefer` (previously only `cash_protect_quota` was implemented).
- **Python 3.11 support**: lowered `requires-python` to `>=3.11` (verified — the full
  test suite passes on 3.11), added the 3.11 trove classifier and a 3.11 CI matrix leg;
  ruff/mypy targets lowered to `py311`/`3.11` accordingly.
- Quickstart now has a zero-API-key one-liner (`uv run python examples/fake_provider.py`)
  so a newcomer sees the engine orchestrate end-to-end before configuring any provider.

### Changed
- **Default routing objective is now `quality`** (was `cash_protect_quota`). By default Baton now
  favors the highest predicted fit among hard-capability-eligible models rather than right-sizing to
  the cheapest adequate one, so it may use higher-tier/subscription-billed models more often (and
  consume more interactive quota). Pass `--prefer cash_protect_quota` (CLI) or
  `prefer="cash_protect_quota"` to restore the previous quota-protecting behavior. Docs reframed
  accordingly (routing headline, diagram, tables, MCP tool, subscription note).
- Bumped all GitHub Actions to their Node-24 releases (checkout v5, setup-uv v7,
  upload-artifact v7, download-artifact v8) to clear the Node-20 deprecation warning —
  still fully commit-SHA-pinned.
- Parameterized the public `dict` annotations in `baton.types` (`ToolUseBlock.input`,
  `ToolSpec.input_schema` -> `dict[str, Any]`) to better honor the shipped `py.typed`.

### Security
- Enabled GitHub secret scanning and push protection on the repository.

## [0.1.0] - 2026-07-23

### Added
- Supervisor + routing engine: goal → validated task DAG → per-task model routing (by strengths and
  tool support) → scoped, budget-capped projection → wave execution (async fan-out, fail-fast) →
  synthesis, with a `CostMeter` (per-model usage/cost, estimated-flag propagation).
- Provider adapters: `AnthropicProvider` and a tool-capable `OpenAICompatProvider`, plus one or more
  generic OpenAI-compatible slots (`OPENAI_COMPAT_*`, then `OPENAI_COMPAT_2_*`, `OPENAI_COMPAT_3_*`,
  …) for any endpoints (Gemini / Groq / OpenRouter / DeepSeek / Ollama) at once — each with its own
  model_id, pricing, and context window, enabling genuine cross-provider orchestration.
- Hybrid execution: one-shot workers and an agentic model↔tool loop (`run_python` sandbox,
  host-mediated `fetch_url` / `read_file`).
- Isolation: subprocess `Sandbox` (process-group kill, `RLIMIT_CPU`, scrubbed env) and an opt-in
  `DockerSandbox` (`--network none`, read-only root, cgroup limits).
- Streaming across supervisor / workers / synthesizer, with per-task labelled parallel-worker
  streaming and cooperative early-stop.
- Evaluation: 5 composite goals, a 3-arm comparison (baseline / orchestration / agentic-single), and
  a forgery-resistant scorer using process + filesystem separation with a nonce-authenticated RPC.
- **IDE / MCP integration.** A Model Context Protocol server (`baton_mcp/`, optional `mcp` extra;
  run `uv run --extra mcp python -m baton_mcp`) exposes one tool, `baton_run(goal, prefer?)`, so an AI
  assistant inside an editor (Claude Code, Cursor, VS Code agent mode, Windsurf) can delegate a whole
  goal to Baton and get the synthesized answer + cash/plan-credit footer back. Ships shared
  VSCode config (`.vscode/tasks.json` one-keystroke Run-goal / Web-UI / MCP / test / lint tasks,
  `.vscode/extensions.json`) and a README "In your IDE (VSCode) & MCP" section. Like `webui/`, the
  server is source-checkout-only (not in the wheel), so no broken console-script ships.
- Cost model: `ModelInfo.tier`/`billing` (`card` | `plan_credit` | `plan_included`), `Task.difficulty`,
  and a two-ledger `CostMeter` (`costs_usd()` splits `billed_usd` vs `credit_usd`; `RunResult` surfaces
  both). All defaulted/inert today (every seed is `billing="card"`) — groundwork for subscription
  providers.
- Difficulty- and billing-aware routing (`Router.route_ranked`, objective `cash_protect_quota`):
  subscription-billed models are used only for `hard` tasks; non-hard work stays on `card`/local
  providers to protect subscription quota, logging when a subscription fallback is unavoidable.
- Quota-exhausted reroute: a `ProviderError.quota_exhausted` flag + a 429 quota-vs-transient classifier
  route a run to the next candidate (with mandatory per-candidate re-projection) instead of backing off,
  across both the one-shot and agentic paths; a per-run `BATON_MAX_SUBSCRIPTION_CALLS` cap (default 4)
  bounds subscription dispatches.
- Opt-in subscription CLI-agent providers wired into
  `build_providers_from_env(include_subscription=True)`: Claude Code (`claude -p`) and Codex
  (`codex exec`) register only when `CLAUDE_CODE_ENABLED=1` / `CODEX_ENABLED=1` **and** the CLI is
  confirmed available — Claude Code via a PATH check, Codex via `codex_detected()` (a real
  `codex login status` probe, so a `codex` binary on PATH but not logged in is correctly NOT
  registered). They are `billing="plan_included"` (they draw your interactive subscription
  quota) and print an honesty warning on registration. The registered `ModelInfo` for both legs
  comes from the existing seed helpers (`claude_code_model_info()` / `build_codex_model()`), so
  the id follows the configured wire model (e.g. `CLAUDE_CODE_MODEL=sonnet` → `claude-code/sonnet`;
  unset `CODEX_MODEL` → `codex/default`) instead of a hardcoded id.
- Local-first wiring: Supervisor/Synthesizer default to a temperature-controllable (card-billed
  API/Ollama/free-tier) model even when routing prefers subscription, so planning stays
  deterministic (`claude -p` ignores temperature); `verify_claude_plan_gate` promotes `claude -p`
  to planner only when it emits a plan that passes the supervisor's own parser.
- Eval fence: `build_providers_from_env()` defaults to `include_subscription=False`, so the eval
  never consumes interactive subscription quota.
- `make_runtime_factory` gains a keyword-only `prefer` (default `"cash_protect_quota"`, matching
  `Router`'s own default — genuine back-compat) and now forwards it to
  `Router(registry, prefer=prefer)` instead of always defaulting the router's objective.
- The `baton` one-command CLI (`[project.scripts] baton = baton.cli:main`): streams the plan / labelled
  per-task worker output / synthesis live, then prints a `billed_usd` vs `credit_usd` +
  `subscription_models` summary. Flags: `--prefer/--provider/--model/--json/--no-stream` and
  `--version`. Exit codes `0` success / `1` run failure / `2` config error / `130` Ctrl-C (prints
  partial output, never a traceback), plus clean broken-pipe handling (e.g. `baton goal | head`).
- `Router.route_ranked` right-sizes the tier tiebreak among cash-tied models (lowest adequate tier
  first), so same-cost subscription providers distribute work across providers instead of always
  picking one.
- Supervisor bounded self-correcting plan retry (up to 3 attempts) that feeds the actual rejection
  error back to the planner, for CLI-agent planners that answer the goal instead of emitting the
  plan JSON.
- Web UI redesign: a Plan -> Workers -> Synthesis -> Result **phase-progress stepper** with honest
  per-phase `pending`/`active`/`done`/`failed` states (driven by new lightweight `stage` boundary
  events from `webui/runner.py`), replacing the single "running" badge that used to sit on the
  Result the whole run. The result now shows a two-ledger `cash` vs `plan credit` breakdown plus
  duration (the runner forwards `billed_usd`/`credit_usd`). Refreshed to a professional dark theme
  (system sans for chrome, mono for streamed code/output), accessible (aria-live log regions,
  visible focus rings, `prefers-reduced-motion`) and responsive — still one self-contained HTML
  document with no build step or external assets, and every dynamic value inserted via
  `textContent`/DOM nodes only (XSS-safe).

### Fixed
- Workers and the synthesizer now answer in the **same language as the goal** (an English goal no
  longer comes back in another language): the projector's worker system prompt and the synthesizer
  prompt both instruct the model to match the goal's language.
- `Worker.run_one_shot` now forwards `resp.cost_usd` into `CostMeter.add(..., cost_usd=...)`, so a
  subscription CLI-agent provider's authoritative call cost reaches the credit ledger
  (`costs_usd()`'s `credit_usd`) instead of being silently dropped.
- Codex gating now calls `codex_detected()` (`codex login status` exit 0) instead of a bare PATH
  lookup; a `codex` binary present-but-not-logged-in no longer registers a live-looking, ~$0-cash
  provider that the router would otherwise rank first for every `hard` task before failing over.
- `CodexAdapter.argv` no longer emits `--config model=` with an empty value when `CODEX_MODEL` is
  unset (which broke a real `codex exec` spawn); the pair is omitted entirely so codex falls back
  to the user's own configured default model, matching the README's documented behavior.
- Bootstrap no longer inlines duplicate `ModelInfo` definitions for the Claude Code / Codex
  subscription seeds (they had already drifted from `claude_code_model_info()` /
  `build_codex_model()` — e.g. missing the `long_context` strength, a different default
  `context_window`); both legs now build their registered `ModelInfo` from those single-source
  helpers.
- `claude -p` streaming requires `--verbose` with `--output-format stream-json` (added; the CLI
  otherwise refuses the spawn); `ClaudeCodeAdapter.argv` also passes `--disallowedTools LSP`
  (belt-and-suspenders on top of `--tools ""`) and `child_env` scrubs `ANTHROPIC_API_KEY`
  (guarantees the call bills the subscription, never the metered API key). The `CodexAdapter`'s
  JSONL wire shape was corrected to the live format: agent text lives in
  `item.completed`/`agent_message`, usage lives on the terminal `turn.completed` event, and there is
  no `total_cost_usd` anywhere on the real wire.

### Changed
- ClaudeCode default `CLAUDE_CODE_SYSTEM_PROMPT_MODE` is now `replace` (was `append`) — live-verified
  that `append` makes `claude -p` answer the goal instead of planning.
- **Routing may cost more for multi-provider setups.** The new difficulty→tier filter means a default
  (`medium`) task no longer routes to a very weak/cheap model when a stronger tier-adequate one exists.
  Example: with Opus (tier 4) + Kimi (tier 3) + a local tier-1 model configured, a `medium` task now
  routes to Kimi instead of the tier-1 model. Single-provider and local-only setups are unaffected
  (best-effort fallback preserves prior behavior).

### Security
- Hardened the GitHub Actions workflows before first publish: top-level least-privilege
  `permissions: contents: read` on CI and Release (the publish job alone opts into `id-token: write`),
  every `uses:` pinned to a full commit SHA (incl. the OIDC-privileged `pypa/gh-action-pypi-publish`),
  and a release-time guard that fails if the pushed `vX.Y.Z` tag doesn't match the built wheel version
  (prevents an immutable, mislabeled artifact from reaching PyPI).
- The Code of Conduct now routes reports to a **private** channel (maintainer email / private GitHub
  Security Advisory) instead of the public issue tracker, and is linked from CONTRIBUTING and the README.

[Unreleased]: https://github.com/ribato22/volante/compare/v0.4.1...HEAD
[0.4.1]: https://github.com/ribato22/volante/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/ribato22/volante/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/ribato22/volante/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/ribato22/volante/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/ribato22/volante/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/ribato22/volante/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ribato22/volante/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ribato22/volante/releases/tag/v0.1.0
