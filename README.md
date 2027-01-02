<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ribato22/volante/main/docs/images/logo-dark.svg">
  <img alt="Volante" src="https://raw.githubusercontent.com/ribato22/volante/main/docs/images/logo-light.svg" height="56">
</picture>

### One command for all the AI models you have.

Volante picks one of them for each goal and can tell you why it picked that one.<br>
If that model is down or out of quota, the next one answers.

[![CI](https://img.shields.io/github/actions/workflow/status/ribato22/volante/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/ribato22/volante/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/volante?style=flat-square&label=PyPI&color=6d28d9)](https://pypi.org/project/volante/)
[![Python 3.11.10+](https://img.shields.io/badge/Python-3.11.10%2B-6d28d9?style=flat-square)](https://pypi.org/project/volante/)
[![License: MIT](https://img.shields.io/badge/License-MIT-6d28d9?style=flat-square)](https://github.com/ribato22/volante/blob/main/LICENSE)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-listed-6d28d9?style=flat-square)](https://registry.modelcontextprotocol.io)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ribato22/volante/main/docs/images/steering-dark.svg">
  <img alt="Your goal goes to your Claude plan, which is out of quota. Volante turns to the next model, your ChatGPT plan, and that one answers. An API key and Ollama are next in line." src="https://raw.githubusercontent.com/ribato22/volante/main/docs/images/steering-light.svg" width="600">
</picture>

</div>

## What you get

- Your own models in one place: a Claude or ChatGPT plan, API keys, or Ollama on your computer.
- The reason for every choice: `--json` lists each model with its score, or why it was ruled out.
- A check on Python code: `--verify` turns your goal into checks and runs the answer against them.
- The cost of every answer, with cash and plan credit counted apart.
- No account and no server in between: your goal goes straight to the models you set up.
- The same tool in a terminal, in Claude Code and other MCP clients, and from Python.

## Get started

You need [uv](https://docs.astral.sh/uv/), which installs Volante together with a Python that suits
it. The second line connects Claude Code (in PowerShell: `$env:CLAUDE_CODE_ENABLED = "1"`). The third
sends a goal, which is anything you would ask a model.

```bash
uv tool install --python 3.12 "volante[mcp]"
export CLAUDE_CODE_ENABLED=1    # use the Claude Code that you are logged in to
volante "Write a Python function that removes duplicates from a list and keeps the order"
```

Below the answer you see which model gave it and what it cost. `billed_usd` is the cash you spent,
and `credit_usd` the value of what your Claude plan covered. Codex reports no cost, so a ChatGPT
plan counts as 0. In [this run](https://github.com/ribato22/volante/blob/main/docs/example-runs.md#when-the-first-model-is-down),
the first choice was down and a model in Ollama answered:

```text
route: selected=openai-compat/paid-model executed=ollama/qwen2.5-coder:7b objective=quality score=86.27
```

## Connect your models

Set these environment variables for every model you have. With only one, there is nothing to choose.

| You have | Set |
|---|---|
| Claude Code, logged in | `CLAUDE_CODE_ENABLED=1` |
| Codex CLI, logged in | `CODEX_ENABLED=1` and `CODEX_TIER=3` (from 1 for a small model to 4 for the strongest) |
| Ollama | `OLLAMA_BASE_URL=http://localhost:11434/v1` and `OLLAMA_MODEL`, such as `qwen2.5-coder:7b` |
| An Anthropic API key | `ANTHROPIC_API_KEY` |
| A Kimi API key | `MOONSHOT_API_KEY` |
| A key for OpenAI, Gemini, Groq, OpenRouter, DeepSeek, GLM or another OpenAI-compatible API | `OPENAI_COMPAT_BASE_URL` (OpenAI's is `https://api.openai.com/v1`), `OPENAI_COMPAT_MODEL` and `OPENAI_COMPAT_KEY` |

If the API in the last row costs money, also set `OPENAI_COMPAT_COST_IN` and
`OPENAI_COMPAT_COST_OUT`, in dollars per 1,000 tokens. Without them, Volante counts it as free.
[`.env.example`](https://github.com/ribato22/volante/blob/main/.env.example) has more settings, also
for a second API. Volante does not load a `.env` file itself.

> [!IMPORTANT]
> With a plan, Volante starts the `claude` or `codex` that you logged in to, and never sees the
> login. Such a run uses up the same limits as your normal sessions. Keep it to your own work:
> [Anthropic's terms](https://code.claude.com/docs/en/legal-and-compliance) do not let you serve
> other people through your plan.

## How a model is picked

1. Models that cannot take the goal are left out, for example because it is too long for them.
2. The others are ranked by tier, limits, declared strengths and your own measurements, if any.
3. The first one answers, in one call. If it is down, out of quota, too slow or cut off, the next one
   gets the goal. That can be an API that costs money.
4. When Python in the answer does not parse, the same model sees the faulty line and tries once more.

## Everyday commands

```bash
volante --verify "goal"         # check the Python in the answer, for one more call
volante --prefer cheap "goal"   # the cheapest model first; also: local, cash_protect_quota
volante --model ID "goal"       # ask only this model
volante --json "goal"           # the answer, every model's score and the reasons
volante --orchestrate "goal"    # split the goal into tasks for several models
volante --list-models           # what Volante found, without calling a model
volante --usage                 # your past runs and what they cost
```

`--orchestrate` costs several times as much as one call. Models on an Anthropic or Kimi API key then
also get Volante's own tools: running code in Docker, and reading files or fetching pages where you
allow it. `--prefer cash_protect_quota` spends API money before the quota of your plan.

## In Claude Code and other MCP clients

The Claude Code plugin adds the command `/volante:run`. Install Volante as above before you add it:
the download is about 50 MB, and Claude Code gives a server only 30 seconds to start.

```text
/plugin marketplace add ribato22/volante
/plugin install volante@volante
```

Set the variables for your models before you start Claude Code. Other clients start Volante with the
command below, and most have an `env` field for the variables. The full documentation has
[the settings for Cursor, VS Code, Codex, Gemini CLI and Claude Desktop](https://github.com/ribato22/volante/blob/main/docs/engine.md#in-your-ide-vscode--mcp).

```bash
uvx --python 3.12 --from "volante[mcp]==0.12.2" volante-mcp
```

## Check an answer

With `--verify`, a model turns the rules and examples in your goal into checks, and Volante runs the
Python in the answer against them in Docker. That takes one more call. If you have an API key or
Ollama, it goes there. This is a real run with `qwen2.5-coder:7b`, a small free model:

```console
$ volante --verify "Write human_size(n) in Python: human_size(0) is '0 B', human_size(1023) is
'1023 B', human_size(1536) is '1.5 KB', human_size(1048576) is '1.0 MB'."
...
print(human_size(1023))    # Output: '1023 B'
...
checks: 3/4 derived checks passed
  ✗ assert human_size(1023) == '1023 B'   AssertionError:
```

The model's comment promises `'1023 B'`, but its code returns `'1023.0 B'`. In
[six such runs](https://github.com/ribato22/volante/blob/main/docs/example-runs.md) with 0.12.0, the
checks showed two of the three wrong answers. They also flagged two right ones, because the model got
those checks wrong. That is rarer since 0.12.1, but read a failed check before you act on it.

## What was measured

| Question | Result so far |
|---|---|
| Does splitting a goal into tasks beat one call? | Not shown. In [January 2027](https://github.com/ribato22/volante/blob/main/eval/artifacts/2027-01/README.md), GLM-5.3-Flash solved 18 of 19 coding goals in one call and all 19 with `--orchestrate`, at 5.5 times the cost. In 72 paired runs of 2026, splitting scored lower, at 8.8 times the cost. Both differences are within the noise, so one call is the default. |
| Does the price tell you which model to ask? | No. In 2026, gpt-4o-mini was ahead of gpt-4o on nine easier goals, at a seventeenth of the price. On one hard goal it was far behind: it scored 0.497 out of 1, and gpt-4o 0.958. |
| Does Volante's choice beat always asking your best model? | Not shown. With three models and 12 goals, the best pick for each kind of task gained 0.018 out of 1. Nearly all of that came from one goal, and the pick was made with the scores already known. |
| Does `--verify` find mistakes in Python? | It found all 8 crude mistakes that were put into answers on purpose, and 5 of 6 that looked like a real edit. It flagged none of 8 right answers. Small local models write worse checks: four of them flagged 132 of 359 right answers. |

None of these goals was larger than a few files. All numbers, with their corrections, are in
[eval/artifacts](https://github.com/ribato22/volante/blob/main/eval/artifacts/README.md).

## When to use something else

- You have one model. Ask it directly.
- You want an agent that edits your files. Use Claude Code, Codex or Cursor. Volante gives you text.
- You run a service for other people. [LiteLLM](https://docs.litellm.ai/) and
  [OpenRouter](https://openrouter.ai/) are made for that.
- You need an interface that stays the same. Volante is alpha.

## Safety

- Code that a model wrote runs in Docker, without network and without your files. If Docker is not
  running, Volante does not run the code at all, unless you allow that yourself on Linux or macOS.
- Codex runs commands of its own and can read every file that you can read. Volante starts Claude
  Code with its tools switched off.
- The provider of the model receives your goal as you typed it. Leave out passwords and keys.
- [SECURITY.md](https://github.com/ribato22/volante/blob/main/SECURITY.md) has the details and tells you how to report a problem.

## From Python

Run `pip install volante` in an environment with Python 3.11.10 or newer.

```python
import asyncio
import volante

# include_subscription: also use your Claude or ChatGPT plan
registry, providers, model_id = volante.build_providers_from_env(include_subscription=True)
new_run = volante.make_direct_runtime_factory(registry, providers, model_id)
result = asyncio.run(new_run().aanswer("your goal"))
print(result.final, result.status, result.billed_usd)
```

## More

- [The full documentation](https://github.com/ribato22/volante/blob/main/docs/engine.md): every option, the Web UI, the library, the design and all measurements
- [What the benchmarks taught this project](https://github.com/ribato22/volante/blob/main/docs/benchmark-story.md)
- [Changelog](https://github.com/ribato22/volante/blob/main/CHANGELOG.md), [how to contribute](https://github.com/ribato22/volante/blob/main/CONTRIBUTING.md), and [questions and bugs](https://github.com/ribato22/volante/issues)

A *volante* is a steering wheel in Spanish, Portuguese and Italian. In football, it is the midfielder
who reads the whole pitch and passes to whoever can do the most with the ball.

[MIT](https://github.com/ribato22/volante/blob/main/LICENSE) © 2026 ribato

<!-- MCP registry ownership marker (proves this PyPI package maps to the server name). -->
<!-- mcp-name: io.github.ribato22/volante -->
