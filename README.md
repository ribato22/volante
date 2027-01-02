# Volante

[![CI](https://github.com/ribato22/volante/actions/workflows/ci.yml/badge.svg)](https://github.com/ribato22/volante/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/volante.svg)](https://pypi.org/project/volante/)
[![Python 3.11.10+](https://img.shields.io/badge/python-3.11.10%2B-blue.svg)](https://pypi.org/project/volante/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/ribato22/volante/blob/main/LICENSE)
[![MCP Registry](https://img.shields.io/badge/MCP%20Registry-listed-8b5cf6.svg)](https://registry.modelcontextprotocol.io)

**One command for all the AI models you have.** Volante picks one of them for each goal, sends the
goal there, and can tell you why it picked that one. If that model is down or out of quota, the next
one answers. On request, Volante also runs the answer against checks taken from your goal.

You can use it in a terminal, in Claude Code and other MCP clients, and from Python. The models are
your own: a Claude or ChatGPT plan, API keys, or Ollama on your computer. Volante has no account and
no server of its own, so your goal goes straight to the models you set up.

## Install

[uv](https://docs.astral.sh/uv/) installs Volante together with a Python that suits it:

```bash
uv tool install --python 3.12 "volante[mcp]"
```

`pip install volante` works in an environment with Python 3.11.10 or newer. On an older one, pip stops
with `No matching distribution found for volante`.

For Claude Code there is also a plugin. It adds the command `/volante:run`. Run the uv command above
first: the download is about 50 MB, and Claude Code gives a server only 30 seconds to start.

```text
/plugin marketplace add ribato22/volante
/plugin install volante@volante
```

Other MCP clients start Volante with the command below. The full documentation has
[the settings for Cursor, VS Code, Codex, Gemini CLI and Claude Desktop](https://github.com/ribato22/volante/blob/main/docs/engine.md#in-your-ide-vscode--mcp).

```bash
uvx --python 3.12 --from "volante[mcp]==0.12.1" volante-mcp
```

## Connect your models

Volante reads environment variables. Set them for every model you have: with only one, there is
nothing to choose.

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

In PowerShell, write `$env:CLAUDE_CODE_ENABLED = "1"`. For the plugin, set them before you start
Claude Code. Most other MCP clients have an `env` field for them.

`volante --list-models` shows what Volante found, without calling a model.
[`.env.example`](https://github.com/ribato22/volante/blob/main/.env.example) lists every setting,
also for a second API. Volante does not load a `.env` file itself.

With a plan, Volante starts the `claude` or `codex` that you logged in to, and never sees the login.
Such a run uses up the same limits as your normal sessions. Keep it to your own work:
[Anthropic's terms](https://code.claude.com/docs/en/legal-and-compliance) do not let you serve other
people through your plan.

## Ask something

```bash
volante "Write a Python function that removes duplicates from a list and keeps the order"
```

Below the answer you see what it cost and which model gave it. With `--verify`, a model also turns
your goal into checks, and Volante runs the answer against them in Docker. That takes one more call.
This is a real run with `qwen2.5-coder:7b`, a small free model. Most of the answer is left out here.

```console
$ volante --verify "Write human_size(n) in Python: human_size(0) is '0 B', human_size(1023) is
'1023 B', human_size(1536) is '1.5 KB', human_size(1048576) is '1.0 MB'."
...
print(human_size(1023))    # Output: '1023 B'
...
checks: 3/4 derived checks passed
  ✗ assert human_size(1023) == '1023 B'   AssertionError:
route: selected=ollama/qwen2.5-coder:7b executed=ollama/qwen2.5-coder:7b objective=quality score=47.55
```

The model's comment promises `'1023 B'`, but its code returns `'1023.0 B'`. Of six goals sent to this
model with Volante 0.12.0, three came back wrong. The checks showed two of them, and there were too
few to judge the third. They also flagged two right answers, because the same model wrote the checks
and got those wrong. That happens less often now, but read a failed check before you act on it.
[All six runs are here in full](https://github.com/ribato22/volante/blob/main/docs/example-runs.md).

## What happens to a goal

- Models that cannot take it are left out, for example because it is too long for them. The others
  are ranked by tier, limits and declared strengths, or by your own measurements if you have any.
  `--json` lists each of them with its score and the reasons.
- The first one answers, in one call. If it is down, out of quota, too slow or cut off, the next one
  gets the goal.
- When Python in the answer does not parse, the same model sees the faulty line and answers once
  more. A `notice` tells you so.
- `billed_usd` is the cash you spent, and `credit_usd` the value of what your plan covered.
  `volante --usage` lists your past runs.
- `--prefer cheap` ranks by price, `--prefer local` puts your own computer first, and
  `--prefer cash_protect_quota` spares your plan.
- `--orchestrate` splits the goal into tasks for several models. Only then do they get Volante's own
  tools: running code in Docker, and reading files or fetching pages where you allow it. It costs
  several times as much.

## What was measured

The [evaluation](https://github.com/ribato22/volante/blob/main/eval/artifacts/2027-01/README.md)
grades answers with tests that the model does not see. In January 2027, GLM-5.3-Flash got 19 coding
goals, once each way:

| | One call, the default | `--orchestrate` |
|---|---|---|
| Goals solved | 18 of 19 | 19 of 19 |
| Cost | $0.14 | $0.79 |
| Median time per goal | 122 s | 633 s |

One more goal solved proves nothing yet: the difference in score is 0.053, with a 95% interval from
-0.058 to +0.163. In [72 paired runs in 2026](https://github.com/ribato22/volante/blob/main/CHANGELOG.md#070---2026-08-04),
orchestration scored 0.047 lower, also within the noise, and cost 8.8 times as much. So one call is
the default.

The choice of model can matter more than orchestration, and the price does not tell you which one to
ask. On one hard goal in 2026, gpt-4o-mini scored 0.497 on average and gpt-4o 0.958. On nine easier
goals gpt-4o-mini was ahead, 0.998 to 0.956, at a seventeenth of the price.

Volante's choice has not been shown to beat always asking your best model. With three models and 12
goals, the best pick for each kind of task gained 0.018. That pick was made with the scores already
known, and nearly all of it came from one goal. None of these goals was larger than a few files.

`--verify` flagged none of 8 right answers. Of the mistakes that were put into answers on purpose, it
found all 8 crude ones and 5 of 6 that looked like a real edit. Small local models write worse
checks: four of them flagged 132 of 359 right answers.
[All of these numbers](https://github.com/ribato22/volante/blob/main/eval/artifacts/README.md) are
published with their corrections.

## When to use something else

- You have one model. Ask it directly.
- You want an agent that edits your files. Use Claude Code, Codex or Cursor. Volante gives you text.
- You hope that several models together beat one good model. The measurements above do not show that.
- You run a service for other people. [LiteLLM](https://docs.litellm.ai/) and
  [OpenRouter](https://openrouter.ai/) are made for that.
- You need an interface that stays the same. Volante is alpha.

## Safety

- Code that a model wrote runs in Docker, without network and without your files. If Docker is not
  running, Volante does not run the code at all, unless you allow that yourself on Linux or macOS.
- Codex runs commands of its own and can read every file that you can read. Volante starts Claude
  Code with its tools switched off.
- The provider of the model receives your goal as you typed it. Leave out passwords and keys.

[SECURITY.md](https://github.com/ribato22/volante/blob/main/SECURITY.md) has the details and tells
you how to report a problem.

## From Python

```python
import asyncio
import volante


async def main() -> None:
    # include_subscription: also use your Claude or ChatGPT plan
    registry, providers, model_id = volante.build_providers_from_env(include_subscription=True)
    factory = volante.make_direct_runtime_factory(registry, providers, model_id)
    result = await factory().aanswer("your goal")
    print(result.final, result.status, result.billed_usd)


asyncio.run(main())
```

## More

- [The full documentation](https://github.com/ribato22/volante/blob/main/docs/engine.md): every option,
  the Web UI, the library, the design and all measurements
- [What the benchmarks taught this project](https://github.com/ribato22/volante/blob/main/docs/benchmark-story.md)
- [Changelog](https://github.com/ribato22/volante/blob/main/CHANGELOG.md) and
  [how to contribute](https://github.com/ribato22/volante/blob/main/CONTRIBUTING.md)
- [Questions and bugs](https://github.com/ribato22/volante/issues)

In football, a *volante* is the midfielder who reads the whole pitch and passes to whoever can do
the most with the ball.

[MIT](https://github.com/ribato22/volante/blob/main/LICENSE) © 2026 ribato

<!-- MCP registry ownership marker (proves this PyPI package maps to the server name). -->
<!-- mcp-name: io.github.ribato22/volante -->
