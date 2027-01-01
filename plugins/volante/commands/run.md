---
description: Send a goal to Volante, which answers with one of your configured models
argument-hint: [goal]
---

Use the `volante_run` tool from the `volante` MCP server to answer the goal below. Volante sends it
to the best predicted fit from configured metadata/evidence after hard-capability filtering, and
answers in one call. The model sees only the text you pass, so include any code or context from this
conversation that the goal depends on. Pass `orchestrate: true` only if the goal asks to be split
across models, or needs Volante itself to run code, read a file or fetch a URL. Report the answer
and the status/cost footer the tool returns.

Goal:

$ARGUMENTS
