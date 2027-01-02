# Examples

Small, runnable scripts demonstrating the Volante library API (see
[the full documentation](../docs/engine.md#usage) for the CLI, the Web UI and the library).

- **`fake_provider.py`** — fully offline, no API key needed. Wires
  `volante.providers.fake.FakeProvider` into a `Runtime` by hand and runs one goal
  end-to-end (plan -> parallel workers -> synthesis). Run: `uv run python examples/fake_provider.py`
- **`minimal_library.py`** — builds a runtime from your environment
  (`volante.build_providers_from_env` + `volante.make_direct_runtime_factory`) and answers a
  real goal in one call, with whatever provider you have configured. Run:
  `uv run python examples/minimal_library.py "your goal"`
