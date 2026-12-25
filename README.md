# Agent Checkpoint Guard

**Catch silent tool-result swaps when an AI agent saves and reloads a conversation.**

A message history can be structurally valid but attach a weather result for North to the South tool call. Ordinary shape validation cannot know what was attached *before* serialization. This small offline regression tool compares two saved versions of the same complete request and detects that change.

OpenAI Chat Completions and Anthropic Messages text/function-tool subsets are supported. No model calls, API key, dependencies, network, edits, or tool execution.

## Quick demo

Python 3.10+; download or clone the repository. Open a terminal in it:

```sh
python checkpoint_guard.py compare examples/before.json examples/equivalent.json
# EQUIVALENT (exit 0): changed IDs and reversed result delivery are harmless

python checkpoint_guard.py compare examples/before.json examples/swapped.json
# DIFFERENT (exit 1): two BOUND_RESULT_CHANGED diagnostics
```

All examples are synthetic. The failing example has two legitimate IDs, two valid calls, two results, and no missing or duplicate values:

| Call | Before save | After reload — broken |
|---|---|---|
| forecast(north) | rain | clear |
| forecast(south) | clear | rain |

The identifiers are joined **before** normalization. Thus a changed call ID alone is not a failure, and a valid-to-valid binding swap cannot be mistaken for an equivalent round trip.

```text
DIFFERENT
  BOUND_RESULT_CHANGED at messages[2] → messages[3] [tool forecast]
  BOUND_RESULT_CHANGED at messages[3] → messages[2] [tool forecast]
```

## Use in a regression test

Capture two **complete** synthetic or consented message histories around the persistence boundary (before serialization, after deserialization). Do not use a production request containing secrets in public CI.

```sh
python checkpoint_guard.py check before.json
python checkpoint_guard.py compare --json before.json after.json
python checkpoint_guard.py compare --format anthropic examples/anthropic-before.json examples/anthropic-equivalent.json
```

A JSON array of messages or a request object containing a `messages` array works. Machine-readable output contains status, paths, tool names and diagnostic codes, not message content, IDs, arguments or result values. The code only reads files, with a 20 MiB limit per input.

Exit status: **0** = equivalent / valid in supported scope, **1** = changed, **2** = invalid, incomplete or unsupported input.

Python API (`checkpoint_guard.py` on your module path):

```python
from checkpoint_guard import compare, Invalid
changes = compare(before, after, fmt="openai")
assert not changes, "Checkpoint changed message history"
```

GitHub Actions composite action (Linux runner with Python 3.10+):

```yaml
- uses: Geist-dev/agent-checkpoint-guard@v1.0.0
  with:
    baseline: tests/fixtures/before.json
    candidate: tests/fixtures/after.json
    format: openai
```

Generate your files in an earlier step. Use `format: anthropic` for that provider.

## Scope and limitations

- Checks the **message sequence** of the same request, not two stochastic agent executions. Does not compare model name, system prompt outside `messages` (Anthropic), tool definitions, or other request-envelope fields. Compare those separately if they matter.
- Joins complete adjacent tool-result batches by ID; permits regenerated IDs and reordered results within a batch. Call order remains significant. Duplicate, unknown, missing or reused IDs fail.
- OpenAI: plain string chat content, assistant function calls containing object-valued JSON argument strings, contiguous tool-result strings. Assistant tool-call text can be null or absent (equivalent).
- Anthropic: client `tool_use` blocks after optional text, immediately followed by user `tool_result` blocks before optional text. Text-only content and error flags are supported; string and block-list representations are conservatively distinct. No multimodal, thinking, server tools, partial streaming, nested tools, tool-call replays or cross-provider translation.
- Preserves normal text and structural order, compares JSON object key order independently and numbers exactly on file input. Doesn't interpret textual tool-result JSON, compensate for intentional changes, repair data, infer missing bindings, validate provider-wide rules, or prove that either original result was correct.
- Unknown message fields/block types are rejected, not silently discarded. `check` is a scoped validator, not a provider acceptance guarantee.
- Diagnostic locations are positions in the original `messages` arrays. Tool names can be visible; use synthetic names too if names alone are sensitive.

## Verified checks

`python -m unittest -v`: **34 tests**; positive and negative native-format fixtures, multi-batch history, renaming/reordering, changed arguments/text/error flag, malformed JSON, duplicate keys, numbers, invalid references, incomplete history and CLI codes/privacy. The local test ran in Python 3.12.16; CI separately runs a matrix.

For a concrete comparison with a complementary validator, see [the technical article](docs/article.md). No claim that comparable tools cannot be extended to do this.

MIT license. Original implementation and documentation prepared with AI assistance for Geist-dev.
