# The tool result is valid. But is it still attached to the right call?

Agent frameworks frequently persist a conversation before continuing it later. If a conversation contains several tool calls, both call IDs and the result-to-call associations matter. Persisted tool histories have been a real maintenance concern: see these reports in [LangGraph](https://github.com/langchain-ai/langgraph/issues/9556) and [Microsoft Agent Framework](https://github.com/microsoft/agent-framework/issues/5855). These reports do not establish that the current versions still have those defects.

A structural validator is necessary but not sufficient for a particular regression: a loader can associate a valid result with the wrong existing call ID. The post-load history can have every expected ID, and still describe different facts.

## A reproducible fixture, no real API needed

Imagine an assistant sends two parallel weather calls with input regions `north` and `south`. Their original results are `rain` and `clear`. The loader regenerates call IDs and stores results in completion order. These changes themselves are fine in the scoped comparison.

| Input | North binding | South binding | Expected check |
|---|---|---|---|
| Before save | rain | clear | valid |
| New IDs, reversed result order | rain | clear | equivalent |
| New IDs, reversed results with wrong bindings | clear | rain | different |

The committed example files use both OpenAI Chat Completions-style messages and Anthropic Messages-style content blocks. They are synthetic, deliberately not an actual saved user conversation.

A baseline and a changed file can each be valid independently. A comparison must retain relation information across that boundary.

## Join before discarding IDs

For every complete batch, the guard collects calls in their original call order. It reads result IDs and builds a map, rejecting unknown and duplicate IDs, then ensures each call has one result. Only then does it normalize the batch to ordered tuples conceptually equivalent to:

```text
(call.name, canonical(call.arguments), result.attached_to_this_call)
```

The algorithm does not match by result value, guess from names, sort both sides by content, or align different stochastic runs. Stable result ordering is not required, but IDs must form valid pairs on both sides. Position, text before/after calls and normal messages are retained. The approach is linear in message and batch counts (canonical object keys are sorted; JSON parsing and payload comparison depend on input size).

The third example fails with two BOUND_RESULT_CHANGED diagnostics. These include original and candidate locations and the tool name, not the result content. The checks are appropriate for regression tests around a checkpoint serializer; they are not a full transcript compliance check or a safety approval gate.

## What was measured against an existing validator?

The package [agent-transcript](https://github.com/A5omics/agent-transcript) already audits provider-specific histories and can catch many structural defects. This is complementary. The published npm version 0.1.0 was run using its fromOpenAIChatMessages/fromAnthropicMessages and auditTranscript interfaces, with no repair, on the six committed examples. The optional [experiment script](../examples/competitor-check.cjs) reproduces these results.

| Fixture | agent-transcript structural audit, 0.1.0 | Checkpoint Guard |
|---|---|---|
| OpenAI before | replayable, no diagnostics | valid |
| OpenAI renamed/reordered | replayable, no diagnostics | equivalent to before |
| OpenAI swapped | replayable, no diagnostics | different |
| Anthropic before | replayable, no diagnostics | valid |
| Anthropic renamed/reordered | replayable, no diagnostics | equivalent to before |
| Anthropic swapped | replayable, no diagnostics | different |

This is a narrow black-box experiment on ordinary public interfaces, not an assertion that the package is defective. A single-history structural audit has no independent reference for the correct binding. Agent Checkpoint Guard expects two versions of the same complete history.

[AgentTrace](https://github.com/daylorwilliams5/AgentTrace) separately documents trace comparison, normalization and first behavioral divergence. Its documentation describes normalized agenttrace/v1 and a Claude Code JSONL adapter; Its UI was not run in this experiment, so no claim is made that it cannot identify a similar issue with an adapter. Generic MCP schema-diff or saved-call replay tools serve still other boundaries.

## Tests and limits

The release includes 34 unit/CLI tests; all passed locally on Python 3.12.16. They include both providers, adjacent/multiple batches, regenerated IDs, reordered results, invalid associations, malformed argument JSON, duplicate keys, unsupported field types, exact decimal comparison, and machine-readable exit codes.

This small tool intentionally does not repair histories, execute tools, call a model, handle streamed/incomplete results, or assume two runs should behave identically. It checks only the message array (not the whole request envelope). If a format isn't supported it fails explicitly rather than quietly dropping content. Keep production trace data out of public repositories or externally hosted CI.

The implementation and this article were prepared with AI assistance. All examples and comparisons above are reproducible; none are user-adoption claims.

[Source and usage](../README.md)
