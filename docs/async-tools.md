# Asynchronous Tool Calls

A slow tool, such as a long search or a build, normally stops the conversation: the model waits for the result before it does anything else. With asynchronous tool calls the agent starts the tool in the background and the model keeps working. The result reaches the model later, on the call's original ID.

gollem runs asynchronous calls in one runtime for every provider. The runtime uses the provider's own protocol when the provider and model support one (native mode), and otherwise uses a protocol built from ordinary tools (emulated mode).

- [Quick start](#quick-start)
- [Modes](#modes)
- [Provider support](#provider-support)
- [How a call runs](#how-a-call-runs)
- [Emulated mode](#emulated-mode)
- [Streaming](#streaming)
- [Limits, timeouts and cancellation](#limits-timeouts-and-cancellation)
- [Middleware and tracing](#middleware-and-tracing)
- [History and restore](#history-and-restore)
- [Tools with side effects](#tools-with-side-effects)
- [Implementing a provider](#implementing-a-provider)
- [Known limitations](#known-limitations)

## Quick start

Name the tools that run asynchronously with `WithAsyncTools`. Every other tool keeps running synchronously.

```go
agent := gollem.New(client,
    gollem.WithTools(searchTool, summarizeTool),
    gollem.WithAsyncTools("search"), // search runs in the background
)

resp, err := agent.Execute(ctx, gollem.Text("Search for recent incidents and summarize them."))
```

`Execute` returns only after every asynchronous call has finished and its result has reached the model, or after the calls were stopped. No goroutine outlives `Execute`.

A complete program that runs on Claude, OpenAI and Gemini is in [examples/async_tools](../examples/async_tools/main.go).

## Modes

`WithAsyncToolMode` chooses how the calls run. `WithAsyncTools` sets the mode to `AsyncToolModeAuto` unless a mode was given.

| Mode | Behavior |
|---|---|
| `AsyncToolModeDisabled` | Every tool runs synchronously. This is the default when `WithAsyncTools` is not used. |
| `AsyncToolModeAuto` | Native when the client reports support for the session's model and endpoint, emulated otherwise. |
| `AsyncToolModeNative` | Native only. `Execute` fails with `ErrAsyncToolUnsupported` when the client does not report support. |
| `AsyncToolModeEmulated` | Emulated, even when native support exists. |

The client reports support through the optional `gollem.AsyncToolClient` interface. A client that does not implement it is treated as unsupported.

## Provider support

| Provider and endpoint | Native protocol | How support is decided | Wait mechanism |
|---|---|---|---|
| Claude (Messages API) `claude.New` | `tool_result` with `status: "running"`, final result later on the same `tool_use_id` | `capabilities.async_tools.supported` from the Models API for the configured model; `claude.WithNativeAsyncTools(bool)` overrides it | The `wait` tool (`type: "wait_20261101"`), declared by gollem |
| Claude on Vertex AI `claude.NewWithVertex` | Same as above | Opt-in only: `claude.WithVertexNativeAsyncTools(true)` (no Models API) | Same as above |
| OpenAI Responses API `openai.WithResponsesAPI()` | Function tool with `"async": true`; `function_call` items with `"async": true`; `function_call_output` later on the same `call_id` | Opt-in only: `openai.WithNativeAsyncTools(true)` (no capability API) | `wait_for_tasks`, an ordinary function declared by gollem, with a `task_handle` argument added to each asynchronous tool |
| OpenAI Chat Completions (default) | None | Never native | Emulated |
| Gemini Live API on Vertex AI `gemini.WithLiveAPI()` | Function declared with `behavior: NON_BLOCKING`; `FunctionResponse` later with the call's `id` and a `scheduling` value | Opt-in only: `gemini.WithNativeAsyncTools(true)` (no capability API) | None: results are pushed to the model with their scheduling |
| Gemini GenerateContent (default) | None | Never native | Emulated |

Native mode is never chosen silently for an endpoint that may reject it: OpenAI and Gemini need an explicit opt-in, and gollem never moves an OpenAI client to the Responses API or a Gemini client to the Live API on its own.

Official specifications:

- Claude: [Async tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/async-tools), [Make tool calls async](https://platform.claude.com/docs/en/agents-and-tools/tool-use/make-tool-calls-async)
- OpenAI: [Async tool calling](https://developers.openai.com/api/docs/guides/async-tool-calling)
- Gemini: [Tool use with Live API](https://ai.google.dev/gemini-api/docs/live-tools), [Live API reference](https://ai.google.dev/api/live), [Asynchronous function calling with Gemini Live API (Vertex AI)](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/asynchronous-function-calling)

### Claude

```go
client, err := claude.New(ctx, apiKey, claude.WithModel(model))
// Native support is read from the Models API for the model.
// claude.WithNativeAsyncTools(true) skips the check, for an endpoint without a Models API.
```

gollem answers an asynchronous `tool_use` at once with a `tool_result` whose `status` is `"running"`, and sends the final `tool_result` later with the same `tool_use_id`. The `wait` tool is declared for as long as the history contains a running result, as the API requires. A custom tool named `wait` cannot be declared next to it (`ErrToolNameConflict`). A wait call is held until a result is ready, the time Claude asked for (`timeout_seconds`) passes, or `WithAsyncToolMaxWait` passes, and is answered with the texts Anthropic recommends.

### OpenAI

```go
client, err := openai.New(ctx, apiKey,
    openai.WithModel(model),            // a model with async tool calling
    openai.WithResponsesAPI(),          // async calls exist only on the Responses API
    openai.WithNativeAsyncTools(true),
)
```

Each asynchronous tool gets `"async": true` and a required `task_handle` string argument, chosen by the model. gollem removes `task_handle` from the arguments before the tool runs. The model may still call such a tool synchronously (its `function_call` has no `"async": true`); that call runs synchronously. An asynchronous call has no `function_call_output` until its result is ready, so a response whose only calls are asynchronous ends the model's turn, and the agent sends the next request when a result is ready. `wait_for_tasks` takes `task_handles` and is answered with status only (`status`, `completed_task_handles`, `pending_task_handles`, `unknown_task_handles`); the results themselves are the `function_call_output` items placed before it.

### Gemini

```go
ctx, cancel := context.WithCancel(ctx)
defer cancel() // closes the Live connection

client, err := gemini.New(ctx, projectID, location,
    gemini.WithModel(liveModel),        // a Live model with asynchronous function calling
    gemini.WithLiveAPI(),
    gemini.WithNativeAsyncTools(true),
    gemini.WithFunctionResponseScheduling(genai.FunctionResponseSchedulingWhenIdle), // the default
)
```

`WithLiveAPI` makes each session hold one Live API WebSocket connection. The connection closes when the context given to `NewSession` (for an agent, the context of the first `Execute`) ends, or when `(*gemini.LiveSession).Close` is called. Asynchronous tools are declared `NON_BLOCKING` and the others `BLOCKING`; sessions without asynchronous tools send no `behavior` field. A late result is sent as a `FunctionResponse` with the call's `id` and the configured scheduling, only after the model has completed its turn:

| Scheduling | What the model does with the result |
|---|---|
| `INTERRUPT` | Stops what it is doing and reports the result. |
| `WHEN_IDLE` (default) | Reports the result after its current work. |
| `SILENT` | Does not respond; uses the result later. `Generate` returns without a model turn. |

A `toolCallCancellation` from the server becomes `Response.CancelledFunctionCalls`; the runtime stops those calls and sends no result for them.

A live session sets `ResponseModalities` to `AUDIO` with output audio transcription by default, and returns the transcription as text; audio data is not returned. `gemini.WithLiveResponseModality(genai.ModalityText)` asks for text instead, for models that support it. A live session does not support JSON output, response schemas, per-call generate options, `CountToken`, or a middleware that changes the history (the server keeps the history).

gollem requires `google.golang.org/genai` v1.57.0 or later, the first release that sends `behavior` on Vertex AI Live API connections.

## How a call runs

1. The model calls an asynchronous tool. The agent starts the tool in its own goroutine and gives the model a first result that says the call is running (Claude), or nothing (OpenAI, Gemini).
2. The model keeps going. Synchronous calls in the same response run as usual.
3. When the tool finishes, its result is queued. It is sent at the next request boundary, after the first result has been sent, on the call's original ID. A result is never sent twice: a result that is ready before the first result was sent replaces the first result.
4. When the model asks to wait (Claude `wait`, OpenAI `wait_for_tasks`), the agent holds the wait call until a result is ready or the limit passes, then sends the results before the answer to the wait call.
5. When the model ends its turn while calls are running, the agent waits for the next result and sends it, so the strategy never receives a final answer while a result is still missing.

A call can end as `completed`, `failed` (the tool returned an error or panicked), `cancelled`, or `timed_out`. A failed result reaches the model as an error result.

## Emulated mode

In emulated mode the asynchronous tool returns at once with a task ID, and three tools are added for the model:

| Tool | Purpose |
|---|---|
| `wait_for_tasks` | Waits until one of the given tasks (or any task) finishes, up to `timeout_seconds`, and returns the results. |
| `get_task_status` | Returns the status, and the result when finished, of the given tasks without waiting. |
| `cancel_task` | Cancels a running task. |

Task IDs are valid only within one `Execute`. A user tool with one of these names cannot be used together with emulated mode (`ErrToolNameConflict`). When the model ends its turn while tasks are running, the agent waits for the next result and sends it as a text message, because the call already received its only tool result.

## Streaming

With `WithResponseMode(ResponseModeStreaming)`, an asynchronous call starts as soon as its chunk arrives, while the rest of the response is still being streamed:

- Claude: the call arrives with the response's tool_use blocks.
- OpenAI: the call is delivered when its `response.output_item.done` event arrives, before `response.completed`.
- Gemini Live: the call is delivered when its `toolCall` message arrives, while the model keeps talking.

If a stream fails while asynchronous calls are enabled, `Execute` returns the error, because it is unknown which results the provider recorded.

## Limits, timeouts and cancellation

| Option | Default | Meaning |
|---|---|---|
| `WithAsyncToolMaxConcurrency(n)` | `DefaultAsyncToolMaxConcurrency` (8) | Calls that run at the same time. Further calls wait. |
| `WithAsyncToolTimeout(d)` | none | The longest one call may run. It then ends as `timed_out`. |
| `WithAsyncToolMaxWait(d)` | `DefaultAsyncToolMaxWait` (10 minutes) | The longest one wait request (Claude `wait`, OpenAI `wait_for_tasks`, emulated `wait_for_tasks`) is held. |

After the model ends its turn, the agent waits for the next late result with no limit of its own: only `WithAsyncToolTimeout` and the context of `Execute` bound that wait. Set a timeout for a tool that can hang.

When `Execute` ends, for any reason including a cancelled context, the agent cancels the context of every running call, waits for every goroutine to return, and records a result for every call the model has not received (see below). A tool should return when its context is done.

A panic in a tool is recovered and becomes a `failed` result.

## Middleware and tracing

An asynchronous call passes through the tool middleware chain (`WithToolMiddleware`) exactly once, in the call's own goroutine, with the same `ToolExecRequest` as a synchronous call. Its trace span is a child of the agent span.

The runtime also records trace events of kind `gollem.AsyncToolEventKind` (`"async_tool"`) with a `gollem.AsyncToolEvent`:

| `Event` | When |
|---|---|
| `started` | The call was accepted. |
| `running` | The tool started running (after waiting for a concurrency slot). |
| `completed`, `failed`, `cancelled`, `timed_out` | The call ended. `DurationMS` is its run time. |
| `result_delivered` | The final result was sent to the model. |
| `wait` | A wait request was answered. |

`Pending` is the number of calls whose result has not been delivered yet. The same events are logged at debug level.

## History and restore

`ToolResponseContent.Running` marks a first result that says the call is still running (Claude). OpenAI and Gemini have no such result: an asynchronous call simply has no result until its final one.

The history stays valid for the provider at every point:

- When `Execute` ends with calls still running, they are stopped, and a failed result that says the outcome is unknown is appended for each, so no call is left open in the history. Results that finished but were not sent are appended as they are. The history is then saved to the `HistoryRepository` with a context that is not cancelled with `Execute`.
- When a session is created from a restored history (from `WithHistory` or a `HistoryRepository`) and asynchronous tools are enabled, every call that cannot receive its result anymore (a call whose latest result is a running result, or a call with no result at all) gets a failed result that says the process ended and the outcome is unknown. **Nothing is run again.**
- The [compacter middleware](middleware.md) never summarizes a tool call whose final result is not in the summarized part, so a late result always refers to a call the provider can still see.

`ToolResponseContent.Running` is serialized as `"running"` and omitted when false. A history written by an older version of gollem reads unchanged.

## Tools with side effects

gollem never retries a tool call. A call that timed out, was cancelled, or was interrupted by a restart is reported to the model as failed with an unknown outcome, and the model decides what to do. Make a tool idempotent, or check for completed work inside the tool, if it can be called again by the model.

## Implementing a provider

A provider supports native asynchronous calls by implementing two optional interfaces. Neither is required: without them the agent emulates.

```go
// On the LLMClient: is native support available for the configured model and endpoint?
type AsyncToolClient interface {
    NativeAsyncTools(ctx context.Context) (bool, error)
}

// On the Session created with WithSessionAsyncTools(names...).
type AsyncToolSession interface {
    Session
    IsAsyncToolCall(call *FunctionCall) bool
    AsyncToolWait(call *FunctionCall, resp *Response) *AsyncToolWait
    AsyncToolWaitResult(wait *AsyncToolWait, result AsyncToolWaitResult) FunctionResponse
    AsyncToolNeedsRunningResult() bool
}
```

The session receives the first results (`FunctionResponse.Running`), the final results, and the answers to wait calls as ordinary `FunctionResponse` inputs, in the order the provider expects them. It reports calls the provider cancelled in `Response.CancelledFunctionCalls`.

## Known limitations

- Native support on OpenAI and Gemini cannot be detected and must be enabled explicitly for a model that supports it. A model without support rejects the request.
- OpenAI documents that async tools should not be combined with parallel tool calls in its multi-agent mode, nor configured for programmatic tool calling; gollem does not check either.
- A Gemini live session keeps its connection for as long as its context lives, and the Live API limits how long one connection may last; a session cannot continue after its connection ends.
- Task IDs of emulated mode are valid only within one `Execute`.
