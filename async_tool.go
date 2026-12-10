package gollem

import (
	"context"
	"errors"
	"time"
)

// AsyncToolMode selects how the agent runs the tools named by WithAsyncTools.
//
// See docs/async-tools.md for the lifecycle of an asynchronous tool call and
// for the providers and models that support native execution.
type AsyncToolMode string

const (
	// AsyncToolModeDisabled runs every tool synchronously, as an agent without
	// WithAsyncTools does.
	AsyncToolModeDisabled AsyncToolMode = "disabled"

	// AsyncToolModeAuto uses native execution when the LLM client reports
	// support for the configured model and endpoint (AsyncToolClient), and
	// emulated execution otherwise. It is the default when WithAsyncTools is
	// given.
	AsyncToolModeAuto AsyncToolMode = "auto"

	// AsyncToolModeNative uses the provider's own asynchronous tool protocol.
	// Execute returns ErrAsyncToolUnsupported when the LLM client does not
	// report support.
	AsyncToolModeNative AsyncToolMode = "native"

	// AsyncToolModeEmulated uses ordinary tool calls: an asynchronous tool
	// returns a task ID at once, and the model reads the result with the
	// wait_for_tasks and get_task_status tools that the agent adds.
	AsyncToolModeEmulated AsyncToolMode = "emulated"
)

func (x AsyncToolMode) String() string {
	return string(x)
}

// Default limits of asynchronous tool execution.
const (
	// DefaultAsyncToolMaxConcurrency is the number of asynchronous tool calls
	// that run at the same time unless WithAsyncToolMaxConcurrency is given.
	DefaultAsyncToolMaxConcurrency = 8

	// DefaultAsyncToolMaxWait is the longest one wait request is held unless
	// WithAsyncToolMaxWait is given.
	DefaultAsyncToolMaxWait = 10 * time.Minute
)

// ErrAsyncToolUnsupported is returned by Execute when AsyncToolModeNative is
// selected and the LLM client or its session does not support native
// asynchronous tool calls for the configured model and endpoint.
var ErrAsyncToolUnsupported = errors.New("native asynchronous tool calls are not supported")

// asyncToolConfig is the agent-level configuration of asynchronous tools.
type asyncToolConfig struct {
	names          []string
	mode           AsyncToolMode
	maxConcurrency int
	timeout        time.Duration
	maxWait        time.Duration
}

func (c asyncToolConfig) clone() asyncToolConfig {
	c.names = append([]string(nil), c.names...)
	return c
}

// enabled reports whether any tool runs asynchronously.
func (c asyncToolConfig) enabled() bool {
	return len(c.names) > 0 && c.mode != AsyncToolModeDisabled
}

// WithAsyncTools runs the named tools asynchronously: the agent starts the tool
// and lets the model continue while it runs, then delivers its result later.
// Every other tool keeps running synchronously. A name may belong to a Tool, a
// ToolSet (including MCP tools) or a SubAgent; Execute returns an error when a
// name matches no tool.
//
// The agent never runs a tool asynchronously unless it is named here, because
// the model may act on other results before a slow tool finishes. Name only
// tools whose side effects the application accepts in that order.
//
// Without WithAsyncToolMode the mode is AsyncToolModeAuto.
func WithAsyncTools(names ...string) Option {
	return func(s *gollemConfig) {
		s.asyncTools.names = append(s.asyncTools.names, names...)
		if s.asyncTools.mode == "" {
			s.asyncTools.mode = AsyncToolModeAuto
		}
	}
}

// WithAsyncToolMode selects native, emulated or automatic execution of the
// tools named by WithAsyncTools. AsyncToolModeDisabled runs them synchronously.
func WithAsyncToolMode(mode AsyncToolMode) Option {
	return func(s *gollemConfig) {
		s.asyncTools.mode = mode
	}
}

// WithAsyncToolMaxConcurrency sets how many asynchronous tool calls run at the
// same time. A call started beyond the limit stays pending until another call
// ends. A value of 0 or less means DefaultAsyncToolMaxConcurrency.
func WithAsyncToolMaxConcurrency(n int) Option {
	return func(s *gollemConfig) {
		s.asyncTools.maxConcurrency = n
	}
}

// WithAsyncToolTimeout sets the longest one asynchronous tool call may run.
// When it passes, the call ends as timed out and the model receives a failed
// result, even if Tool.Run has not returned yet; its context is cancelled. A
// value of 0 or less means no limit other than the context of Execute.
func WithAsyncToolTimeout(timeout time.Duration) Option {
	return func(s *gollemConfig) {
		s.asyncTools.timeout = timeout
	}
}

// WithAsyncToolMaxWait sets the longest the agent holds one wait request from
// the model (the provider's wait tool or wait_for_tasks) before answering that
// the awaited calls are still running. A value of 0 or less means
// DefaultAsyncToolMaxWait.
func WithAsyncToolMaxWait(d time.Duration) Option {
	return func(s *gollemConfig) {
		s.asyncTools.maxWait = d
	}
}

// AsyncToolClient is implemented by an LLMClient whose sessions can run
// asynchronous tool calls with the provider's own protocol.
//
// It is optional: the agent uses emulated execution for a client that does not
// implement it, which keeps third-party LLMClient implementations working.
type AsyncToolClient interface {
	// NativeAsyncTools reports whether sessions of this client support native
	// asynchronous tool calls for the client's model and endpoint. A session
	// created with WithSessionAsyncTools by a client that reports true must
	// implement AsyncToolSession.
	NativeAsyncTools(ctx context.Context) (bool, error)
}

// AsyncToolSession is implemented by a Session that runs asynchronous tool
// calls with the provider's own protocol. The agent uses these methods to read
// the provider's wait requests and to write the answers; everything else about
// the protocol, such as how a running result or a late result is encoded,
// stays inside the session.
//
// A session receives a FunctionResponse with Running set as the first result
// of an asynchronous call, and a later FunctionResponse with the same ID as
// its final result. Results are given to Generate or Stream only at a point
// where the provider accepts them, and never twice.
type AsyncToolSession interface {
	Session

	// IsAsyncToolCall reports whether call runs asynchronously. It is called
	// only for tools named by WithSessionAsyncTools; a false result makes the
	// agent run the call synchronously.
	IsAsyncToolCall(call *FunctionCall) bool

	// AsyncToolWait returns the wait request when call is the provider's wait
	// tool, and nil otherwise. resp is the response that contains call; while
	// a response is streamed it may hold only the part received so far.
	AsyncToolWait(call *FunctionCall, resp *Response) *AsyncToolWait

	// AsyncToolWaitResult returns the result of the wait call in wait.
	AsyncToolWaitResult(wait *AsyncToolWait, result AsyncToolWaitResult) FunctionResponse

	// AsyncToolNeedsRunningResult reports whether the provider needs a
	// result with FunctionResponse.Running for an asynchronous call before the
	// model continues (Claude). When false, the call has no result until its
	// final one (OpenAI, Gemini): the agent sends no running result, and a
	// response whose only calls are asynchronous ends the model's turn.
	AsyncToolNeedsRunningResult() bool
}

// AsyncToolWait is a request from the model to wait for asynchronous tool
// calls.
type AsyncToolWait struct {
	// Call is the wait call that has to be answered.
	Call *FunctionCall
	// CallIDs are the IDs of the asynchronous calls the model waits for. Empty
	// means any running call.
	CallIDs []string
	// Timeout is the longest the model asked to wait. 0 means no limit other
	// than WithAsyncToolMaxWait.
	Timeout time.Duration
	// Hold reports whether the provider allows holding the wait call until a
	// result is ready. When false, the agent answers it at once.
	Hold bool
}

// AsyncToolWaitResult describes what happened while a wait call was held.
type AsyncToolWaitResult struct {
	// Delivered are the IDs of the asynchronous calls whose results are given
	// together with the result of the wait call.
	Delivered []string
	// Running are the IDs of the asynchronous calls that are still running.
	Running []string
	// Waited is how long the wait call was held.
	Waited time.Duration
}

// AsyncToolEvent is the data of a trace event of kind AsyncToolEventKind. It
// carries no tool arguments or results, so that a trace does not record them
// twice or record secrets passed to a tool.
type AsyncToolEvent struct {
	// Event is what happened: "started", "running", "completed", "failed",
	// "cancelled", "timed_out", "result_delivered" or "wait".
	Event string `json:"event"`
	// Mode is the execution mode in effect: "native" or "emulated".
	Mode AsyncToolMode `json:"mode"`
	// Tool is the name of the tool.
	Tool string `json:"tool,omitempty"`
	// CallID is the provider's tool call ID.
	CallID string `json:"call_id,omitempty"`
	// TaskID is the ID the agent gave the call.
	TaskID string `json:"task_id,omitempty"`
	// DurationMS is how long the call ran, for an event that ends it, or how
	// long a wait call was held, for a "wait" event.
	DurationMS int64 `json:"duration_ms,omitempty"`
	// Pending is the number of calls whose result has not been delivered yet.
	Pending int `json:"pending"`
}

// AsyncToolEventKind is the trace event kind of asynchronous tool events.
const AsyncToolEventKind = "async_tool"
