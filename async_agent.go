package gollem

import (
	"context"
	"log/slog"
	"slices"
	"time"

	"github.com/m-mizutani/goerr/v2"
)

// resolveAsyncToolMode decides between native and emulated execution for a new
// session. It returns AsyncToolModeDisabled when no tool runs asynchronously.
func resolveAsyncToolMode(ctx context.Context, client LLMClient, cfg asyncToolConfig) (AsyncToolMode, error) {
	if !cfg.enabled() {
		return AsyncToolModeDisabled, nil
	}

	switch cfg.mode {
	case AsyncToolModeEmulated:
		return AsyncToolModeEmulated, nil
	case AsyncToolModeAuto, AsyncToolModeNative:
	default:
		return "", goerr.Wrap(ErrInvalidParameter, "unknown asynchronous tool mode", goerr.V("mode", cfg.mode))
	}

	native := false
	if c, ok := client.(AsyncToolClient); ok {
		supported, err := c.NativeAsyncTools(ctx)
		if err != nil {
			return "", goerr.Wrap(err, "failed to check native asynchronous tool support")
		}
		native = supported
	}

	switch {
	case native:
		return AsyncToolModeNative, nil
	case cfg.mode == AsyncToolModeNative:
		return "", goerr.Wrap(ErrAsyncToolUnsupported, "the LLM client does not support native asynchronous tool calls for its model and endpoint")
	default:
		return AsyncToolModeEmulated, nil
	}
}

// validateAsyncToolNames checks that every name given to WithAsyncTools
// belongs to a tool of the agent.
func validateAsyncToolNames(names []string, toolMap map[string]Tool) error {
	for _, name := range names {
		if _, ok := toolMap[name]; !ok {
			return goerr.Wrap(ErrInvalidParameter, "WithAsyncTools names a tool the agent does not have", goerr.V("tool_name", name))
		}
	}
	return nil
}

// asyncExecution runs the asynchronous tool calls of one Execute. It is the
// only place where the agent loop deals with asynchronous calls; the provider
// protocol stays behind AsyncToolSession.
type asyncExecution struct {
	mode    AsyncToolMode
	names   map[string]struct{}
	session AsyncToolSession // nil in emulated mode
	rt      *asyncRuntime
	maxWait time.Duration
	logger  *slog.Logger
}

func newAsyncExecution(ctx context.Context, mode AsyncToolMode, session Session, cfg *gollemConfig, logger *slog.Logger) (*asyncExecution, error) {
	x := &asyncExecution{
		mode:    mode,
		names:   make(map[string]struct{}, len(cfg.asyncTools.names)),
		maxWait: cfg.asyncTools.maxWait,
		logger:  logger,
	}
	if x.maxWait <= 0 {
		x.maxWait = DefaultAsyncToolMaxWait
	}
	for _, name := range cfg.asyncTools.names {
		x.names[name] = struct{}{}
	}

	if mode == AsyncToolModeNative {
		s, ok := session.(AsyncToolSession)
		if !ok {
			return nil, goerr.Wrap(ErrAsyncToolUnsupported, "the session does not implement AsyncToolSession")
		}
		x.session = s
	}

	middlewares := cfg.toolMiddlewares
	disableArgsValidation := cfg.disableArgsValidation
	x.rt = newAsyncRuntime(ctx, asyncRuntimeConfig{
		mode:           mode,
		logger:         logger,
		maxConcurrency: cfg.asyncTools.maxConcurrency,
		timeout:        cfg.asyncTools.timeout,
		run: func(ctx context.Context, call *FunctionCall, tool Tool) (FunctionResponse, error) {
			// The same function runs synchronous calls, so an asynchronous call
			// passes through the tool middleware chain (and its trace span)
			// exactly once, in the task's own goroutine.
			return executeToolCall(ctx, logger, call, tool, middlewares, disableArgsValidation)
		},
	})
	logger.Info("gollem asynchronous tools enabled", "mode", mode, "tools", cfg.asyncTools.names)
	return x, nil
}

// isAsync reports whether call runs asynchronously.
func (x *asyncExecution) isAsync(call *FunctionCall) bool {
	if _, ok := x.names[call.Name]; !ok {
		return false
	}
	if x.session != nil {
		return x.session.IsAsyncToolCall(call)
	}
	return true
}

// handleCalls runs the synchronous calls in calls, starts the asynchronous
// ones, and sets the wait calls aside. It returns the first result of each
// call that is not a wait call. resp is the response the calls belong to.
func (x *asyncExecution) handleCalls(ctx context.Context, logger *slog.Logger, resp *Response, calls []*FunctionCall, toolMap map[string]Tool, toolMiddlewares []ToolMiddleware, disableArgsValidation bool) ([]Input, []*FunctionCall, error) {
	var first []Input
	var waits []*FunctionCall

	for _, call := range calls {
		if x.session != nil && x.session.AsyncToolWait(call, resp) != nil {
			waits = append(waits, call)
			continue
		}

		tool, ok := toolMap[call.Name]
		if !ok {
			logger.Info("gollem tool not found", "call", call)
			first = append(first, FunctionResponse{
				Name:  call.Name,
				ID:    call.ID,
				Error: goerr.New(call.Name+" is not found", goerr.V("call", call)),
			})
			continue
		}

		if x.isAsync(call) {
			task, started, err := x.rt.start(call, tool)
			if err != nil {
				return nil, nil, err
			}
			if started {
				first = append(first, x.rt.first(task))
			}
			continue
		}

		result, err := executeToolCall(ctx, logger, call, tool, toolMiddlewares, disableArgsValidation)
		if err != nil {
			return nil, nil, err
		}
		first = append(first, result)
	}

	return first, waits, nil
}

// finishTurn completes the input for the next request after every call of
// resp has been handled: it holds the wait calls if the provider allows, and
// adds the late results that are ready. In native mode late results follow the
// first results and precede the answers to the wait calls, so that the model
// sees the results when it reads the answer.
func (x *asyncExecution) finishTurn(ctx context.Context, resp *Response, first []Input, waitCalls []*FunctionCall) []Input {
	x.rt.suppress(resp.CancelledFunctionCalls)

	if x.session == nil {
		return first
	}

	if !x.session.AsyncToolNeedsRunningResult() {
		first = x.dropRunningResults(first)
	}

	if len(waitCalls) == 0 {
		late := x.rt.takeLate()
		for _, r := range late {
			first = append(first, r)
		}
		return first
	}

	waits := make([]*AsyncToolWait, 0, len(waitCalls))
	hold := true
	limit := x.maxWait
	var ids []string
	anyCall := false
	for _, call := range waitCalls {
		w := x.session.AsyncToolWait(call, resp)
		if w == nil {
			continue
		}
		waits = append(waits, w)
		hold = hold && w.Hold
		if w.Timeout > 0 && w.Timeout < limit {
			limit = w.Timeout
		}
		if len(w.CallIDs) == 0 {
			anyCall = true
		}
		ids = append(ids, w.CallIDs...)
	}

	var waited time.Duration
	if hold {
		var match func(*asyncTask) bool
		if !anyCall {
			match = func(t *asyncTask) bool { return slices.Contains(ids, t.call.ID) }
		}
		waited = x.rt.waitLate(ctx, match, limit)
	}

	late := x.rt.takeLate()
	delivered := make([]string, 0, len(late))
	for _, r := range late {
		first = append(first, r)
		delivered = append(delivered, r.ID)
	}
	result := AsyncToolWaitResult{
		Delivered: delivered,
		Running:   x.rt.running(),
		Waited:    waited,
	}
	for _, w := range waits {
		first = append(first, x.session.AsyncToolWaitResult(w, result))
	}
	x.rt.event("wait", nil, waited, len(result.Running))
	return first
}

// dropRunningResults removes the running results from inputs for a provider
// that sends none, and records that the model knows those calls are running.
func (x *asyncExecution) dropRunningResults(inputs []Input) []Input {
	kept := make([]Input, 0, len(inputs))
	var ids []string
	for _, in := range inputs {
		if r, ok := in.(FunctionResponse); ok && r.Running {
			ids = append(ids, r.ID)
			continue
		}
		kept = append(kept, in)
	}
	if len(ids) > 0 {
		x.rt.markFirstSent(ids)
	}
	return kept
}

// awaitLate blocks until a late result is ready while the model has ended its
// turn, and returns the input that delivers it: the results themselves in
// native mode, or a message in emulated mode, where the calls already received
// their only tool result.
func (x *asyncExecution) awaitLate(ctx context.Context) ([]Input, error) {
	x.rt.waitLate(ctx, nil, 0)
	if err := ctx.Err(); err != nil {
		return nil, goerr.Wrap(err, "context done while waiting for asynchronous tool results")
	}

	if x.session != nil {
		late := x.rt.takeLate()
		inputs := make([]Input, 0, len(late))
		for _, r := range late {
			inputs = append(inputs, r)
		}
		return inputs, nil
	}

	text, ok, err := x.rt.emulatedLateText()
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, nil
	}
	return []Input{text}, nil
}

// close stops the calls that are still running, waits for their goroutines,
// and records the results the model has not received in the session history,
// so that the history stays valid for the provider and no call is left
// running in it. In emulated mode nothing is recorded: the calls already have
// their only tool result.
func (x *asyncExecution) close(ctx context.Context, session Session, cfg *gollemConfig) error {
	results := x.rt.close()
	if x.session == nil || len(results) == 0 {
		return nil
	}

	contents := make([]MessageContent, 0, len(results))
	for _, r := range results {
		mc, err := functionResponseContent(r)
		if err != nil {
			return err
		}
		contents = append(contents, mc)
	}
	h := &History{
		Version:  HistoryVersion,
		Messages: []Message{{Role: RoleTool, Contents: contents}},
	}
	if err := session.AppendHistory(h); err != nil {
		return goerr.Wrap(err, "failed to record asynchronous tool results in the session history")
	}
	x.rt.confirmClosed()

	// The context of Execute may be the reason for closing, so the history is
	// saved with a context that is not cancelled with it.
	return saveHistoryToRepo(context.WithoutCancel(ctx), session, cfg)
}

// functionResponseContent converts a final result to a tool response content.
func functionResponseContent(r FunctionResponse) (MessageContent, error) {
	response := r.Data
	if r.Error != nil {
		response = map[string]any{"error": r.Error.Error()}
	}
	if response == nil {
		response = map[string]any{}
	}
	mc, err := NewToolResponseContent(r.ID, r.Name, response, r.Error != nil)
	if err != nil {
		return MessageContent{}, goerr.Wrap(err, "failed to create tool response content", goerr.V("call_id", r.ID))
	}
	return mc, nil
}

// interruptedAsyncResults returns a failed result for every call in h that
// cannot receive its result anymore, because the process that ran it is gone:
// an asynchronous call whose latest result is a running result, and a call
// that has no result at all (an asynchronous call of a provider that sends no
// running result, or a call of the last response, such as a held wait call).
//
// Nothing is run again: a restored History cannot tell whether a tool with
// side effects finished, so the model is told that the outcome is unknown.
func interruptedAsyncResults(h *History) ([]MessageContent, error) {
	if h == nil {
		return nil, nil
	}

	type callState struct {
		name     string
		running  bool
		resolved bool
	}
	calls := map[string]*callState{}
	var order []string

	for i := range h.Messages {
		msg := &h.Messages[i]
		for j := range msg.Contents {
			c := &msg.Contents[j]
			switch c.Type {
			case MessageContentTypeToolCall:
				call, err := c.GetToolCallContent()
				if err != nil {
					return nil, goerr.Wrap(err, "failed to decode tool call in history")
				}
				if _, ok := calls[call.ID]; !ok {
					calls[call.ID] = &callState{name: call.Name}
					order = append(order, call.ID)
				}
				calls[call.ID].name = call.Name
			case MessageContentTypeToolResponse:
				resp, err := c.GetToolResponseContent()
				if err != nil {
					return nil, goerr.Wrap(err, "failed to decode tool response in history")
				}
				st, ok := calls[resp.ToolCallID]
				if !ok {
					continue
				}
				st.running = resp.Running
				st.resolved = !resp.Running
			}
		}
	}

	var contents []MessageContent
	for _, id := range order {
		st := calls[id]
		if st.resolved {
			continue
		}
		mc, err := NewToolResponseContent(id, st.name, map[string]any{
			"error": "The process that ran this tool call ended before the call finished. " + stoppedOutcomeText,
		}, true)
		if err != nil {
			return nil, goerr.Wrap(err, "failed to create tool response content", goerr.V("call_id", id))
		}
		contents = append(contents, mc)
	}
	return contents, nil
}
