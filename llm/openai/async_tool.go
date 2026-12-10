package openai

import (
	"context"
	"encoding/json"
	"sort"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/internal/jsonutil"
	"github.com/m-mizutani/goerr/v2"
	"github.com/sashabaranov/go-openai"
)

// Asynchronous tool calls with the Responses API.
//
// A function tool declared with "async": true may be called asynchronously:
// the returned function_call item carries "async": true, the application starts
// the work, and the model keeps going without a function_call_output for that
// call. The output is sent on a later request with the original call_id. Each
// asynchronous tool takes a task_handle argument that the model chooses, and
// the model waits for handles with a wait function that the application
// declares (it is not a built-in tool). This is not the Responses API
// background mode, which runs a whole response in the background.
//
// https://developers.openai.com/api/docs/guides/async-tool-calling
const (
	// taskHandleParam is the argument the model fills with a handle unique
	// within the conversation. The agent removes it from the arguments before
	// the tool runs.
	taskHandleParam = "task_handle"
	// waitToolName is the wait function declared next to asynchronous tools.
	waitToolName = "wait_for_tasks"
	// waitHandlesParam is the argument of the wait function.
	waitHandlesParam = "task_handles"
)

// callMeta is stored in MessageContent.Provider.Data of a tool call content
// that came from a function_call item with "async": true, so that the item is
// sent back unchanged and a restored history still knows which calls were
// asynchronous.
type callMeta struct {
	Async bool `json:"openai_async,omitempty"`
}

func unmarshalCallMeta(provider *gollem.ProviderData) (callMeta, error) {
	if provider == nil || len(provider.Data) == 0 {
		return callMeta{}, nil
	}
	var m callMeta
	if err := json.Unmarshal(provider.Data, &m); err != nil {
		return callMeta{}, goerr.Wrap(err, "failed to unmarshal function call meta")
	}
	return m, nil
}

// asyncFunctionTool adds "async": true and a required task_handle argument to
// a function tool of the Responses API.
func asyncFunctionTool(tool openai.Tool) openai.Tool {
	params, _ := tool.Function.Parameters.(map[string]any)
	schema := make(map[string]any, len(params)+2)
	for k, v := range params {
		schema[k] = v
	}
	schema["type"] = "object"

	properties := map[string]any{}
	if p, ok := schema["properties"].(map[string]any); ok {
		for k, v := range p {
			properties[k] = v
		}
	}
	properties[taskHandleParam] = map[string]any{
		"type": "string",
		"description": "A handle for this call, chosen by you. Choose a fresh handle that is unique within this " +
			"conversation, including tasks that have finished. Pass it to " + waitToolName + " to wait for the result.",
	}
	schema["properties"] = properties

	var required []string
	switch r := schema["required"].(type) {
	case []string:
		required = append(required, r...)
	case []any:
		for _, v := range r {
			if s, ok := v.(string); ok {
				required = append(required, s)
			}
		}
	}
	schema["required"] = append(required, taskHandleParam)

	fn := *tool.Function
	fn.Parameters = schema
	return openai.Tool{Type: tool.Type, Function: &fn}
}

// waitFunctionTool is the wait function. It is synchronous: the application
// answers it when a result is ready or its own time limit passes.
func waitFunctionTool() openai.Tool {
	return openai.Tool{
		Type: openai.ToolTypeFunction,
		Function: &openai.FunctionDefinition{
			Name: waitToolName,
			Description: "Wait until at least one of the given asynchronous tasks has finished. The results arrive " +
				"as the outputs of the original calls, before the output of this call; this call returns only " +
				"status. Call it only when your next step depends on a result that has not arrived.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					waitHandlesParam: map[string]any{
						"type":        "array",
						"description": "The distinct task_handle values to wait for.",
						"items":       map[string]any{"type": "string"},
						"minItems":    1,
					},
				},
				"required": []string{waitHandlesParam},
			},
		},
	}
}

// asyncCalls maps the calls of the conversation that were made asynchronously.
type asyncCalls struct {
	handleByCall map[string]string
	callByHandle map[string]string
}

// asyncCallsOf reads the asynchronous calls from the messages.
func asyncCallsOf(messages []gollem.Message) asyncCalls {
	calls := asyncCalls{handleByCall: map[string]string{}, callByHandle: map[string]string{}}
	for _, msg := range messages {
		for i := range msg.Contents {
			c := &msg.Contents[i]
			if c.Type != gollem.MessageContentTypeToolCall {
				continue
			}
			// A content that cannot be decoded is reported by
			// toResponseInput, which fails the next request with the error;
			// here it only cannot be an asynchronous call.
			meta, err := unmarshalCallMeta(c.Provider)
			if err != nil || !meta.Async {
				continue
			}
			call, err := c.GetToolCallContent()
			if err != nil {
				continue
			}
			handle, _ := call.Arguments[taskHandleParam].(string)
			calls.handleByCall[call.ID] = handle
			if handle != "" {
				calls.callByHandle[handle] = call.ID
			}
		}
	}
	return calls
}

// NativeAsyncTools implements gollem.AsyncToolClient. Asynchronous tool calls
// exist only on the Responses API and only for some models, and the API has no
// way to ask a model for them, so they are used only when the client has
// WithResponsesAPI and WithNativeAsyncTools(true).
func (c *Client) NativeAsyncTools(ctx context.Context) (bool, error) {
	return c.useResponsesAPI && c.nativeAsyncTools, nil
}

// WithNativeAsyncTools enables native asynchronous tool calls of the Responses
// API for the tools named by gollem.WithAsyncTools. It has an effect only with
// WithResponsesAPI; a Chat Completions session never sends Responses API
// fields. Enable it only for a model that supports async tool calling (GPT-6
// Astra and later, as of the OpenAI documentation of December 2026); without
// it the agent uses its emulation.
func WithNativeAsyncTools(enabled bool) Option {
	return func(c *Client) {
		c.nativeAsyncTools = enabled
	}
}

// IsAsyncToolCall implements gollem.AsyncToolSession. Only a call whose
// function_call item has "async": true runs asynchronously; the model may call
// an asynchronous tool synchronously, and then the output is sent at once.
func (s *responsesSession) IsAsyncToolCall(call *gollem.FunctionCall) bool {
	if !s.cfg.IsAsyncTool(call.Name) {
		return false
	}
	// A call delivered while the response is still streamed is not in
	// messages yet; messages is written by the stream until it ends.
	if s.isStreamedAsync(call.ID) {
		return true
	}
	_, ok := asyncCallsOf(s.messages).handleByCall[call.ID]
	return ok
}

// streamAsyncCall returns the function call of a completed function_call item
// that is an asynchronous call, so that a stream delivers it before the
// response completes and the tool starts while the model keeps generating.
// The documentation describes this use: start the job when its complete call
// item arrives while you continue consuming the response.
func (s *responsesSession) streamAsyncCall(item responseOutputItem) (*gollem.FunctionCall, bool, error) {
	if item.Type != responseItemFunctionCall || !item.Async || !s.cfg.IsAsyncTool(item.Name) {
		return nil, false, nil
	}
	args := map[string]any{}
	if item.Arguments != "" {
		decoded, err := jsonutil.DecodeObject([]byte(item.Arguments))
		if err != nil {
			return nil, false, goerr.Wrap(err, "failed to unmarshal function call arguments",
				goerr.V("call_id", item.CallID), goerr.V("name", item.Name))
		}
		args = decoded
	}

	s.streamedAsyncMu.Lock()
	defer s.streamedAsyncMu.Unlock()
	if s.streamedAsync == nil {
		s.streamedAsync = map[string]bool{}
	}
	s.streamedAsync[item.CallID] = true
	return &gollem.FunctionCall{ID: item.CallID, Name: item.Name, Arguments: withoutTaskHandle(args)}, true, nil
}

// isStreamedAsync reports whether the call was delivered by streamAsyncCall.
func (s *responsesSession) isStreamedAsync(id string) bool {
	s.streamedAsyncMu.Lock()
	defer s.streamedAsyncMu.Unlock()
	return s.streamedAsync[id]
}

// notStreamed returns the calls that streamAsyncCall has not delivered.
func (s *responsesSession) notStreamed(calls []*gollem.FunctionCall) []*gollem.FunctionCall {
	out := make([]*gollem.FunctionCall, 0, len(calls))
	for _, call := range calls {
		if !s.isStreamedAsync(call.ID) {
			out = append(out, call)
		}
	}
	return out
}

// AsyncToolNeedsRunningResult implements gollem.AsyncToolSession. An
// asynchronous call has no function_call_output until its result is ready.
func (s *responsesSession) AsyncToolNeedsRunningResult() bool { return false }

// AsyncToolWait implements gollem.AsyncToolSession.
func (s *responsesSession) AsyncToolWait(call *gollem.FunctionCall, resp *gollem.Response) *gollem.AsyncToolWait {
	if call.Name != waitToolName || len(s.cfg.AsyncTools()) == 0 {
		return nil
	}
	handles, _ := stringValues(call.Arguments[waitHandlesParam])
	calls := asyncCallsOf(s.messages)
	ids := make([]string, 0, len(handles))
	for _, h := range handles {
		if id, ok := calls.callByHandle[h]; ok {
			ids = append(ids, id)
		}
	}
	w := &gollem.AsyncToolWait{
		Call: call,
		// Every call of the response is started before a wait is held, so
		// the wait can depend on calls made in the same response.
		Hold: true,
	}
	if len(ids) > 0 {
		w.CallIDs = ids
	} else if len(handles) > 0 {
		// Only unknown handles: answer at once with their status.
		w.Hold = false
	}
	return w
}

// AsyncToolWaitResult implements gollem.AsyncToolSession. The output carries
// status only; the results themselves are the function_call_output items that
// precede it.
func (s *responsesSession) AsyncToolWaitResult(wait *gollem.AsyncToolWait, result gollem.AsyncToolWaitResult) gollem.FunctionResponse {
	handles, _ := stringValues(wait.Call.Arguments[waitHandlesParam])
	calls := asyncCallsOf(s.messages)
	running := map[string]bool{}
	for _, id := range result.Running {
		running[id] = true
	}

	completed := []string{}
	pending := []string{}
	var unknown []string
	for _, h := range handles {
		id, ok := calls.callByHandle[h]
		switch {
		case !ok:
			unknown = append(unknown, h)
		case running[id]:
			pending = append(pending, h)
		default:
			completed = append(completed, h)
		}
	}
	sort.Strings(completed)
	sort.Strings(pending)

	status := "completed"
	if len(pending) > 0 {
		status = "pending"
	}
	data := map[string]any{
		"status":                 status,
		"completed_task_handles": completed,
	}
	if len(pending) > 0 {
		data["pending_task_handles"] = pending
	}
	if len(unknown) > 0 {
		data["unknown_task_handles"] = unknown
	}
	return gollem.FunctionResponse{ID: wait.Call.ID, Name: wait.Call.Name, Data: data}
}

func stringValues(v any) ([]string, bool) {
	switch list := v.(type) {
	case []string:
		return list, true
	case []any:
		out := make([]string, 0, len(list))
		for _, item := range list {
			if s, ok := item.(string); ok {
				out = append(out, s)
			}
		}
		return out, true
	}
	return nil, false
}

// withoutTaskHandle returns args without the task_handle argument, which
// belongs to the protocol and not to the tool.
func withoutTaskHandle(args map[string]any) map[string]any {
	if _, ok := args[taskHandleParam]; !ok {
		return args
	}
	out := make(map[string]any, len(args)-1)
	for k, v := range args {
		if k != taskHandleParam {
			out[k] = v
		}
	}
	return out
}
