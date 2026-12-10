package claude

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"time"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/packages/param"
	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/goerr/v2"
)

// Asynchronous tool calls with the Messages API.
//
// An asynchronous call is answered at once with a tool_result whose status is
// "running"; Claude keeps working and receives the final result in a later
// user message, as a tool_result with the same tool_use_id. When Claude has
// nothing else to do it calls the wait tool, which the application declares
// and answers. The API keeps no state about running calls: everything is in
// messages, and the wait tool must stay declared while a running or late
// result is in them.
//
// https://platform.claude.com/docs/en/agents-and-tools/tool-use/async-tools
// https://platform.claude.com/docs/en/agents-and-tools/tool-use/make-tool-calls-async
const (
	// waitToolType is the type of the wait tool declaration.
	waitToolType = "wait_20261101"
	// waitToolName is the name of the wait tool. It is fixed by the API; a
	// custom tool with this name cannot be declared next to it.
	waitToolName = "wait"
	// toolResultStatusRunning is the status of a running result.
	toolResultStatusRunning = "running"
)

// Answers to a wait call, as Anthropic recommends them.
const (
	waitAnswerArrived   = "A result arrived."
	waitAnswerNoNews    = "No news. The wait ended after %d seconds."
	waitAnswerNoRunning = "No call is running."
)

// waitToolParam returns the declaration of the wait tool. The SDK has no type
// for it, so the declaration is sent as raw JSON.
func waitToolParam() anthropic.ToolUnionParam {
	return param.Override[anthropic.ToolUnionParam](json.RawMessage(`{"type":"` + waitToolType + `","name":"` + waitToolName + `"}`))
}

// isWaitTool reports whether t is the wait tool declaration.
func isWaitTool(t anthropic.ToolUnionParam) bool {
	raw, ok := t.Overrides()
	if !ok {
		return false
	}
	data, ok := raw.(json.RawMessage)
	if !ok {
		return false
	}
	var decl struct {
		Type string `json:"type"`
	}
	return json.Unmarshal(data, &decl) == nil && decl.Type == waitToolType
}

// toolsWithWait returns tools with the wait tool declared first when wait is
// true. The wait tool goes first so that the last tool, where the prompt cache
// breakpoint is placed, stays a custom tool. It fails when a custom tool is
// named "wait", which the API rejects next to the wait tool.
func toolsWithWait(tools []anthropic.ToolUnionParam, wait bool) ([]anthropic.ToolUnionParam, error) {
	if !wait {
		return tools, nil
	}
	for _, t := range tools {
		if t.OfTool != nil && t.OfTool.Name == waitToolName {
			return nil, goerr.Wrap(gollem.ErrToolNameConflict,
				"a custom tool named \"wait\" cannot be declared with the wait tool of asynchronous tool calls; rename it",
				goerr.V("tool_name", waitToolName))
		}
	}
	out := make([]anthropic.ToolUnionParam, 0, len(tools)+1)
	out = append(out, waitToolParam())
	out = append(out, tools...)
	return out, nil
}

// hasRunningResult reports whether messages contain a running result. The API
// requires the wait tool in every request whose messages contain one, even
// after every call has ended, so a session restored from such a history keeps
// declaring it.
func hasRunningResult(messages []anthropic.MessageParam) bool {
	for _, msg := range messages {
		for _, block := range msg.Content {
			if block.OfToolResult != nil && isRunningResult(block.OfToolResult) {
				return true
			}
		}
	}
	return false
}

func isRunningResult(r *anthropic.ToolResultBlockParam) bool {
	status, ok := r.ExtraFields()["status"].(string)
	return ok && status == toolResultStatusRunning
}

// newRunningToolResult returns a tool_result with status "running". The SDK
// has no field for status, so it is set as an extra field. is_error is left
// out: the API rejects a block that has both.
func newRunningToolResult(toolUseID, content string) anthropic.ContentBlockParamUnion {
	block := anthropic.ToolResultBlockParam{ToolUseID: toolUseID}
	if content != "" {
		block.Content = []anthropic.ToolResultBlockParamContentUnion{
			{OfText: &anthropic.TextBlockParam{Text: content}},
		}
	}
	block.SetExtraFields(map[string]any{"status": toolResultStatusRunning})
	return anthropic.ContentBlockParamUnion{OfToolResult: &block}
}

// asyncProtocol implements gollem.AsyncToolSession for the Claude API and
// Vertex AI sessions. waitDeclared reports whether the current request
// declares the wait tool.
type asyncProtocol struct {
	cfg          *gollem.SessionConfig
	waitDeclared func() bool
}

func (p asyncProtocol) IsAsyncToolCall(call *gollem.FunctionCall) bool {
	return p.cfg.IsAsyncTool(call.Name)
}

func (p asyncProtocol) AsyncToolWait(call *gollem.FunctionCall, resp *gollem.Response) *gollem.AsyncToolWait {
	if call.Name != waitToolName || !p.waitDeclared() {
		return nil
	}
	w := &gollem.AsyncToolWait{
		Call: call,
		// Holding the wait call would delay the first result of any other
		// call in the same response.
		Hold: resp != nil && len(resp.FunctionCalls) == 1,
	}
	if seconds, ok := numberValue(call.Arguments["timeout_seconds"]); ok && seconds > 0 {
		w.Timeout = time.Duration(seconds) * time.Second
	}
	return w
}

func (p asyncProtocol) AsyncToolWaitResult(wait *gollem.AsyncToolWait, result gollem.AsyncToolWaitResult) gollem.FunctionResponse {
	text := waitAnswerNoRunning
	switch {
	case len(result.Delivered) > 0:
		text = waitAnswerArrived
	case len(result.Running) > 0:
		text = fmt.Sprintf(waitAnswerNoNews, int(result.Waited.Seconds()))
	}
	return gollem.FunctionResponse{
		ID:   wait.Call.ID,
		Name: wait.Call.Name,
		Data: map[string]any{"content": text},
	}
}

func numberValue(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case int:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil
	}
	return 0, false
}

// IsAsyncToolCall implements gollem.AsyncToolSession.
func (s *Session) IsAsyncToolCall(call *gollem.FunctionCall) bool {
	return s.asyncProtocol().IsAsyncToolCall(call)
}

// AsyncToolWait implements gollem.AsyncToolSession.
func (s *Session) AsyncToolWait(call *gollem.FunctionCall, resp *gollem.Response) *gollem.AsyncToolWait {
	return s.asyncProtocol().AsyncToolWait(call, resp)
}

// AsyncToolWaitResult implements gollem.AsyncToolSession.
func (s *Session) AsyncToolWaitResult(wait *gollem.AsyncToolWait, result gollem.AsyncToolWaitResult) gollem.FunctionResponse {
	return s.asyncProtocol().AsyncToolWaitResult(wait, result)
}

// AsyncToolNeedsRunningResult implements gollem.AsyncToolSession. Every
// tool_use block needs a tool_result in the next request, so an asynchronous
// call gets a result with status "running" first.
func (s *Session) AsyncToolNeedsRunningResult() bool { return true }

func (s *Session) asyncProtocol() asyncProtocol {
	return asyncProtocol{cfg: &s.cfg, waitDeclared: s.waitDeclared}
}

// waitDeclared reports whether requests of this session declare the wait tool.
func (s *Session) waitDeclared() bool {
	return len(s.cfg.AsyncTools()) > 0 || hasRunningResult(s.historyMessages)
}

// requestTools returns the tools of the next request.
func (s *Session) requestTools() ([]anthropic.ToolUnionParam, error) {
	return toolsWithWait(s.tools, s.waitDeclared())
}

// IsAsyncToolCall implements gollem.AsyncToolSession.
func (s *VertexAnthropicSession) IsAsyncToolCall(call *gollem.FunctionCall) bool {
	return s.asyncProtocol().IsAsyncToolCall(call)
}

// AsyncToolWait implements gollem.AsyncToolSession.
func (s *VertexAnthropicSession) AsyncToolWait(call *gollem.FunctionCall, resp *gollem.Response) *gollem.AsyncToolWait {
	return s.asyncProtocol().AsyncToolWait(call, resp)
}

// AsyncToolWaitResult implements gollem.AsyncToolSession.
func (s *VertexAnthropicSession) AsyncToolWaitResult(wait *gollem.AsyncToolWait, result gollem.AsyncToolWaitResult) gollem.FunctionResponse {
	return s.asyncProtocol().AsyncToolWaitResult(wait, result)
}

// AsyncToolNeedsRunningResult implements gollem.AsyncToolSession. Every
// tool_use block needs a tool_result in the next request, so an asynchronous
// call gets a result with status "running" first.
func (s *VertexAnthropicSession) AsyncToolNeedsRunningResult() bool { return true }

func (s *VertexAnthropicSession) asyncProtocol() asyncProtocol {
	return asyncProtocol{cfg: &s.cfg, waitDeclared: s.waitDeclared}
}

func (s *VertexAnthropicSession) waitDeclared() bool {
	return len(s.cfg.AsyncTools()) > 0 || hasRunningResult(s.messages)
}

// requestTools returns the tools of the next request.
func (s *VertexAnthropicSession) requestTools() ([]anthropic.ToolUnionParam, error) {
	var tools []anthropic.ToolUnionParam
	if len(s.cfg.Tools()) > 0 {
		tools = make([]anthropic.ToolUnionParam, len(s.cfg.Tools()))
		for i, tool := range s.cfg.Tools() {
			tools[i] = convertTool(tool)
		}
	}
	return toolsWithWait(tools, s.waitDeclared())
}

// asyncCapability caches the answer of the Models API about async tools.
type asyncCapability struct {
	mu        sync.Mutex
	checked   bool
	supported bool
}

// NativeAsyncTools implements gollem.AsyncToolClient. Unless
// WithNativeAsyncTools sets the answer, it reads
// capabilities.async_tools.supported of the client's model from the Models API
// once and caches it, so no list of model names has to be kept here.
func (c *Client) NativeAsyncTools(ctx context.Context) (bool, error) {
	if c.nativeAsyncTools != nil {
		return *c.nativeAsyncTools, nil
	}

	c.asyncCapability.mu.Lock()
	defer c.asyncCapability.mu.Unlock()
	if c.asyncCapability.checked {
		return c.asyncCapability.supported, nil
	}

	info, err := c.client.Models.Get(ctx, c.defaultModel, anthropic.ModelGetParams{})
	if err != nil {
		return false, goerr.Wrap(err, "failed to read the model's capabilities from the Models API; set WithNativeAsyncTools to skip the check",
			goerr.V("model", c.defaultModel))
	}
	supported, err := asyncToolsSupported(info.RawJSON())
	if err != nil {
		return false, err
	}
	c.asyncCapability.checked = true
	c.asyncCapability.supported = supported
	return supported, nil
}

// asyncToolsSupported reads capabilities.async_tools.supported from a Models
// API response. A response without the field means no support.
func asyncToolsSupported(raw string) (bool, error) {
	var info struct {
		Capabilities struct {
			AsyncTools struct {
				Supported bool `json:"supported"`
			} `json:"async_tools"`
		} `json:"capabilities"`
	}
	if err := json.Unmarshal([]byte(raw), &info); err != nil {
		return false, goerr.Wrap(err, "failed to decode the model's capabilities")
	}
	return info.Capabilities.AsyncTools.Supported, nil
}

// WithNativeAsyncTools sets whether the client's sessions use native
// asynchronous tool calls when the agent asks for them (gollem.WithAsyncTools),
// instead of reading capabilities.async_tools.supported from the Models API.
// Use it for an endpoint reached with WithBaseURL that has no Models API.
func WithNativeAsyncTools(enabled bool) Option {
	return func(c *Client) {
		c.nativeAsyncTools = &enabled
	}
}

// NativeAsyncTools implements gollem.AsyncToolClient. Claude on Vertex AI has
// no Models API to report the capability, so native asynchronous tool calls are
// used only when WithVertexNativeAsyncTools(true) is given; the agent uses its
// emulation otherwise.
func (c *VertexClient) NativeAsyncTools(ctx context.Context) (bool, error) {
	return c.nativeAsyncTools, nil
}

// WithVertexNativeAsyncTools enables native asynchronous tool calls for a
// VertexClient. Enable it only for a model that supports async tools on Claude
// on Google Cloud; a model without support rejects the request with a 400
// error ("does not support async tools"). See
// https://platform.claude.com/docs/en/agents-and-tools/tool-use/async-tools
func WithVertexNativeAsyncTools(enabled bool) VertexOption {
	return func(c *VertexClient) {
		c.nativeAsyncTools = enabled
	}
}
