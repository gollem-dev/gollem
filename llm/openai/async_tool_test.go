package openai_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strings"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/internal/asynctest"
	"github.com/gollem-dev/gollem/llm/openai"
	"github.com/m-mizutani/gt"
)

// asyncReply answers the n-th request with the given output items, as a JSON
// body or, for a streaming request, as server-sent events that deliver each
// item with response.output_item.done before response.completed.
func asyncReply(turn func(t *testing.T, req sentResponsesRequest, n int) string) responsesReply {
	return func(t *testing.T, w http.ResponseWriter, req sentResponsesRequest, n int) {
		output := turn(t, req, n)
		if !req.Stream {
			replyJSON(fmt.Sprintf(`{"id":"resp_%d","object":"response","status":"completed","model":"gpt-test","output":%s,"usage":{"input_tokens":10,"output_tokens":5}}`, n, output))(t, w, req, n)
			return
		}
		var items []json.RawMessage
		if err := json.Unmarshal([]byte(output), &items); err != nil {
			t.Errorf("invalid test output %s: %v", output, err)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		for i, item := range items {
			// Text reaches a stream only as deltas.
			var msg struct {
				Type    string `json:"type"`
				Content []struct {
					Text string `json:"text"`
				} `json:"content"`
			}
			if err := json.Unmarshal(item, &msg); err != nil {
				t.Errorf("invalid test item %s: %v", item, err)
				return
			}
			if msg.Type == "message" {
				for _, part := range msg.Content {
					delta, err := json.Marshal(part.Text)
					if err != nil {
						t.Errorf("failed to encode delta: %v", err)
						return
					}
					writeEvent(t, w, fmt.Sprintf(`{"type":"response.output_text.delta","sequence_number":%d,"output_index":%d,"content_index":0,"delta":%s}`, i, i, delta))
				}
			}
			writeEvent(t, w, fmt.Sprintf(`{"type":"response.output_item.done","sequence_number":%d,"output_index":%d,"item":%s}`, i, i, item))
		}
		writeEvent(t, w, fmt.Sprintf(`{"type":"response.completed","sequence_number":%d,"response":{"id":"resp_%d","status":"completed","model":"gpt-test","output":[],"usage":{"input_tokens":10,"output_tokens":5}}}`, len(items), n))
	}
}

// rawInput returns the input items of a request as decoded JSON objects.
func rawInput(t *testing.T, req sentResponsesRequest) []map[string]any {
	t.Helper()
	list, ok := req.Raw["input"].([]any)
	gt.True(t, ok).Required()
	out := make([]map[string]any, 0, len(list))
	for _, item := range list {
		m, ok := item.(map[string]any)
		gt.True(t, ok).Required()
		out = append(out, m)
	}
	return out
}

// outputsOf returns the function_call_output items of the input, in order.
func outputsOf(t *testing.T, req sentResponsesRequest) []map[string]any {
	t.Helper()
	var out []map[string]any
	for _, item := range rawInput(t, req) {
		if item["type"] == "function_call_output" {
			out = append(out, item)
		}
	}
	return out
}

// toolByName returns the declared tool with the name.
func toolByName(t *testing.T, req sentResponsesRequest, name string) map[string]any {
	t.Helper()
	for _, tool := range req.Tools {
		if tool["name"] == name {
			return tool
		}
	}
	t.Fatalf("tool %s is not declared", name)
	return nil
}

// TestAsyncToolAcceptanceOpenAI runs the acceptance scenario on the Responses
// API wire format. One response calls the slow lookup with "async": true and
// the analysis synchronously. The lookup gets no output at first, and the
// analysis output arrives while the lookup is still running; then the model
// waits with wait_for_tasks, and the lookup's output arrives on its original
// call_id before the status-only output of the wait call.
func TestAsyncToolAcceptanceOpenAI(t *testing.T) {
	for _, mode := range []gollem.ResponseMode{gollem.ResponseModeBlocking, gollem.ResponseModeStreaming} {
		t.Run(string(mode), func(t *testing.T) {
			lookup := asynctest.NewBarrierTool("lookup", map[string]any{"price": "42"})
			analyze := asynctest.NewQuickTool("analyze", map[string]any{"trend": "up"})

			rs := newResponsesServer(t, asyncReply(func(t *testing.T, req sentResponsesRequest, n int) string {
				switch n {
				case 0:
					// The asynchronous tool is declared with "async": true and a
					// required task_handle argument.
					tool := toolByName(t, req, "lookup")
					gt.Equal(t, tool["async"], any(true))
					params := tool["parameters"].(map[string]any)
					gt.True(t, params["properties"].(map[string]any)["task_handle"] != nil)
					gt.A(t, params["required"].([]any)).Has(any("task_handle"))
					// The synchronous tool and the wait function have no async field.
					_, analyzeAsync := toolByName(t, req, "analyze")["async"]
					gt.False(t, analyzeAsync)
					_, waitAsync := toolByName(t, req, "wait_for_tasks")["async"]
					gt.False(t, waitAsync)
					return `[{"type":"function_call","id":"fc_A","call_id":"call_A","name":"lookup","async":true,"arguments":"{\"query\":\"widget\",\"task_handle\":\"h1\"}","status":"completed"},` +
						`{"type":"function_call","id":"fc_B","call_id":"call_B","name":"analyze","arguments":"{\"query\":\"widget\"}","status":"completed"}]`
				case 1:
					lookup.WaitStarted(t)
					gt.False(t, lookup.Done())
					// The asynchronous call is sent back with "async": true and
					// has no output yet; the analysis has its output.
					var asyncCall map[string]any
					for _, item := range rawInput(t, req) {
						if item["type"] == "function_call" && item["call_id"] == "call_A" {
							asyncCall = item
						}
					}
					gt.V(t, asyncCall).NotNil().Required()
					gt.Equal(t, asyncCall["async"], any(true))
					gt.True(t, strings.Contains(asyncCall["arguments"].(string), `"task_handle":"h1"`))
					outputs := outputsOf(t, req)
					gt.A(t, outputs).Length(1)
					gt.Equal(t, outputs[0]["call_id"], any("call_B"))
					gt.True(t, strings.Contains(outputs[0]["output"].(string), `"trend":"up"`))
					lookup.Release()
					return `[{"type":"function_call","id":"fc_W","call_id":"call_W","name":"wait_for_tasks","arguments":"{\"task_handles\":[\"h1\"]}","status":"completed"}]`
				case 2:
					outputs := outputsOf(t, req)
					gt.A(t, outputs).Length(3)
					// The late output keeps the original call_id and comes before
					// the output of the wait call.
					gt.Equal(t, outputs[1]["call_id"], any("call_A"))
					gt.True(t, strings.Contains(outputs[1]["output"].(string), `"price":"42"`))
					gt.Equal(t, outputs[2]["call_id"], any("call_W"))
					var status map[string]any
					gt.NoError(t, json.Unmarshal([]byte(outputs[2]["output"].(string)), &status))
					gt.Equal(t, status["status"], any("completed"))
					gt.Equal(t, status["completed_task_handles"], any([]any{"h1"}))
					return `[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Price 42, trend up.","annotations":[]}]}]`
				}
				t.Errorf("unexpected request %d", n)
				return `[]`
			}))

			agent := gollem.New(rs.client(t, openai.WithNativeAsyncTools(true)),
				gollem.WithTools(lookup, analyze),
				gollem.WithAsyncTools("lookup"),
				gollem.WithAsyncToolMode(gollem.AsyncToolModeNative),
				gollem.WithResponseMode(mode),
			)
			resp, err := agent.Execute(context.Background(), gollem.Text("price and trend of widget"))
			gt.NoError(t, err)
			gt.Equal(t, resp.String(), "Price 42, trend up.")
			gt.A(t, rs.sent()).Length(3)
			gt.Equal(t, lookup.Calls(), 1)
			gt.Equal(t, analyze.Calls(), 1)
			// The tool does not see the task handle.
			gt.Equal(t, lookup.Args()[0], map[string]any{"query": "widget"})
		})
	}
}

func TestAsyncToolOpenAILateResultAfterTurnEnds(t *testing.T) {
	type testCase struct {
		// output is the first response: an asynchronous call, alone or
		// followed by a message.
		output string
	}
	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			lookup := asynctest.NewBarrierTool("lookup", map[string]any{"price": "42"})
			rs := newResponsesServer(t, asyncReply(func(t *testing.T, req sentResponsesRequest, n int) string {
				switch n {
				case 0:
					return tc.output
				case 1:
					// No request is sent with nothing new: the next request
					// carries the late output, as the last input item.
					gt.True(t, lookup.Done())
					items := rawInput(t, req)
					last := items[len(items)-1]
					gt.Equal(t, last["type"], any("function_call_output"))
					gt.Equal(t, last["call_id"], any("call_A"))
					gt.A(t, outputsOf(t, req)).Length(1)
					return `[{"type":"message","id":"msg_2","role":"assistant","status":"completed","content":[{"type":"output_text","text":"The price is 42.","annotations":[]}]}]`
				}
				t.Errorf("unexpected request %d", n)
				return `[]`
			}))

			agent := gollem.New(rs.client(t, openai.WithNativeAsyncTools(true)),
				gollem.WithTools(lookup),
				gollem.WithAsyncTools("lookup"),
			)
			// The test goroutine runs Execute, so the release happens on
			// another goroutine as soon as the tool has started.
			go func() {
				defer lookup.Release()
				lookup.WaitStartedOrTimeout()
			}()
			resp, err := agent.Execute(context.Background(), gollem.Text("price"))
			gt.NoError(t, err)
			gt.Equal(t, resp.String(), "The price is 42.")
			gt.A(t, rs.sent()).Length(2)
		}
	}

	t.Run("response with only the asynchronous call", runTest(testCase{
		output: `[{"type":"function_call","id":"fc_A","call_id":"call_A","name":"lookup","async":true,"arguments":"{\"task_handle\":\"h1\"}","status":"completed"}]`,
	}))
	t.Run("response with the call and an answer", runTest(testCase{
		output: `[{"type":"function_call","id":"fc_A","call_id":"call_A","name":"lookup","async":true,"arguments":"{\"task_handle\":\"h1\"}","status":"completed"},` +
			`{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"The lookup is running.","annotations":[]}]}]`,
	}))
}

func TestAsyncToolOpenAISynchronousCallOfAsyncTool(t *testing.T) {
	// The model may call an asynchronous tool without "async": true; the
	// output is then sent at once, as for any synchronous call.
	quick := asynctest.NewQuickTool("lookup", map[string]any{"price": "42"})
	rs := newResponsesServer(t, asyncReply(func(t *testing.T, req sentResponsesRequest, n int) string {
		switch n {
		case 0:
			return `[{"type":"function_call","id":"fc_A","call_id":"call_A","name":"lookup","arguments":"{\"task_handle\":\"h1\"}","status":"completed"}]`
		case 1:
			outputs := outputsOf(t, req)
			gt.A(t, outputs).Length(1)
			gt.Equal(t, outputs[0]["call_id"], any("call_A"))
			return `[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"42","annotations":[]}]}]`
		}
		t.Errorf("unexpected request %d", n)
		return `[]`
	}))
	agent := gollem.New(rs.client(t, openai.WithNativeAsyncTools(true)),
		gollem.WithTools(quick),
		gollem.WithAsyncTools("lookup"),
		gollem.WithAsyncToolMode(gollem.AsyncToolModeNative),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("price"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "42")
}

func TestAsyncToolOpenAIWaitOutput(t *testing.T) {
	rs := newResponsesServer(t, asyncReply(func(t *testing.T, req sentResponsesRequest, n int) string {
		return `[{"type":"function_call","id":"fc_A","call_id":"call_A","name":"lookup","async":true,"arguments":"{\"task_handle\":\"h1\"}","status":"completed"},` +
			`{"type":"function_call","id":"fc_C","call_id":"call_C","name":"lookup","async":true,"arguments":"{\"task_handle\":\"h2\"}","status":"completed"}]`
	}))
	s, err := rs.client(t, openai.WithNativeAsyncTools(true)).NewSession(context.Background(),
		gollem.WithSessionTools(asynctest.NewQuickTool("lookup", nil)),
		gollem.WithSessionAsyncTools("lookup"))
	gt.NoError(t, err).Required()
	_, err = s.Generate(context.Background(), []gollem.Input{gollem.Text("go")})
	gt.NoError(t, err).Required()
	as := s.(gollem.AsyncToolSession)

	gt.True(t, as.IsAsyncToolCall(&gollem.FunctionCall{ID: "call_A", Name: "lookup"}))
	gt.False(t, as.IsAsyncToolCall(&gollem.FunctionCall{ID: "call_Z", Name: "lookup"}))

	type testCase struct {
		handles  []any
		result   gollem.AsyncToolWaitResult
		hold     bool
		callIDs  []string
		expected map[string]any
	}
	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			wait := &gollem.FunctionCall{ID: "call_W", Name: "wait_for_tasks", Arguments: map[string]any{"task_handles": tc.handles}}
			w := as.AsyncToolWait(wait, &gollem.Response{FunctionCalls: []*gollem.FunctionCall{wait}})
			gt.V(t, w).NotNil().Required()
			gt.Equal(t, w.Hold, tc.hold)
			gt.Equal(t, w.CallIDs, tc.callIDs)
			out := as.AsyncToolWaitResult(w, tc.result)
			gt.Equal(t, out.ID, "call_W")
			gt.Equal(t, out.Data, tc.expected)
		}
	}

	t.Run("all completed", runTest(testCase{
		handles: []any{"h1", "h2"},
		result:  gollem.AsyncToolWaitResult{Delivered: []string{"call_A", "call_C"}},
		hold:    true,
		callIDs: []string{"call_A", "call_C"},
		expected: map[string]any{
			"status":                 "completed",
			"completed_task_handles": []string{"h1", "h2"},
		},
	}))
	t.Run("one still pending", runTest(testCase{
		handles: []any{"h1", "h2"},
		result:  gollem.AsyncToolWaitResult{Delivered: []string{"call_A"}, Running: []string{"call_C"}},
		hold:    true,
		callIDs: []string{"call_A", "call_C"},
		expected: map[string]any{
			"status":                 "pending",
			"completed_task_handles": []string{"h1"},
			"pending_task_handles":   []string{"h2"},
		},
	}))
	t.Run("unknown handles only", runTest(testCase{
		handles: []any{"nope"},
		hold:    false,
		expected: map[string]any{
			"status":                 "completed",
			"completed_task_handles": []string{},
			"unknown_task_handles":   []string{"nope"},
		},
	}))

	// Other calls are not wait calls.
	other := &gollem.FunctionCall{ID: "call_X", Name: "lookup"}
	gt.V(t, as.AsyncToolWait(other, &gollem.Response{FunctionCalls: []*gollem.FunctionCall{other}})).Nil()
}

func TestAsyncToolOpenAICapability(t *testing.T) {
	type testCase struct {
		options  []openai.Option
		expected bool
	}
	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			client, err := openai.New(context.Background(), "test-key", tc.options...)
			gt.NoError(t, err).Required()
			got, err := client.NativeAsyncTools(context.Background())
			gt.NoError(t, err)
			gt.Equal(t, got, tc.expected)
		}
	}
	t.Run("Responses API with opt-in", runTest(testCase{
		options:  []openai.Option{openai.WithResponsesAPI(), openai.WithNativeAsyncTools(true)},
		expected: true,
	}))
	t.Run("Responses API without opt-in", runTest(testCase{
		options: []openai.Option{openai.WithResponsesAPI()},
	}))
	t.Run("Chat Completions with opt-in", runTest(testCase{
		options: []openai.Option{openai.WithNativeAsyncTools(true)},
	}))
}

func TestAsyncToolOpenAIWaitToolConflict(t *testing.T) {
	rs := newResponsesServer(t, replyJSON(textReplyBody))
	_, err := rs.client(t, openai.WithNativeAsyncTools(true)).NewSession(context.Background(),
		gollem.WithSessionTools(asynctest.NewQuickTool("lookup", nil), asynctest.NewQuickTool("wait_for_tasks", nil)),
		gollem.WithSessionAsyncTools("lookup"))
	gt.Error(t, err)
	gt.True(t, errors.Is(err, gollem.ErrToolNameConflict))
}

func TestAsyncToolOpenAINativeUnavailableOnChatCompletions(t *testing.T) {
	// Native asynchronous calls exist only on the Responses API, so a Chat
	// Completions client never reports them, even with the option; the agent
	// fails before any request when native mode is required.
	client, err := openai.New(context.Background(), "test-key", openai.WithNativeAsyncTools(true))
	gt.NoError(t, err).Required()
	agent := gollem.New(client,
		gollem.WithTools(asynctest.NewQuickTool("lookup", nil)),
		gollem.WithAsyncTools("lookup"),
		gollem.WithAsyncToolMode(gollem.AsyncToolModeNative),
	)
	_, err = agent.Execute(context.Background(), gollem.Text("go"))
	gt.True(t, errors.Is(err, gollem.ErrAsyncToolUnsupported))
}

func TestAsyncToolOpenAIStreamStartsCallBeforeResponseCompletes(t *testing.T) {
	lookup := asynctest.NewBarrierTool("lookup", map[string]any{"price": "42"})
	rs := newResponsesServer(t, func(t *testing.T, w http.ResponseWriter, req sentResponsesRequest, n int) {
		w.Header().Set("Content-Type", "text/event-stream")
		switch n {
		case 0:
			writeEvent(t, w, `{"type":"response.output_item.done","sequence_number":0,"output_index":0,"item":{"type":"function_call","id":"fc_A","call_id":"call_A","name":"lookup","async":true,"arguments":"{\"task_handle\":\"h1\"}","status":"completed"}}`)
			// The tool starts while the response is still streamed.
			lookup.WaitStarted(t)
			lookup.Release()
			writeEvent(t, w, `{"type":"response.output_text.delta","sequence_number":1,"output_index":1,"content_index":0,"delta":"Working."}`)
			writeEvent(t, w, `{"type":"response.output_item.done","sequence_number":2,"output_index":1,"item":{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Working.","annotations":[]}]}}`)
			writeEvent(t, w, `{"type":"response.completed","sequence_number":3,"response":{"id":"resp_0","status":"completed","model":"gpt-test","output":[],"usage":{"input_tokens":10,"output_tokens":5}}}`)
		case 1:
			outputs := outputsOf(t, req)
			gt.A(t, outputs).Length(1)
			gt.Equal(t, outputs[0]["call_id"], any("call_A"))
			// The call was delivered once, so the history holds it once.
			calls := 0
			for _, item := range rawInput(t, req) {
				if item["type"] == "function_call" {
					calls++
				}
			}
			gt.Equal(t, calls, 1)
			writeEvent(t, w, `{"type":"response.output_text.delta","sequence_number":0,"output_index":0,"content_index":0,"delta":"42"}`)
			writeEvent(t, w, `{"type":"response.completed","sequence_number":1,"response":{"id":"resp_1","status":"completed","model":"gpt-test","output":[],"usage":{"input_tokens":10,"output_tokens":5}}}`)
		default:
			t.Errorf("unexpected request %d", n)
		}
	})

	agent := gollem.New(rs.client(t, openai.WithNativeAsyncTools(true)),
		gollem.WithTools(lookup),
		gollem.WithAsyncTools("lookup"),
		gollem.WithAsyncToolMode(gollem.AsyncToolModeNative),
		gollem.WithResponseMode(gollem.ResponseModeStreaming),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("price"))
	gt.NoError(t, err)
	gt.Equal(t, lookup.Calls(), 1)
	gt.A(t, rs.sent()).Length(2)
}

// TestAsyncToolOpenAIRealAPI runs the acceptance scenario against the real
// Responses API. It runs only when TEST_OPENAI_API_KEY and
// TEST_OPENAI_ASYNC_MODEL (a model with async tool calling) are set.
func TestAsyncToolOpenAIRealAPI(t *testing.T) {
	apiKey, ok := os.LookupEnv("TEST_OPENAI_API_KEY")
	if !ok {
		t.Skip("TEST_OPENAI_API_KEY is not set")
	}
	model, ok := os.LookupEnv("TEST_OPENAI_ASYNC_MODEL")
	if !ok {
		t.Skip("TEST_OPENAI_ASYNC_MODEL is not set")
	}
	client, err := openai.New(context.Background(), apiKey,
		openai.WithModel(model), openai.WithResponsesAPI(), openai.WithNativeAsyncTools(true))
	gt.NoError(t, err).Required()
	asynctest.RunRealAPIScenario(t, client)
}
