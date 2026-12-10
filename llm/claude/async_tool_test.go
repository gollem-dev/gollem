package claude_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/internal/asynctest"
	"github.com/gollem-dev/gollem/llm/claude"
	"github.com/m-mizutani/gt"
)

// asyncServer is a fake Messages API. Each request is answered by turn with the
// content blocks of the response; the request bodies are kept for assertions.
// It answers streaming requests with server-sent events built from the same
// blocks, and GET /v1/models/{id} with the given async_tools capability.
type asyncServer struct {
	t      *testing.T
	srv    *httptest.Server
	mu     sync.Mutex
	bodies []map[string]any
	turn   func(i int, body map[string]any) (content string, stopReason string)
	async  bool
}

func newAsyncServer(t *testing.T, asyncSupported bool, turn func(i int, body map[string]any) (string, string)) *asyncServer {
	s := &asyncServer{t: t, turn: turn, async: asyncSupported}
	s.srv = httptest.NewServer(http.HandlerFunc(s.handle))
	t.Cleanup(s.srv.Close)
	return s
}

func (s *asyncServer) handle(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet && strings.HasPrefix(r.URL.Path, "/v1/models/") {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"type":"model","id":"claude-test","display_name":"test","created_at":"2026-01-01T00:00:00Z","capabilities":{"async_tools":{"supported":%t}}}`, s.async)
		return
	}

	data, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	var body map[string]any
	if err := json.Unmarshal(data, &body); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	s.mu.Lock()
	i := len(s.bodies)
	s.bodies = append(s.bodies, body)
	s.mu.Unlock()

	content, stop := s.turn(i, body)

	if body["stream"] == true {
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w, content, stop)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = fmt.Fprintf(w, `{"id":"msg_%d","type":"message","role":"assistant","model":"claude-test","content":%s,"stop_reason":%q,"usage":{"input_tokens":10,"output_tokens":5}}`, i, content, stop)
}

// writeSSE writes the content blocks as a Messages API event stream.
func writeSSE(w http.ResponseWriter, content, stop string) {
	var blocks []map[string]any
	_ = json.Unmarshal([]byte(content), &blocks)
	send := func(event, data string) {
		_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, data)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	}
	send("message_start", `{"type":"message_start","message":{"id":"msg_s","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":10,"output_tokens":0}}}`)
	for i, b := range blocks {
		switch b["type"] {
		case "text":
			text, _ := json.Marshal(b["text"])
			send("content_block_start", fmt.Sprintf(`{"type":"content_block_start","index":%d,"content_block":{"type":"text","text":""}}`, i))
			send("content_block_delta", fmt.Sprintf(`{"type":"content_block_delta","index":%d,"delta":{"type":"text_delta","text":%s}}`, i, text))
		case "tool_use":
			input, _ := json.Marshal(b["input"])
			// The arguments arrive in two fragments.
			half := len(input) / 2
			first, _ := json.Marshal(string(input[:half]))
			second, _ := json.Marshal(string(input[half:]))
			send("content_block_start", fmt.Sprintf(`{"type":"content_block_start","index":%d,"content_block":{"type":"tool_use","id":%q,"name":%q,"input":{}}}`, i, b["id"], b["name"]))
			send("content_block_delta", fmt.Sprintf(`{"type":"content_block_delta","index":%d,"delta":{"type":"input_json_delta","partial_json":%s}}`, i, first))
			send("content_block_delta", fmt.Sprintf(`{"type":"content_block_delta","index":%d,"delta":{"type":"input_json_delta","partial_json":%s}}`, i, second))
		}
		send("content_block_stop", fmt.Sprintf(`{"type":"content_block_stop","index":%d}`, i))
	}
	send("message_delta", fmt.Sprintf(`{"type":"message_delta","delta":{"stop_reason":%q},"usage":{"output_tokens":5}}`, stop))
	send("message_stop", `{"type":"message_stop"}`)
}

func (s *asyncServer) body(i int) map[string]any {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.bodies[i]
}

func (s *asyncServer) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.bodies)
}

// lastUserContent returns the content blocks of the last message of a request.
func lastUserContent(t *testing.T, body map[string]any) []map[string]any {
	t.Helper()
	messages := body["messages"].([]any)
	last := messages[len(messages)-1].(map[string]any)
	gt.Equal(t, last["role"], any("user"))
	var out []map[string]any
	for _, c := range last["content"].([]any) {
		out = append(out, c.(map[string]any))
	}
	return out
}

func resultText(t *testing.T, block map[string]any) string {
	t.Helper()
	switch c := block["content"].(type) {
	case string:
		return c
	case []any:
		return c[0].(map[string]any)["text"].(string)
	}
	t.Fatalf("tool_result has no content: %v", block)
	return ""
}

func toolNames(body map[string]any) []string {
	var names []string
	for _, tool := range body["tools"].([]any) {
		names = append(names, tool.(map[string]any)["name"].(string))
	}
	return names
}

func newAsyncClient(t *testing.T, srv *asyncServer, opts ...claude.Option) *claude.Client {
	t.Helper()
	opts = append([]claude.Option{claude.WithBaseURL(srv.srv.URL), claude.WithModel("claude-test"), claude.WithMaxTokens(100)}, opts...)
	client, err := claude.New(context.Background(), "test-key", opts...)
	gt.NoError(t, err).Required()
	return client
}

// TestAsyncToolAcceptanceClaude runs the acceptance scenario against the
// Messages API wire format. Claude receives a running result for the slow
// lookup, keeps working and calls the analysis, whose result arrives first;
// the lookup's final result arrives later on its original tool_use_id,
// together with the answer to Claude's wait call.
func TestAsyncToolAcceptanceClaude(t *testing.T) {
	for _, mode := range []gollem.ResponseMode{gollem.ResponseModeBlocking, gollem.ResponseModeStreaming} {
		t.Run(string(mode), func(t *testing.T) {
			lookup := asynctest.NewBarrierTool("lookup", map[string]any{"price": "42"})
			analyze := asynctest.NewQuickTool("analyze", map[string]any{"trend": "up"})

			srv := newAsyncServer(t, true, func(i int, body map[string]any) (string, string) {
				switch i {
				case 0:
					// The wait tool is declared first, with its fixed type and name.
					tools := body["tools"].([]any)
					gt.Equal(t, tools[0], any(map[string]any{"type": "wait_20261101", "name": "wait"}))
					return `[{"type":"tool_use","id":"toolu_A","name":"lookup","input":{"query":"widget"}}]`, "tool_use"
				case 1:
					lookup.WaitStarted(t)
					gt.False(t, lookup.Done())
					blocks := lastUserContent(t, body)
					gt.A(t, blocks).Length(1)
					gt.Equal(t, blocks[0]["type"], any("tool_result"))
					gt.Equal(t, blocks[0]["tool_use_id"], any("toolu_A"))
					gt.Equal(t, blocks[0]["status"], any("running"))
					// status and is_error are never sent together.
					_, hasIsError := blocks[0]["is_error"]
					gt.False(t, hasIsError)
					return `[{"type":"text","text":"Analyzing meanwhile."},{"type":"tool_use","id":"toolu_B","name":"analyze","input":{"query":"widget"}}]`, "tool_use"
				case 2:
					gt.False(t, lookup.Done())
					blocks := lastUserContent(t, body)
					gt.A(t, blocks).Length(1)
					gt.Equal(t, blocks[0]["tool_use_id"], any("toolu_B"))
					gt.True(t, strings.Contains(resultText(t, blocks[0]), `"trend":"up"`))
					_, hasStatus := blocks[0]["status"]
					gt.False(t, hasStatus)
					lookup.Release()
					return `[{"type":"tool_use","id":"toolu_W","name":"wait","input":{}}]`, "tool_use"
				case 3:
					blocks := lastUserContent(t, body)
					gt.A(t, blocks).Length(2)
					// The late result keeps the original tool_use_id and is final.
					gt.Equal(t, blocks[0]["tool_use_id"], any("toolu_A"))
					gt.True(t, strings.Contains(resultText(t, blocks[0]), `"price":"42"`))
					_, hasStatus := blocks[0]["status"]
					gt.False(t, hasStatus)
					// The wait call is answered with the recommended text.
					gt.Equal(t, blocks[1]["tool_use_id"], any("toolu_W"))
					gt.Equal(t, resultText(t, blocks[1]), "A result arrived.")

					// The running result is still in the conversation.
					messages := body["messages"].([]any)
					gt.A(t, messages).Length(7)
					first := messages[2].(map[string]any)["content"].([]any)[0].(map[string]any)
					gt.Equal(t, first["status"], any("running"))
					return `[{"type":"text","text":"Price 42, trend up."}]`, "end_turn"
				}
				t.Fatalf("unexpected request %d", i)
				return "", ""
			})

			agent := gollem.New(newAsyncClient(t, srv),
				gollem.WithTools(lookup, analyze),
				gollem.WithAsyncTools("lookup"),
				gollem.WithAsyncToolMode(gollem.AsyncToolModeNative),
				gollem.WithResponseMode(mode),
			)
			resp, err := agent.Execute(context.Background(), gollem.Text("price and trend of widget"))
			gt.NoError(t, err)
			gt.Equal(t, strings.Join(resp.Texts, ""), "Price 42, trend up.")
			gt.Equal(t, srv.count(), 4)
			gt.Equal(t, lookup.Calls(), 1)
			gt.Equal(t, analyze.Calls(), 1)
		})
	}
}

func TestAsyncToolClaudeLateResultAfterEndTurn(t *testing.T) {
	lookup := asynctest.NewBarrierTool("lookup", map[string]any{"price": "42"})

	srv := newAsyncServer(t, true, func(i int, body map[string]any) (string, string) {
		switch i {
		case 0:
			return `[{"type":"tool_use","id":"toolu_A","name":"lookup","input":{}}]`, "tool_use"
		case 1:
			lookup.WaitStarted(t)
			lookup.Release()
			// Claude ends its turn while the call is running.
			return `[{"type":"text","text":"The lookup is running."}]`, "end_turn"
		case 2:
			messages := body["messages"].([]any)
			// The late result follows Claude's end_turn response.
			gt.Equal(t, messages[len(messages)-2].(map[string]any)["role"], any("assistant"))
			blocks := lastUserContent(t, body)
			gt.A(t, blocks).Length(1)
			gt.Equal(t, blocks[0]["tool_use_id"], any("toolu_A"))
			_, hasStatus := blocks[0]["status"]
			gt.False(t, hasStatus)
			return `[{"type":"text","text":"The price is 42."}]`, "end_turn"
		}
		t.Fatalf("unexpected request %d", i)
		return "", ""
	})

	agent := gollem.New(newAsyncClient(t, srv),
		gollem.WithTools(lookup),
		gollem.WithAsyncTools("lookup"),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("price"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "The price is 42.")
}

type failingTool struct{}

func (failingTool) Spec() gollem.ToolSpec {
	return gollem.ToolSpec{Name: "build", Description: "builds"}
}

func (failingTool) Run(ctx context.Context, args map[string]any) (map[string]any, error) {
	return nil, fmt.Errorf("compile error in main.go")
}

func TestAsyncToolClaudeFailedLateResult(t *testing.T) {
	srv := newAsyncServer(t, true, func(i int, body map[string]any) (string, string) {
		switch i {
		case 0:
			return `[{"type":"tool_use","id":"toolu_A","name":"build","input":{}}]`, "tool_use"
		case 1:
			blocks := lastUserContent(t, body)
			if blocks[0]["status"] == "running" {
				return `[{"type":"tool_use","id":"toolu_W","name":"wait","input":{"timeout_seconds":30}}]`, "tool_use"
			}
			// The call failed before its first result was sent: the failure
			// is the first and only result.
			gt.Equal(t, blocks[0]["is_error"], any(true))
			return `[{"type":"text","text":"The build failed."}]`, "end_turn"
		case 2:
			blocks := lastUserContent(t, body)
			gt.Equal(t, blocks[0]["tool_use_id"], any("toolu_A"))
			// A failed final result is sent with is_error and no status.
			gt.Equal(t, blocks[0]["is_error"], any(true))
			_, hasStatus := blocks[0]["status"]
			gt.False(t, hasStatus)
			gt.True(t, strings.Contains(resultText(t, blocks[0]), "compile error"))
			return `[{"type":"text","text":"The build failed."}]`, "end_turn"
		}
		t.Fatalf("unexpected request %d", i)
		return "", ""
	})

	agent := gollem.New(newAsyncClient(t, srv),
		gollem.WithTools(failingTool{}),
		gollem.WithAsyncTools("build"),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("build"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "The build failed.")
}

func TestAsyncToolClaudeWaitAnswers(t *testing.T) {
	session := func(t *testing.T) gollem.AsyncToolSession {
		srv := newAsyncServer(t, true, nil)
		client := newAsyncClient(t, srv)
		s, err := client.NewSession(context.Background(),
			gollem.WithSessionTools(asynctest.NewQuickTool("lookup", nil)),
			gollem.WithSessionAsyncTools("lookup"))
		gt.NoError(t, err).Required()
		return s.(gollem.AsyncToolSession)
	}
	s := session(t)

	wait := call("toolu_W", "wait", map[string]any{"timeout_seconds": json.Number("120")})
	only := &gollem.Response{FunctionCalls: []*gollem.FunctionCall{wait}}
	w := s.AsyncToolWait(wait, only)
	gt.V(t, w).NotNil().Required()
	gt.True(t, w.Hold)
	gt.Equal(t, w.Timeout.Seconds(), 120.0)

	// A wait call next to another call is not held.
	mixed := &gollem.Response{FunctionCalls: []*gollem.FunctionCall{wait, call("toolu_X", "lookup", nil)}}
	gt.False(t, s.AsyncToolWait(wait, mixed).Hold)
	// Other calls are not wait calls.
	gt.V(t, s.AsyncToolWait(call("toolu_X", "lookup", nil), mixed)).Nil()

	answer := func(r gollem.AsyncToolWaitResult) string {
		return s.AsyncToolWaitResult(w, r).Data["content"].(string)
	}
	gt.Equal(t, answer(gollem.AsyncToolWaitResult{Delivered: []string{"toolu_A"}}), "A result arrived.")
	gt.Equal(t, answer(gollem.AsyncToolWaitResult{Running: []string{"toolu_A"}, Waited: 600_000_000_000}), "No news. The wait ended after 600 seconds.")
	gt.Equal(t, answer(gollem.AsyncToolWaitResult{}), "No call is running.")
}

func call(id, name string, args map[string]any) *gollem.FunctionCall {
	if args == nil {
		args = map[string]any{}
	}
	return &gollem.FunctionCall{ID: id, Name: name, Arguments: args}
}

func TestAsyncToolClaudeCapability(t *testing.T) {
	type testCase struct {
		supported bool
		opts      []claude.Option
		mode      gollem.AsyncToolMode
		wantErr   error
		wantWait  bool
	}

	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			srv := newAsyncServer(t, tc.supported, func(i int, body map[string]any) (string, string) {
				return `[{"type":"text","text":"ok"}]`, "end_turn"
			})
			agent := gollem.New(newAsyncClient(t, srv, tc.opts...),
				gollem.WithTools(asynctest.NewQuickTool("lookup", nil)),
				gollem.WithAsyncTools("lookup"),
				gollem.WithAsyncToolMode(tc.mode),
			)
			_, err := agent.Execute(context.Background(), gollem.Text("hi"))
			if tc.wantErr != nil {
				gt.Error(t, err).Is(tc.wantErr)
				return
			}
			gt.NoError(t, err)
			names := toolNames(srv.body(0))
			gt.Equal(t, names[0] == "wait", tc.wantWait)
			// Without native support, the agent's emulation adds its task tools.
			hasEmulated := false
			for _, n := range names {
				if n == "wait_for_tasks" {
					hasEmulated = true
				}
			}
			gt.Equal(t, hasEmulated, !tc.wantWait)
		}
	}

	t.Run("models API reports support", runTest(testCase{supported: true, mode: gollem.AsyncToolModeAuto, wantWait: true}))
	t.Run("models API reports no support", runTest(testCase{supported: false, mode: gollem.AsyncToolModeAuto}))
	t.Run("native required but unsupported", runTest(testCase{supported: false, mode: gollem.AsyncToolModeNative, wantErr: gollem.ErrAsyncToolUnsupported}))
	t.Run("explicit option overrides the models API", runTest(testCase{
		supported: false, mode: gollem.AsyncToolModeNative, opts: []claude.Option{claude.WithNativeAsyncTools(true)}, wantWait: true,
	}))
	t.Run("explicit option disables native", runTest(testCase{
		supported: true, mode: gollem.AsyncToolModeAuto, opts: []claude.Option{claude.WithNativeAsyncTools(false)},
	}))
}

func TestAsyncToolClaudeCustomWaitToolConflict(t *testing.T) {
	srv := newAsyncServer(t, true, nil)
	agent := gollem.New(newAsyncClient(t, srv),
		gollem.WithTools(asynctest.NewQuickTool("lookup", nil), asynctest.NewQuickTool("wait", nil)),
		gollem.WithAsyncTools("lookup"),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("hi"))
	gt.Error(t, err).Is(gollem.ErrToolNameConflict)
}

func TestAsyncToolClaudeHistoryKeepsRunningResult(t *testing.T) {
	lookup := asynctest.NewBarrierTool("lookup", map[string]any{"price": "42"})
	srv := newAsyncServer(t, true, func(i int, body map[string]any) (string, string) {
		switch i {
		case 0:
			return `[{"type":"tool_use","id":"toolu_A","name":"lookup","input":{}}]`, "tool_use"
		case 1:
			lookup.WaitStarted(t)
			lookup.Release()
			return `[{"type":"tool_use","id":"toolu_W","name":"wait","input":{}}]`, "tool_use"
		case 2:
			return `[{"type":"text","text":"42"}]`, "end_turn"
		case 3:
			// A new session restored from the history keeps declaring the
			// wait tool and sends the running result unchanged.
			gt.Equal(t, toolNames(body)[0], "wait")
			messages := body["messages"].([]any)
			first := messages[2].(map[string]any)["content"].([]any)[0].(map[string]any)
			gt.Equal(t, first["status"], any("running"))
			return `[{"type":"text","text":"still 42"}]`, "end_turn"
		}
		t.Fatalf("unexpected request %d", i)
		return "", ""
	})

	client := newAsyncClient(t, srv)
	agent := gollem.New(client,
		gollem.WithTools(lookup),
		gollem.WithAsyncTools("lookup"),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("price"))
	gt.NoError(t, err)

	history, err := agent.Session().History()
	gt.NoError(t, err)
	data, err := json.Marshal(history)
	gt.NoError(t, err)
	var restored gollem.History
	gt.NoError(t, json.Unmarshal(data, &restored))

	// The serialized history records the running result.
	running := 0
	for _, msg := range restored.Messages {
		for _, c := range msg.Contents {
			if c.Type == gollem.MessageContentTypeToolResponse {
				r, err := c.GetToolResponseContent()
				gt.NoError(t, err)
				if r.Running {
					running++
					gt.Equal(t, r.ToolCallID, "toolu_A")
				}
			}
		}
	}
	gt.Equal(t, running, 1)

	// Restore without asynchronous tools: the wait tool is still declared.
	session, err := client.NewSession(context.Background(),
		gollem.WithSessionTools(lookup),
		gollem.WithSessionHistory(&restored))
	gt.NoError(t, err)
	_, err = session.Generate(context.Background(), []gollem.Input{gollem.Text("again")})
	gt.NoError(t, err)
}

func TestAsyncToolVertexRequiresExplicitOptIn(t *testing.T) {
	ctx := context.Background()
	// Claude on Vertex AI has no Models API to report the capability.
	off := claude.NewConfiguredVertexClient()
	supported, err := off.NativeAsyncTools(ctx)
	gt.NoError(t, err)
	gt.False(t, supported)

	on := claude.NewConfiguredVertexClient(claude.WithVertexNativeAsyncTools(true))
	supported, err = on.NativeAsyncTools(ctx)
	gt.NoError(t, err)
	gt.True(t, supported)

	session, err := on.NewSession(ctx,
		gollem.WithSessionTools(asynctest.NewQuickTool("lookup", nil)),
		gollem.WithSessionAsyncTools("lookup"))
	gt.NoError(t, err)
	_, ok := session.(gollem.AsyncToolSession)
	gt.True(t, ok)
}

// TestAsyncToolClaudeRealAPI runs the acceptance scenario against the real
// Messages API. It runs only when TEST_CLAUDE_API_KEY and
// TEST_CLAUDE_ASYNC_MODEL (a model with async tool support) are set.
func TestAsyncToolClaudeRealAPI(t *testing.T) {
	apiKey, ok := os.LookupEnv("TEST_CLAUDE_API_KEY")
	if !ok {
		t.Skip("TEST_CLAUDE_API_KEY is not set")
	}
	model, ok := os.LookupEnv("TEST_CLAUDE_ASYNC_MODEL")
	if !ok {
		t.Skip("TEST_CLAUDE_ASYNC_MODEL is not set")
	}
	client, err := claude.New(context.Background(), apiKey, claude.WithModel(model))
	gt.NoError(t, err).Required()
	asynctest.RunRealAPIScenario(t, client)
}
