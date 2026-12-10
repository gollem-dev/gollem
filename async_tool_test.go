package gollem_test

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/mock"
	"github.com/m-mizutani/gt"
)

// asyncTestTimeout bounds every blocking step of the asynchronous tool tests, so a
// regression fails the test instead of hanging it.
const asyncTestTimeout = 10 * time.Second

// barrierTool is a tool that blocks until the test releases it. It reports
// each start on started, so a test can tell that the tool is running without
// sleeping.
type barrierTool struct {
	name    string
	release chan struct{}
	started chan string
	result  map[string]any
	err     error
	calls   atomic.Int32
	// ignoreCtx makes Run wait for release even after its context ends.
	ignoreCtx bool
	// cancelled receives ctx.Err() when Run returns because its context ended.
	cancelled chan error
}

func newBarrierTool(name string, result map[string]any) *barrierTool {
	return &barrierTool{
		name:      name,
		release:   make(chan struct{}),
		started:   make(chan string, 16),
		result:    result,
		cancelled: make(chan error, 16),
	}
}

func (t *barrierTool) Spec() gollem.ToolSpec {
	return gollem.ToolSpec{
		Name:        t.name,
		Description: "a tool that waits for the test",
		Parameters: map[string]*gollem.Parameter{
			"q": {Type: gollem.TypeString, Description: "query"},
		},
	}
}

func (t *barrierTool) Run(ctx context.Context, args map[string]any) (map[string]any, error) {
	t.calls.Add(1)
	t.started <- t.name
	if t.ignoreCtx {
		<-t.release
		return t.result, t.err
	}
	select {
	case <-t.release:
		return t.result, t.err
	case <-ctx.Done():
		t.cancelled <- ctx.Err()
		return nil, ctx.Err()
	}
}

// quickTool returns at once.
type quickTool struct {
	name   string
	result map[string]any
	calls  atomic.Int32
}

func (t *quickTool) Spec() gollem.ToolSpec {
	return gollem.ToolSpec{Name: t.name, Description: "a tool that returns at once"}
}

func (t *quickTool) Run(ctx context.Context, args map[string]any) (map[string]any, error) {
	t.calls.Add(1)
	return t.result, nil
}

func waitStarted(t *testing.T, ch <-chan string) string {
	t.Helper()
	select {
	case name := <-ch:
		return name
	case <-time.After(asyncTestTimeout):
		t.Fatal("tool did not start")
		return ""
	}
}

// nativeClient is an LLMClient that reports native asynchronous tool support
// and returns the given session.
type nativeClient struct {
	*mock.LLMClientMock
	supported bool
	options   []gollem.SessionOption
}

func (c *nativeClient) NativeAsyncTools(ctx context.Context) (bool, error) {
	return c.supported, nil
}

func newNativeClient(session gollem.Session) *nativeClient {
	c := &nativeClient{supported: true}
	c.LLMClientMock = &mock.LLMClientMock{
		NewSessionFunc: func(ctx context.Context, options ...gollem.SessionOption) (gollem.Session, error) {
			c.options = options
			return session, nil
		},
	}
	return c
}

// scriptedSession records the input of every request and answers with gen.
// As a native session it follows the rules of the Claude protocol: the wait
// tool is named "wait" and is held only when it is the only call.
type scriptedSession struct {
	mu       sync.Mutex
	inputs   [][]gollem.Input
	appended []*gollem.History
	gen      func(turn int, input []gollem.Input) (*gollem.Response, error)
	// noRunningResult makes the native session follow providers that send no
	// running result (OpenAI, Gemini) instead of Claude.
	noRunningResult bool
}

func (s *scriptedSession) generate(ctx context.Context, input []gollem.Input) (*gollem.Response, error) {
	s.mu.Lock()
	turn := len(s.inputs)
	s.inputs = append(s.inputs, input)
	s.mu.Unlock()
	return s.gen(turn, input)
}

func (s *scriptedSession) turnInputs(turn int) []gollem.Input {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.inputs[turn]
}

func (s *scriptedSession) turnCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.inputs)
}

func (s *scriptedSession) native() *mock.AsyncToolSessionMock {
	return &mock.AsyncToolSessionMock{
		GenerateFunc: func(ctx context.Context, input []gollem.Input, opts ...gollem.GenerateOption) (*gollem.Response, error) {
			return s.generate(ctx, input)
		},
		HistoryFunc: func() (*gollem.History, error) {
			return &gollem.History{Version: gollem.HistoryVersion}, nil
		},
		AppendHistoryFunc: func(h *gollem.History) error {
			s.mu.Lock()
			defer s.mu.Unlock()
			s.appended = append(s.appended, h)
			return nil
		},
		IsAsyncToolCallFunc:             func(call *gollem.FunctionCall) bool { return true },
		AsyncToolNeedsRunningResultFunc: func() bool { return !s.noRunningResult },
		AsyncToolWaitFunc: func(call *gollem.FunctionCall, resp *gollem.Response) *gollem.AsyncToolWait {
			if call.Name != "wait" {
				return nil
			}
			w := &gollem.AsyncToolWait{Call: call, Hold: len(resp.FunctionCalls) == 1}
			if ids, ok := call.Arguments["ids"].([]string); ok {
				w.CallIDs = ids
			}
			return w
		},
		AsyncToolWaitResultFunc: func(w *gollem.AsyncToolWait, r gollem.AsyncToolWaitResult) gollem.FunctionResponse {
			return gollem.FunctionResponse{
				ID:   w.Call.ID,
				Name: w.Call.Name,
				Data: map[string]any{"delivered": r.Delivered, "running": r.Running},
			}
		},
	}
}

func (s *scriptedSession) plain() *mock.SessionMock {
	return &mock.SessionMock{
		GenerateFunc: func(ctx context.Context, input []gollem.Input, opts ...gollem.GenerateOption) (*gollem.Response, error) {
			return s.generate(ctx, input)
		},
		HistoryFunc: func() (*gollem.History, error) {
			return &gollem.History{Version: gollem.HistoryVersion}, nil
		},
		AppendHistoryFunc: func(h *gollem.History) error { return nil },
	}
}

func call(id, name string) *gollem.FunctionCall {
	return &gollem.FunctionCall{ID: id, Name: name, Arguments: map[string]any{}}
}

func textResponse(text string) *gollem.Response {
	return &gollem.Response{Texts: []string{text}}
}

func callResponse(calls ...*gollem.FunctionCall) *gollem.Response {
	return &gollem.Response{FunctionCalls: calls}
}

func functionResponses(inputs []gollem.Input) []gollem.FunctionResponse {
	var out []gollem.FunctionResponse
	for _, in := range inputs {
		if fr, ok := in.(gollem.FunctionResponse); ok {
			out = append(out, fr)
		}
	}
	return out
}

func TestAsyncToolModeSelection(t *testing.T) {
	type testCase struct {
		mode       gollem.AsyncToolMode
		supported  bool
		implements bool
		wantErr    error
		wantNative bool
	}

	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
				return textResponse("done"), nil
			}}
			var session gollem.Session = script.plain()
			if tc.implements {
				session = script.native()
			}
			client := newNativeClient(session)
			client.supported = tc.supported

			agent := gollem.New(client,
				gollem.WithTools(&quickTool{name: "slow"}),
				gollem.WithAsyncTools("slow"),
				gollem.WithAsyncToolMode(tc.mode),
			)
			_, err := agent.Execute(context.Background(), gollem.Text("hi"))
			if tc.wantErr != nil {
				gt.Error(t, err).Is(tc.wantErr)
				return
			}
			gt.NoError(t, err)

			cfg := gollem.NewSessionConfig(client.options...)
			gt.Equal(t, cfg.IsAsyncTool("slow"), tc.wantNative)
			names := map[string]bool{}
			for _, tool := range cfg.Tools() {
				names[tool.Spec().Name] = true
			}
			// Emulated mode adds the task tools; native mode does not.
			gt.Equal(t, names["wait_for_tasks"], !tc.wantNative)
			gt.Equal(t, names["get_task_status"], !tc.wantNative)
			gt.Equal(t, names["cancel_task"], !tc.wantNative)
		}
	}

	t.Run("auto uses native when supported", runTest(testCase{
		mode: gollem.AsyncToolModeAuto, supported: true, implements: true, wantNative: true,
	}))
	t.Run("auto falls back to emulation", runTest(testCase{
		mode: gollem.AsyncToolModeAuto, supported: false,
	}))
	t.Run("native fails when unsupported", runTest(testCase{
		mode: gollem.AsyncToolModeNative, supported: false, wantErr: gollem.ErrAsyncToolUnsupported,
	}))
	t.Run("native fails when the session does not implement the protocol", runTest(testCase{
		mode: gollem.AsyncToolModeNative, supported: true, implements: false, wantErr: gollem.ErrAsyncToolUnsupported,
	}))
	t.Run("emulated ignores native support", runTest(testCase{
		mode: gollem.AsyncToolModeEmulated, supported: true, implements: true,
	}))
}

func TestAsyncToolsDisabledKeepsSynchronousBehavior(t *testing.T) {
	tool := &quickTool{name: "slow", result: map[string]any{"v": 1}}
	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		if turn == 0 {
			return callResponse(call("c1", "slow")), nil
		}
		return textResponse("done"), nil
	}}
	client := newNativeClient(script.native())

	agent := gollem.New(client,
		gollem.WithTools(tool),
		gollem.WithAsyncTools("slow"),
		gollem.WithAsyncToolMode(gollem.AsyncToolModeDisabled),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("hi"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "done")

	results := functionResponses(script.turnInputs(1))
	gt.A(t, results).Length(1)
	gt.False(t, results[0].Running)
	gt.Equal(t, fmt.Sprint(results[0].Data["v"]), "1")
	cfg := gollem.NewSessionConfig(client.options...)
	gt.False(t, cfg.IsAsyncTool("slow"))
}

func TestWithAsyncToolsUnknownName(t *testing.T) {
	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		return textResponse("done"), nil
	}}
	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(&quickTool{name: "slow"}),
		gollem.WithAsyncTools("missing"),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("hi"))
	gt.Error(t, err).Is(gollem.ErrInvalidParameter)
}

func TestAsyncToolModeUnknown(t *testing.T) {
	agent := gollem.New(newNativeClient(nil),
		gollem.WithTools(&quickTool{name: "slow"}),
		gollem.WithAsyncTools("slow"),
		gollem.WithAsyncToolMode("bogus"),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("hi"))
	gt.Error(t, err).Is(gollem.ErrInvalidParameter)
	gt.True(t, !errors.Is(err, gollem.ErrAsyncToolUnsupported))
}
