package gollem_test

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/mock"
	"github.com/gollem-dev/gollem/trace"
	"github.com/m-mizutani/gt"
)

// TestAsyncToolAcceptanceNative is the provider-independent acceptance
// scenario: a slow lookup (A) starts and stays blocked while the model keeps
// generating and calls an independent analysis (B). B's result reaches the
// model first; A is released afterwards and its result is delivered on its
// original call ID; the model then answers with both.
func TestAsyncToolAcceptanceNative(t *testing.T) {
	lookup := newBarrierTool("lookup", map[string]any{"price": "42"})
	analyze := &quickTool{name: "analyze", result: map[string]any{"trend": "up"}}

	var script *scriptedSession
	script = &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("call_A", "lookup")), nil
		case 1:
			// A is running and still blocked: the model is generating while
			// it runs.
			gt.Equal(t, waitStarted(t, lookup.started), "lookup")
			results := functionResponses(input)
			gt.A(t, results).Length(1)
			gt.Equal(t, results[0].ID, "call_A")
			gt.True(t, results[0].Running)
			return &gollem.Response{
				Texts:         []string{"Looking up the price; analyzing meanwhile."},
				FunctionCalls: []*gollem.FunctionCall{call("call_B", "analyze")},
			}, nil
		case 2:
			// B finished before A and its result is delivered.
			results := functionResponses(input)
			gt.A(t, results).Length(1)
			gt.Equal(t, results[0].ID, "call_B")
			gt.Equal(t, results[0].Data["trend"], any("up"))
			gt.N(t, lookup.calls.Load()).Equal(1)
			close(lookup.release)
			return callResponse(call("call_W", "wait")), nil
		case 3:
			results := functionResponses(input)
			gt.A(t, results).Length(2)
			// The late result precedes the answer to the wait call and keeps
			// the original call ID.
			gt.Equal(t, results[0].ID, "call_A")
			gt.False(t, results[0].Running)
			gt.Equal(t, results[0].Data["price"], any("42"))
			gt.Equal(t, results[1].ID, "call_W")
			gt.Equal(t, fmt.Sprint(results[1].Data["delivered"]), "[call_A]")
			return textResponse("Price 42, trend up."), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(lookup, analyze),
		gollem.WithAsyncTools("lookup"),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("price and trend"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "Price 42, trend up.")
	gt.Equal(t, script.turnCount(), 4)
}

func TestAsyncToolModelEndsTurnWithPendingCall(t *testing.T) {
	lookup := newBarrierTool("lookup", map[string]any{"price": "42"})

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("call_A", "lookup")), nil
		case 1:
			waitStarted(t, lookup.started)
			close(lookup.release)
			// The model ends its turn while A is running.
			return textResponse("I started the lookup."), nil
		case 2:
			results := functionResponses(input)
			gt.A(t, results).Length(1)
			gt.Equal(t, results[0].ID, "call_A")
			gt.False(t, results[0].Running)
			return textResponse("The price is 42."), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(lookup),
		gollem.WithAsyncTools("lookup"),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("price"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "The price is 42.")
}

// TestAsyncToolWithoutRunningResult covers providers that send no running
// result (OpenAI, Gemini): an asynchronous call has no result until its final
// one, and a response whose only calls are asynchronous ends the model's turn.
func TestAsyncToolWithoutRunningResult(t *testing.T) {
	t.Run("only asynchronous calls", func(t *testing.T) {
		lookup := newBarrierTool("lookup", map[string]any{"price": "42"})
		script := &scriptedSession{noRunningResult: true}
		script.gen = func(turn int, input []gollem.Input) (*gollem.Response, error) {
			switch turn {
			case 0:
				go func() {
					select {
					case <-lookup.started:
					case <-time.After(asyncTestTimeout):
						t.Errorf("lookup did not start")
					}
					close(lookup.release)
				}()
				return callResponse(call("call_A", "lookup")), nil
			case 1:
				// No request is sent until the result is ready, and the
				// request has the final result only.
				results := functionResponses(input)
				gt.A(t, results).Length(1)
				gt.Equal(t, results[0].ID, "call_A")
				gt.False(t, results[0].Running)
				gt.Equal(t, results[0].Data["price"], any("42"))
				return textResponse("The price is 42."), nil
			}
			t.Errorf("unexpected turn %d", turn)
			return textResponse(""), nil
		}

		agent := gollem.New(newNativeClient(script.native()),
			gollem.WithTools(lookup),
			gollem.WithAsyncTools("lookup"),
		)
		resp, err := agent.Execute(context.Background(), gollem.Text("price"))
		gt.NoError(t, err)
		gt.Equal(t, resp.String(), "The price is 42.")
		gt.Equal(t, script.turnCount(), 2)
	})

	t.Run("asynchronous and synchronous calls", func(t *testing.T) {
		lookup := newBarrierTool("lookup", map[string]any{"price": "42"})
		analyze := &quickTool{name: "analyze", result: map[string]any{"trend": "up"}}
		script := &scriptedSession{noRunningResult: true}
		script.gen = func(turn int, input []gollem.Input) (*gollem.Response, error) {
			switch turn {
			case 0:
				return callResponse(call("call_A", "lookup"), call("call_B", "analyze")), nil
			case 1:
				// Only the synchronous call has a result.
				results := functionResponses(input)
				gt.A(t, results).Length(1)
				gt.Equal(t, results[0].ID, "call_B")
				waitStarted(t, lookup.started)
				close(lookup.release)
				return textResponse("Trend is up."), nil
			case 2:
				results := functionResponses(input)
				gt.A(t, results).Length(1)
				gt.Equal(t, results[0].ID, "call_A")
				gt.False(t, results[0].Running)
				return textResponse("Price 42, trend up."), nil
			}
			t.Errorf("unexpected turn %d", turn)
			return textResponse(""), nil
		}

		agent := gollem.New(newNativeClient(script.native()),
			gollem.WithTools(lookup, analyze),
			gollem.WithAsyncTools("lookup"),
		)
		resp, err := agent.Execute(context.Background(), gollem.Text("price"))
		gt.NoError(t, err)
		gt.Equal(t, resp.String(), "Price 42, trend up.")
	})
}

func TestAsyncToolOutOfOrderCompletion(t *testing.T) {
	a := newBarrierTool("a", map[string]any{"v": "a"})
	b := newBarrierTool("b", map[string]any{"v": "b"})
	c := newBarrierTool("c", map[string]any{"v": "c"})

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("ca", "a"), call("cb", "b"), call("cc", "c")), nil
		case 1:
			// All three run at the same time.
			started := map[string]bool{}
			for i := 0; i < 3; i++ {
				started[waitStarted(t, a.started)] = true
			}
			gt.Equal(t, len(started), 3)
			results := functionResponses(input)
			gt.A(t, results).Length(3)
			for _, r := range results {
				gt.True(t, r.Running)
			}
			close(c.release)
			return callResponse(call("w1", "wait")), nil
		case 2:
			close(b.release)
			return callResponse(call("w2", "wait")), nil
		case 3:
			close(a.release)
			return callResponse(call("w3", "wait")), nil
		case 4:
			return textResponse("done"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}
	// All tools report on one channel so the test can count the starts.
	b.started = a.started
	c.started = a.started

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(a, b, c),
		gollem.WithAsyncTools("a", "b", "c"),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)

	var order []string
	for turn := 2; turn <= 4; turn++ {
		for _, r := range functionResponses(script.turnInputs(turn)) {
			if r.Name != "wait" {
				order = append(order, r.ID)
			}
		}
	}
	gt.A(t, order).Equal([]string{"cc", "cb", "ca"})
}

func TestAsyncToolWaitForSelectedCalls(t *testing.T) {
	slow := newBarrierTool("slow", map[string]any{"v": "slow"})
	fast := newBarrierTool("fast", map[string]any{"v": "fast"})
	fast.started = slow.started

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("cs", "slow"), call("cf", "fast")), nil
		case 1:
			waitStarted(t, slow.started)
			waitStarted(t, slow.started)
			close(fast.release)
			w := call("w1", "wait")
			w.Arguments["ids"] = []string{"cf"}
			return callResponse(w), nil
		case 2:
			// The wait for "cf" ended although "cs" is still blocked.
			results := functionResponses(input)
			gt.A(t, results).Length(2)
			gt.Equal(t, results[0].ID, "cf")
			gt.Equal(t, fmt.Sprint(results[1].Data["running"]), "[cs]")
			close(slow.release)
			return textResponse("fast done"), nil
		case 3:
			results := functionResponses(input)
			gt.A(t, results).Length(1)
			gt.Equal(t, results[0].ID, "cs")
			return textResponse("all done"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(slow, fast),
		gollem.WithAsyncTools("slow", "fast"),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "all done")
}

func TestAsyncToolWaitWithoutRunningCall(t *testing.T) {
	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("w1", "wait")), nil
		case 1:
			results := functionResponses(input)
			gt.A(t, results).Length(1)
			gt.Equal(t, results[0].ID, "w1")
			gt.Equal(t, fmt.Sprint(results[0].Data["running"]), "[]")
			return textResponse("nothing to wait for"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(&quickTool{name: "slow"}),
		gollem.WithAsyncTools("slow"),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
}

func TestAsyncToolWaitTimeout(t *testing.T) {
	slow := newBarrierTool("slow", map[string]any{"v": "slow"})

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("cs", "slow")), nil
		case 1:
			waitStarted(t, slow.started)
			return callResponse(call("w1", "wait")), nil
		case 2:
			// The hold limit passed: only the wait answer, still running.
			results := functionResponses(input)
			gt.A(t, results).Length(1)
			gt.Equal(t, results[0].ID, "w1")
			gt.Equal(t, fmt.Sprint(results[0].Data["running"]), "[cs]")
			close(slow.release)
			return textResponse("still waiting"), nil
		case 3:
			gt.Equal(t, functionResponses(input)[0].ID, "cs")
			return textResponse("done"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(slow),
		gollem.WithAsyncTools("slow"),
		gollem.WithAsyncToolMaxWait(10*time.Millisecond),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
}

func TestAsyncToolWaitIsNotHeldWithOtherCalls(t *testing.T) {
	slow := newBarrierTool("slow", map[string]any{"v": "slow"})
	quick := &quickTool{name: "quick", result: map[string]any{"v": "q"}}

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("cs", "slow")), nil
		case 1:
			waitStarted(t, slow.started)
			// A wait together with another call is answered at once.
			return callResponse(call("cq", "quick"), call("w1", "wait")), nil
		case 2:
			results := functionResponses(input)
			gt.A(t, results).Length(2)
			gt.Equal(t, results[0].ID, "cq")
			gt.Equal(t, results[1].ID, "w1")
			close(slow.release)
			return textResponse("waiting"), nil
		case 3:
			return textResponse("done"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(slow, quick),
		gollem.WithAsyncTools("slow"),
		// A hold would block the test far longer than this.
		gollem.WithAsyncToolMaxWait(time.Hour),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
}

func TestAsyncToolImmediateCompletionDeliveredOnce(t *testing.T) {
	quick := &quickTool{name: "quick", result: map[string]any{"v": "q"}}

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("cq", "quick")), nil
		case 1:
			return textResponse("maybe done"), nil
		case 2:
			return textResponse("done"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(quick),
		gollem.WithAsyncTools("quick"),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)

	// Whether the call finished before its first result was sent or not, the
	// final result reaches the model exactly once.
	finals := 0
	for turn := 0; turn < script.turnCount(); turn++ {
		for _, r := range functionResponses(script.turnInputs(turn)) {
			if r.ID == "cq" && !r.Running {
				finals++
			}
		}
	}
	gt.Equal(t, finals, 1)
	gt.N(t, quick.calls.Load()).Equal(1)
}

func TestAsyncToolCompletionDuringInference(t *testing.T) {
	slow := newBarrierTool("slow", map[string]any{"v": "slow"})
	quick := &quickTool{name: "quick", result: map[string]any{"v": "q"}}
	done := make(chan struct{})

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("cs", "slow")), nil
		case 1:
			waitStarted(t, slow.started)
			// The call finishes while the model is generating.
			close(slow.release)
			<-done
			return callResponse(call("cq", "quick")), nil
		case 2:
			// The late result is delivered at the next boundary, next to the
			// synchronous result, without a wait call.
			results := functionResponses(input)
			gt.A(t, results).Length(2)
			gt.Equal(t, results[0].ID, "cq")
			gt.Equal(t, results[1].ID, "cs")
			return textResponse("done"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	// The runtime reports the completion after it has recorded the result,
	// so the model's turn ends only once the result is ready.
	rec := &completionHandler{Recorder: trace.New(), done: done}
	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(slow, quick),
		gollem.WithAsyncTools("slow"),
		gollem.WithTrace(rec),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
}

// completionHandler closes done when an asynchronous call completes.
type completionHandler struct {
	*trace.Recorder
	done chan struct{}
	once sync.Once
}

func (h *completionHandler) AddEvent(ctx context.Context, kind string, data any) {
	h.Recorder.AddEvent(ctx, kind, data)
	if ev, ok := data.(gollem.AsyncToolEvent); ok && ev.Event == "completed" {
		h.once.Do(func() { close(h.done) })
	}
}

func TestAsyncToolMiddlewareAndTrace(t *testing.T) {
	slow := newBarrierTool("slow", map[string]any{"v": "slow"})
	var middlewareCalls atomic.Int32

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("cs", "slow")), nil
		case 1:
			waitStarted(t, slow.started)
			close(slow.release)
			return callResponse(call("w1", "wait")), nil
		case 2:
			return textResponse("done"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	rec := trace.New()
	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(slow),
		gollem.WithAsyncTools("slow"),
		gollem.WithToolMiddleware(func(next gollem.ToolHandler) gollem.ToolHandler {
			return func(ctx context.Context, req *gollem.ToolExecRequest) (*gollem.ToolExecResponse, error) {
				middlewareCalls.Add(1)
				return next(ctx, req)
			}
		}),
		gollem.WithTrace(rec),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
	gt.N(t, middlewareCalls.Load()).Equal(1)

	root := rec.Trace().RootSpan
	var toolSpans int
	events := map[string]int{}
	var walk func(s *trace.Span)
	walk = func(s *trace.Span) {
		if s.Kind == trace.SpanKindToolExec && s.ToolExec != nil && s.ToolExec.ToolName == "slow" {
			toolSpans++
			// The span ends when the call finishes, not when it is dispatched.
			gt.Equal(t, fmt.Sprint(s.ToolExec.Result["v"]), "slow")
		}
		if s.Kind == trace.SpanKindEvent && s.Event != nil && s.Event.Kind == gollem.AsyncToolEventKind {
			ev := s.Event.Data.(gollem.AsyncToolEvent)
			events[ev.Event]++
			gt.Equal(t, ev.Mode, gollem.AsyncToolModeNative)
		}
		for _, c := range s.Children {
			walk(c)
		}
	}
	walk(root)
	gt.Equal(t, toolSpans, 1)
	gt.Equal(t, events["started"], 1)
	gt.Equal(t, events["running"], 1)
	gt.Equal(t, events["completed"], 1)
	gt.Equal(t, events["result_delivered"], 1)
	gt.Equal(t, events["wait"], 1)
}

func TestAsyncToolErrorsAndPanics(t *testing.T) {
	failing := newBarrierTool("failing", nil)
	failing.err = fmt.Errorf("backend down")
	close(failing.release)
	panicking := &panicTool{}

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("cf", "failing"), call("cp", "panicking")), nil
		case 1, 2:
			return callResponse(call(fmt.Sprintf("w%d", turn), "wait")), nil
		case 3:
			return textResponse("done"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(failing, panicking),
		gollem.WithAsyncTools("failing", "panicking"),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)

	errs := map[string]string{}
	for turn := 0; turn < script.turnCount(); turn++ {
		for _, r := range functionResponses(script.turnInputs(turn)) {
			if r.Error != nil {
				errs[r.ID] = r.Error.Error()
			}
		}
	}
	gt.True(t, strings.Contains(errs["cf"], "backend down"))
	gt.True(t, strings.Contains(errs["cp"], "panicked"))
}

type panicTool struct{}

func (t *panicTool) Spec() gollem.ToolSpec {
	return gollem.ToolSpec{Name: "panicking", Description: "panics"}
}

func (t *panicTool) Run(ctx context.Context, args map[string]any) (map[string]any, error) {
	panic("boom")
}

func TestAsyncToolTimeout(t *testing.T) {
	// The tool ignores its context, so only the runtime can end the call.
	stuck := newBarrierTool("stuck", map[string]any{"v": "late"})
	stuck.ignoreCtx = true

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("cs", "stuck")), nil
		case 1:
			waitStarted(t, stuck.started)
			return callResponse(call("w1", "wait")), nil
		case 2:
			results := functionResponses(input)
			gt.A(t, results).Length(2)
			gt.Equal(t, results[0].ID, "cs")
			gt.Error(t, results[0].Error)
			gt.True(t, strings.Contains(results[0].Error.Error(), "timed out"))
			// The tool returns after its timeout; the outcome stays timed out.
			close(stuck.release)
			return textResponse("timed out"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(stuck),
		gollem.WithAsyncTools("stuck"),
		gollem.WithAsyncToolTimeout(20*time.Millisecond),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "timed out")
	gt.Equal(t, script.turnCount(), 3)
}

func TestAsyncToolConcurrencyLimit(t *testing.T) {
	a := newBarrierTool("a", map[string]any{"v": "a"})
	b := newBarrierTool("b", map[string]any{"v": "b"})
	b.started = a.started

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("ca", "a"), call("cb", "b")), nil
		case 1:
			first := waitStarted(t, a.started)
			// The second call stays pending while the first runs.
			select {
			case name := <-a.started:
				t.Fatalf("%s started beyond the concurrency limit", name)
			case <-time.After(50 * time.Millisecond):
			}
			if first == "a" {
				close(a.release)
			} else {
				close(b.release)
			}
			waitStarted(t, a.started)
			if first == "a" {
				close(b.release)
			} else {
				close(a.release)
			}
			return callResponse(call("w1", "wait")), nil
		case 2:
			if len(functionResponses(input)) < 3 {
				return callResponse(call("w2", "wait")), nil
			}
			return textResponse("done"), nil
		case 3:
			return textResponse("done"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(a, b),
		gollem.WithAsyncTools("a", "b"),
		gollem.WithAsyncToolMaxConcurrency(1),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
}

func TestAsyncToolCancellationAndShutdown(t *testing.T) {
	slow := newBarrierTool("slow", map[string]any{"v": "slow"})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("cs", "slow")), nil
		case 1:
			waitStarted(t, slow.started)
			// The caller cancels while the model is waiting for the call.
			go cancel()
			return callResponse(call("w1", "wait")), nil
		}
		return nil, context.Canceled
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(slow),
		gollem.WithAsyncTools("slow"),
	)
	_, err := agent.Execute(ctx, gollem.Text("go"))
	gt.Error(t, err)

	// The tool saw the cancellation, and Execute returned only after it did.
	select {
	case cerr := <-slow.cancelled:
		gt.Error(t, cerr).Is(context.Canceled)
	default:
		t.Fatal("the tool was not cancelled before Execute returned")
	}
}

func TestAsyncToolShutdownRecordsUndeliveredResults(t *testing.T) {
	slow := newBarrierTool("slow", map[string]any{"v": "slow"})

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("cs", "slow")), nil
		case 1:
			waitStarted(t, slow.started)
			// The model keeps calling tools until the loop limit is reached.
			return callResponse(call("w1", "wait")), nil
		}
		return callResponse(call("w2", "wait")), nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(slow),
		gollem.WithAsyncTools("slow"),
		gollem.WithAsyncToolMaxWait(time.Millisecond),
		gollem.WithLoopLimit(3),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.Error(t, err).Is(gollem.ErrLoopLimitExceeded)

	// The running call is closed in the history with a failed result.
	gt.A(t, script.appended).Length(1)
	msgs := script.appended[0].Messages
	gt.A(t, msgs).Length(1)
	gt.Equal(t, msgs[0].Role, gollem.RoleTool)
	resp, err := msgs[0].Contents[0].GetToolResponseContent()
	gt.NoError(t, err)
	gt.Equal(t, resp.ToolCallID, "cs")
	gt.True(t, resp.IsError)
	gt.True(t, strings.Contains(fmt.Sprint(resp.Response["error"]), "outcome is unknown"))
}

func TestAsyncToolSessionIsolation(t *testing.T) {
	// Two agents run at the same time. Each one's calls and results stay in
	// its own execution.
	run := func(name string) (string, error) {
		tool := newBarrierTool("slow", map[string]any{"owner": name})
		script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
			switch turn {
			case 0:
				return callResponse(call("c1", "slow")), nil
			case 1:
				waitStarted(t, tool.started)
				close(tool.release)
				return callResponse(call("w1", "wait")), nil
			}
			r := functionResponses(input)
			return textResponse(fmt.Sprint(r[0].Data["owner"])), nil
		}}
		agent := gollem.New(newNativeClient(script.native()),
			gollem.WithTools(tool),
			gollem.WithAsyncTools("slow"),
		)
		resp, err := agent.Execute(context.Background(), gollem.Text("go"))
		if err != nil {
			return "", err
		}
		return resp.String(), nil
	}

	var wg sync.WaitGroup
	results := make([]string, 2)
	for i, name := range []string{"first", "second"} {
		wg.Add(1)
		go func() {
			defer wg.Done()
			out, err := run(name)
			if err != nil {
				t.Error(err)
			}
			results[i] = out
		}()
	}
	wg.Wait()
	gt.A(t, results).Equal([]string{"first", "second"})
}

func TestAsyncToolStreamingStartsBeforeStreamEnds(t *testing.T) {
	slow := newBarrierTool("slow", map[string]any{"v": "slow"})
	var turns atomic.Int32
	var secondInput []gollem.Input

	session := &mock.AsyncToolSessionMock{
		StreamFunc: func(ctx context.Context, input []gollem.Input, opts ...gollem.GenerateOption) (<-chan *gollem.Response, error) {
			ch := make(chan *gollem.Response)
			turn := turns.Add(1)
			go func() {
				defer close(ch)
				switch turn {
				case 1:
					ch <- &gollem.Response{FunctionCalls: []*gollem.FunctionCall{call("cs", "slow")}}
					// The stream goes on only after the tool has started, which
					// it can do only if the agent starts it on this chunk.
					select {
					case <-slow.started:
					case <-time.After(asyncTestTimeout):
						ch <- &gollem.Response{Error: fmt.Errorf("tool did not start during the stream")}
						return
					}
					ch <- &gollem.Response{Texts: []string{"working on it"}}
					close(slow.release)
				case 2:
					secondInput = input
					ch <- &gollem.Response{Texts: []string{"started"}}
				case 3:
					ch <- &gollem.Response{Texts: []string{"done"}}
				}
			}()
			return ch, nil
		},
		HistoryFunc: func() (*gollem.History, error) {
			return &gollem.History{Version: gollem.HistoryVersion}, nil
		},
		IsAsyncToolCallFunc:             func(call *gollem.FunctionCall) bool { return true },
		AsyncToolNeedsRunningResultFunc: func() bool { return true },
		AsyncToolWaitFunc: func(call *gollem.FunctionCall, resp *gollem.Response) *gollem.AsyncToolWait {
			return nil
		},
	}

	agent := gollem.New(newNativeClient(session),
		gollem.WithTools(slow),
		gollem.WithAsyncTools("slow"),
		gollem.WithResponseMode(gollem.ResponseModeStreaming),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "done")
	gt.N(t, slow.calls.Load()).Equal(1)

	results := functionResponses(secondInput)
	gt.A(t, results).Length(1)
	gt.Equal(t, results[0].ID, "cs")
}

func TestAsyncToolRestoredHistoryIsClosed(t *testing.T) {
	callContent, err := gollem.NewToolCallContent("old_call", "slow", map[string]any{})
	gt.NoError(t, err)
	running, err := gollem.NewRunningToolResponseContent("old_call", "slow", map[string]any{"status": "running"})
	gt.NoError(t, err)
	// An asynchronous call of a provider that sends no running result has no
	// result at all, and later responses follow it.
	silentCall, err := gollem.NewToolCallContent("silent_call", "slow", map[string]any{})
	gt.NoError(t, err)
	answer, err := gollem.NewTextContent("working")
	gt.NoError(t, err)
	question, err := gollem.NewTextContent("any news?")
	gt.NoError(t, err)
	waitContent, err := gollem.NewToolCallContent("old_wait", "wait", map[string]any{})
	gt.NoError(t, err)
	history := &gollem.History{
		Version: gollem.HistoryVersion,
		Messages: []gollem.Message{
			{Role: gollem.RoleAssistant, Contents: []gollem.MessageContent{callContent}},
			{Role: gollem.RoleTool, Contents: []gollem.MessageContent{running}},
			{Role: gollem.RoleAssistant, Contents: []gollem.MessageContent{silentCall, answer}},
			{Role: gollem.RoleUser, Contents: []gollem.MessageContent{question}},
			// The process ended while holding this wait call.
			{Role: gollem.RoleAssistant, Contents: []gollem.MessageContent{waitContent}},
		},
	}

	slow := &quickTool{name: "slow"}
	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		return textResponse("resumed"), nil
	}}
	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(slow),
		gollem.WithAsyncTools("slow"),
		gollem.WithHistory(history),
	)
	_, err = agent.Execute(context.Background(), gollem.Text("continue"))
	gt.NoError(t, err)

	// The interrupted calls are closed, and the tool is not run again.
	gt.N(t, slow.calls.Load()).Equal(0)
	// The first append closes the calls; the second is the final answer.
	gt.A(t, script.appended).Length(2)
	gt.Equal(t, script.appended[0].Messages[0].Role, gollem.RoleTool)
	ids := map[string]bool{}
	for _, c := range script.appended[0].Messages[0].Contents {
		r, err := c.GetToolResponseContent()
		gt.NoError(t, err)
		gt.True(t, r.IsError)
		ids[r.ToolCallID] = true
	}
	gt.True(t, ids["old_call"])
	gt.True(t, ids["silent_call"])
	gt.True(t, ids["old_wait"])
	gt.Equal(t, len(ids), 3)
}
