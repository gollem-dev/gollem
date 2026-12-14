package gollem_test

import (
	"context"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/gt"
)

func TestAsyncRuntimeDuplicateCallRunsOnce(t *testing.T) {
	quick := &quickTool{name: "quick", result: map[string]any{"v": "q"}}

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			// The same call reported twice, as a stream may repeat it.
			return callResponse(call("c1", "quick"), call("c1", "quick")), nil
		case 1:
			gt.A(t, functionResponses(input)).Length(1)
			return callResponse(call("w1", "wait")), nil
		}
		return textResponse("done"), nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(quick),
		gollem.WithAsyncTools("quick"),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
	gt.N(t, quick.calls.Load()).Equal(1)
}

func TestAsyncRuntimeProviderCancellation(t *testing.T) {
	slow := newBarrierTool("slow", map[string]any{"v": "slow"})

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("cs", "slow")), nil
		case 1:
			waitStarted(t, slow.started)
			// The provider withdraws the call, as a Gemini Live
			// toolCallCancellation message does.
			return &gollem.Response{
				Texts:                  []string{"never mind"},
				CancelledFunctionCalls: []string{"cs"},
			}, nil
		}
		t.Fatalf("unexpected turn %d: a cancelled call must not get a result", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(slow),
		gollem.WithAsyncTools("slow"),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "never mind")
	gt.Error(t, <-slow.cancelled).Is(context.Canceled)
	// Nothing is recorded for a call the provider withdrew.
	gt.A(t, script.appended).Length(1)
	gt.Equal(t, script.appended[0].Messages[0].Role, gollem.RoleAssistant)
}

func TestAsyncRuntimeNoPendingCalls(t *testing.T) {
	sync := &quickTool{name: "sync", result: map[string]any{"v": "s"}}

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("c1", "sync")), nil
		case 1:
			results := functionResponses(input)
			gt.A(t, results).Length(1)
			gt.False(t, results[0].Running)
			return textResponse("done"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.native()),
		gollem.WithTools(sync, &quickTool{name: "slow"}),
		gollem.WithAsyncTools("slow"),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "done")
}

func TestAsyncRuntimeSessionCallsSynchronouslyWhenProviderSaysSo(t *testing.T) {
	quick := &quickTool{name: "quick", result: map[string]any{"v": "q"}}

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("c1", "quick")), nil
		case 1:
			results := functionResponses(input)
			gt.A(t, results).Length(1)
			gt.False(t, results[0].Running)
			gt.Equal(t, results[0].Data["v"], any("q"))
			return textResponse("done"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}
	session := script.native()
	// The provider reports that this call was not made asynchronously (for
	// example an OpenAI function_call item without async: true).
	session.IsAsyncToolCallFunc = func(call *gollem.FunctionCall) bool { return false }

	agent := gollem.New(newNativeClient(session),
		gollem.WithTools(quick),
		gollem.WithAsyncTools("quick"),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
}
