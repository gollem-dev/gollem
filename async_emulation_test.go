package gollem_test

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/gt"
)

// taskIDOf returns the task_id of the first result of an emulated
// asynchronous call.
func taskIDOf(t *testing.T, inputs []gollem.Input, callID string) string {
	t.Helper()
	for _, r := range functionResponses(inputs) {
		if r.ID == callID {
			id, ok := r.Data["task_id"].(string)
			if !ok {
				t.Fatalf("result of %s has no task_id: %v", callID, r.Data)
			}
			return id
		}
	}
	t.Fatalf("no result for %s", callID)
	return ""
}

func callWithArgs(id, name string, args map[string]any) *gollem.FunctionCall {
	return &gollem.FunctionCall{ID: id, Name: name, Arguments: args}
}

func tasksOf(t *testing.T, r gollem.FunctionResponse) []map[string]any {
	t.Helper()
	list, ok := r.Data["tasks"].([]any)
	if !ok {
		t.Fatalf("result has no tasks: %v", r.Data)
	}
	out := make([]map[string]any, 0, len(list))
	for _, item := range list {
		out = append(out, item.(map[string]any))
	}
	return out
}

// TestAsyncToolAcceptanceEmulated runs the acceptance scenario on a provider
// without native support: the first result of A is a task ID, the model calls
// B while A is blocked, and A's result arrives through wait_for_tasks.
func TestAsyncToolAcceptanceEmulated(t *testing.T) {
	lookup := newBarrierTool("lookup", map[string]any{"price": "42"})
	analyze := &quickTool{name: "analyze", result: map[string]any{"trend": "up"}}
	var taskID string

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("call_A", "lookup")), nil
		case 1:
			waitStarted(t, lookup.started)
			results := functionResponses(input)
			gt.A(t, results).Length(1)
			// An emulated first result is an ordinary result, never a running
			// result.
			gt.False(t, results[0].Running)
			gt.Equal(t, results[0].Data["status"], any("running"))
			taskID = taskIDOf(t, input, "call_A")
			return callResponse(call("call_B", "analyze")), nil
		case 2:
			results := functionResponses(input)
			gt.A(t, results).Length(1)
			gt.Equal(t, results[0].ID, "call_B")
			close(lookup.release)
			return callResponse(callWithArgs("call_W", "wait_for_tasks", map[string]any{
				"task_ids": []any{taskID},
			})), nil
		case 3:
			results := functionResponses(input)
			gt.A(t, results).Length(1)
			// The result arrives as the output of wait_for_tasks, not as a
			// second result of call_A.
			gt.Equal(t, results[0].ID, "call_W")
			tasks := tasksOf(t, results[0])
			gt.A(t, tasks).Length(1)
			gt.Equal(t, tasks[0]["task_id"], any(taskID))
			gt.Equal(t, tasks[0]["status"], any("completed"))
			gt.Equal(t, tasks[0]["result"].(map[string]any)["price"], any("42"))
			return textResponse("Price 42, trend up."), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	client := newNativeClient(script.plain())
	client.supported = false
	agent := gollem.New(client,
		gollem.WithTools(lookup, analyze),
		gollem.WithAsyncTools("lookup"),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("price and trend"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "Price 42, trend up.")
}

func TestAsyncToolEmulatedEndOfTurn(t *testing.T) {
	lookup := newBarrierTool("lookup", map[string]any{"price": "42"})

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("call_A", "lookup")), nil
		case 1:
			waitStarted(t, lookup.started)
			close(lookup.release)
			return textResponse("I started it."), nil
		case 2:
			// The late result is a message from the application, because the
			// call already received its only tool result.
			gt.A(t, input).Length(1)
			text, ok := input[0].(gollem.Text)
			gt.True(t, ok)
			gt.True(t, strings.Contains(string(text), `"price":"42"`))
			gt.True(t, strings.Contains(string(text), "not by the user"))
			return textResponse("The price is 42."), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.plain()),
		gollem.WithTools(lookup),
		gollem.WithAsyncTools("lookup"),
		gollem.WithAsyncToolMode(gollem.AsyncToolModeEmulated),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("price"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "The price is 42.")
}

func TestAsyncToolEmulatedStatusAndCancel(t *testing.T) {
	slow := newBarrierTool("slow", map[string]any{"v": "slow"})
	var taskID string

	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		switch turn {
		case 0:
			return callResponse(call("c1", "slow")), nil
		case 1:
			waitStarted(t, slow.started)
			taskID = taskIDOf(t, input, "c1")
			return callResponse(
				callWithArgs("s1", "get_task_status", map[string]any{"task_ids": []any{taskID, "task_unknown"}}),
			), nil
		case 2:
			tasks := tasksOf(t, functionResponses(input)[0])
			gt.A(t, tasks).Length(2)
			gt.Equal(t, tasks[0]["status"], any("running"))
			// A task ID from elsewhere is not accessible.
			gt.Equal(t, tasks[1]["status"], any("unknown"))
			return callResponse(callWithArgs("x1", "cancel_task", map[string]any{"task_id": taskID})), nil
		case 3:
			r := functionResponses(input)[0]
			gt.Equal(t, r.Data["cancelled"], any(true))
			cerr := <-slow.cancelled
			gt.Error(t, cerr).Is(context.Canceled)
			return callResponse(callWithArgs("w1", "wait_for_tasks", map[string]any{"task_ids": []any{taskID}})), nil
		case 4:
			tasks := tasksOf(t, functionResponses(input)[0])
			gt.Equal(t, tasks[0]["status"], any("cancelled"))
			gt.True(t, strings.Contains(fmt.Sprint(tasks[0]["error"]), "cancelled"))
			return textResponse("cancelled"), nil
		}
		t.Fatalf("unexpected turn %d", turn)
		return nil, nil
	}}

	agent := gollem.New(newNativeClient(script.plain()),
		gollem.WithTools(slow),
		gollem.WithAsyncTools("slow"),
		gollem.WithAsyncToolMode(gollem.AsyncToolModeEmulated),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
}

func TestAsyncToolEmulatedTaskIDsAreScopedToExecute(t *testing.T) {
	quick := &quickTool{name: "quick", result: map[string]any{"v": "q"}}
	var firstTaskID string
	var turnsInExecute int

	script := &scriptedSession{}
	script.gen = func(turn int, input []gollem.Input) (*gollem.Response, error) {
		turnsInExecute++
		switch {
		case turn == 0:
			return callResponse(call("c1", "quick")), nil
		case turn == 1:
			for _, r := range functionResponses(input) {
				if id, ok := r.Data["task_id"].(string); ok {
					firstTaskID = id
				}
			}
			return callResponse(callWithArgs("w1", "wait_for_tasks", map[string]any{"task_ids": []any{firstTaskID}})), nil
		case turn == 2:
			return textResponse("first done"), nil
		case turn == 3:
			// A later Execute cannot read the tasks of an earlier one.
			return callResponse(callWithArgs("s1", "get_task_status", map[string]any{"task_ids": []any{firstTaskID}})), nil
		default:
			tasks := tasksOf(t, functionResponses(input)[0])
			gt.Equal(t, tasks[0]["status"], any("unknown"))
			return textResponse("second done"), nil
		}
	}

	agent := gollem.New(newNativeClient(script.plain()),
		gollem.WithTools(quick),
		gollem.WithAsyncTools("quick"),
		gollem.WithAsyncToolMode(gollem.AsyncToolModeEmulated),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("first"))
	gt.NoError(t, err)
	_, err = agent.Execute(context.Background(), gollem.Text("second"))
	gt.NoError(t, err)
	gt.Equal(t, turnsInExecute, 5)
}

func TestAsyncToolEmulatedToolNameConflict(t *testing.T) {
	script := &scriptedSession{gen: func(turn int, input []gollem.Input) (*gollem.Response, error) {
		return textResponse("done"), nil
	}}
	agent := gollem.New(newNativeClient(script.plain()),
		gollem.WithTools(&quickTool{name: "slow"}, &quickTool{name: "wait_for_tasks"}),
		gollem.WithAsyncTools("slow"),
		gollem.WithAsyncToolMode(gollem.AsyncToolModeEmulated),
	)
	_, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.Error(t, err).Is(gollem.ErrToolNameConflict)
}
