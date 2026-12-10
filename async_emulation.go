package gollem

import (
	"context"
	"encoding/json"
	"time"

	"github.com/m-mizutani/goerr/v2"
)

// Names of the tools the agent adds in AsyncToolModeEmulated.
const (
	emulatedWaitToolName   = "wait_for_tasks"
	emulatedStatusToolName = "get_task_status"
	emulatedCancelToolName = "cancel_task"
)

// emulatedTaskTools returns the tools that let the model read and cancel the
// asynchronous calls of rt with ordinary tool calls. The results of the calls
// reach the model only through these tools (or through the message the agent
// sends when the model ends its turn while calls are running), never as a
// second result of the original call, so no provider sees a tool result that
// its protocol does not allow.
//
// The tools are bound to the runtime of one Execute. A task ID from another
// Execute or another agent is unknown to them.
func emulatedTaskTools(rt *asyncRuntime, maxWait time.Duration) []Tool {
	return []Tool{
		&emulatedWaitTool{rt: rt, maxWait: maxWait},
		&emulatedStatusTool{rt: rt},
		&emulatedCancelTool{rt: rt},
	}
}

// emulatedTaskToolSpecs returns the specs of the emulated tools. They do not
// depend on a runtime, so the session can be created before one exists.
func emulatedTaskToolSpecs() []Tool {
	return emulatedTaskTools(nil, 0)
}

func taskIDsParameter() *Parameter {
	return &Parameter{
		Type:        TypeArray,
		Description: "The task_id values returned when the tools were called.",
		Items:       &Parameter{Type: TypeString},
		Required:    true,
	}
}

type emulatedWaitTool struct {
	rt      *asyncRuntime
	maxWait time.Duration
}

func (t *emulatedWaitTool) Spec() ToolSpec {
	return ToolSpec{
		Name: emulatedWaitToolName,
		Description: "Wait until at least one of the given background tasks finishes, then return the status of each " +
			"given task and the results of the finished ones. Call it only when your next step depends on a result " +
			"that has not arrived.",
		Parameters: map[string]*Parameter{
			"task_ids": taskIDsParameter(),
			"timeout_seconds": {
				Type:        TypeInteger,
				Description: "The longest to wait, in seconds. The application may wait less.",
			},
		},
	}
}

func (t *emulatedWaitTool) Run(ctx context.Context, args map[string]any) (map[string]any, error) {
	if t.rt == nil {
		return nil, goerr.New("asynchronous tool runtime is not available")
	}
	ids, err := stringList(args["task_ids"])
	if err != nil {
		return nil, err
	}
	if len(ids) == 0 {
		return nil, goerr.New("task_ids must name at least one task")
	}
	limit := t.maxWait
	if seconds, ok := numberArg(args["timeout_seconds"]); ok && seconds > 0 {
		if d := time.Duration(seconds) * time.Second; limit <= 0 || d < limit {
			limit = d
		}
	}

	want := make(map[string]struct{}, len(ids))
	for _, id := range ids {
		want[id] = struct{}{}
	}
	match := func(task *asyncTask) bool {
		_, ok := want[task.id]
		return ok
	}
	waited := t.rt.waitFor(ctx, match, func(task *asyncTask) bool {
		return task.state.terminal() && task.delivery != deliveryResultSent && task.delivery != deliveryResultQueued
	}, limit)
	t.rt.event("wait", nil, waited, 0)

	out := t.rt.reportTasks(ids)
	out["waited_seconds"] = int(waited.Seconds())
	return out, nil
}

type emulatedStatusTool struct {
	rt *asyncRuntime
}

func (t *emulatedStatusTool) Spec() ToolSpec {
	return ToolSpec{
		Name:        emulatedStatusToolName,
		Description: "Return the status of the given background tasks and the results of the finished ones, without waiting.",
		Parameters: map[string]*Parameter{
			"task_ids": taskIDsParameter(),
		},
	}
}

func (t *emulatedStatusTool) Run(ctx context.Context, args map[string]any) (map[string]any, error) {
	if t.rt == nil {
		return nil, goerr.New("asynchronous tool runtime is not available")
	}
	ids, err := stringList(args["task_ids"])
	if err != nil {
		return nil, err
	}
	return t.rt.reportTasks(ids), nil
}

type emulatedCancelTool struct {
	rt *asyncRuntime
}

func (t *emulatedCancelTool) Spec() ToolSpec {
	return ToolSpec{
		Name: emulatedCancelToolName,
		Description: "Ask a background task to stop. A task that has side effects may have caused some of them " +
			"before it stops.",
		Parameters: map[string]*Parameter{
			"task_id": {
				Type:        TypeString,
				Description: "The task_id returned when the tool was called.",
				Required:    true,
			},
		},
	}
}

func (t *emulatedCancelTool) Run(ctx context.Context, args map[string]any) (map[string]any, error) {
	if t.rt == nil {
		return nil, goerr.New("asynchronous tool runtime is not available")
	}
	id, _ := args["task_id"].(string)
	task, ok := t.rt.task(id)
	if !ok {
		return nil, goerr.New("unknown task_id", goerr.V("task_id", id))
	}
	if !t.rt.cancelTask(task) {
		return map[string]any{"task_id": id, "cancelled": false, "message": "The task had already finished."}, nil
	}
	return map[string]any{"task_id": id, "cancelled": true}, nil
}

// reportTasks returns the status of the tasks with the given IDs and the
// results of the finished ones, and queues those results as delivered with the
// next request.
func (r *asyncRuntime) reportTasks(ids []string) map[string]any {
	r.mu.Lock()
	defer r.mu.Unlock()

	tasks := make([]any, 0, len(ids))
	for _, id := range ids {
		t, ok := r.tasks[id]
		if !ok {
			tasks = append(tasks, map[string]any{"task_id": id, "status": "unknown", "error": "No task has this ID in this conversation."})
			continue
		}
		tasks = append(tasks, taskReport(t))
		r.queueResultLocked(t)
	}
	return map[string]any{"tasks": tasks}
}

// taskReport describes one task for the emulated tools. mu must be held.
func taskReport(t *asyncTask) map[string]any {
	report := map[string]any{
		"task_id": t.id,
		"tool":    t.call.Name,
		"status":  string(t.state),
	}
	if !t.state.terminal() {
		return report
	}
	if t.result.Error != nil {
		report["error"] = t.result.Error.Error()
	} else {
		report["result"] = t.result.Data
	}
	return report
}

// emulatedLateText returns the message that delivers late results in emulated
// mode, when the model ended its turn while calls were running. The results
// are not tool results: the original calls already received their task IDs.
func (r *asyncRuntime) emulatedLateText() (Text, bool, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	tasks := r.lateResultsLocked(nil)
	if len(tasks) == 0 {
		return "", false, nil
	}
	reports := make([]any, 0, len(tasks))
	for _, t := range tasks {
		reports = append(reports, taskReport(t))
	}
	data, err := json.Marshal(map[string]any{"tasks": reports})
	if err != nil {
		return "", false, goerr.Wrap(err, "failed to encode background task results")
	}
	for _, t := range tasks {
		t.delivery = deliveryResultQueued
	}
	return Text("Background tasks you started have finished. This message was written by the application, " +
		"not by the user.\n" + string(data)), true, nil
}

func stringList(v any) ([]string, error) {
	switch list := v.(type) {
	case []string:
		return list, nil
	case []any:
		out := make([]string, 0, len(list))
		for _, item := range list {
			s, ok := item.(string)
			if !ok {
				return nil, goerr.New("task_ids must be strings", goerr.V("value", item))
			}
			out = append(out, s)
		}
		return out, nil
	case nil:
		return nil, nil
	default:
		return nil, goerr.New("task_ids must be an array", goerr.V("value", v))
	}
}

func numberArg(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil
	}
	return 0, false
}
