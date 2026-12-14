package gollem

import (
	"context"
	"fmt"
	"log/slog"
	"runtime/debug"
	"slices"
	"sync"
	"time"

	"github.com/gollem-dev/gollem/trace"
	"github.com/google/uuid"
	"github.com/m-mizutani/goerr/v2"
)

// asyncTaskState is the execution state of one asynchronous tool call.
//
//	pending -> running -> completed / failed / cancelled / timed_out
//
// Whether the result reached the model is tracked separately (asyncTask.delivery),
// because a call that has finished may still wait for a point where the
// provider accepts its result.
type asyncTaskState string

const (
	asyncTaskPending   asyncTaskState = "pending"
	asyncTaskRunning   asyncTaskState = "running"
	asyncTaskCompleted asyncTaskState = "completed"
	asyncTaskFailed    asyncTaskState = "failed"
	asyncTaskCancelled asyncTaskState = "cancelled"
	asyncTaskTimedOut  asyncTaskState = "timed_out"
)

func (s asyncTaskState) terminal() bool {
	switch s {
	case asyncTaskCompleted, asyncTaskFailed, asyncTaskCancelled, asyncTaskTimedOut:
		return true
	}
	return false
}

// asyncDelivery is how far the results of one call have reached the model.
type asyncDelivery int

const (
	// deliveryNone: nothing about the call has been sent yet.
	deliveryNone asyncDelivery = iota
	// deliveryFirstQueued: the first result (running result or task ID) is in
	// the batch of the next request.
	deliveryFirstQueued
	// deliveryFirstSent: the model has received the first result.
	deliveryFirstSent
	// deliveryResultQueued: the final result is in the batch of the next
	// request.
	deliveryResultQueued
	// deliveryResultSent: the model has received the final result. Nothing
	// more is sent for the call.
	deliveryResultSent
	// deliverySuppressed: the result must not be sent, because the provider
	// cancelled the call.
	deliverySuppressed
)

// stoppedOutcomeText ends the result of a call that was stopped before it
// finished. The wording follows the text Anthropic recommends for such a call.
const stoppedOutcomeText = "This tool call was stopped before it finished. Its outcome is unknown."

// asyncTask is one asynchronous tool call owned by an asyncRuntime.
type asyncTask struct {
	id   string
	call *FunctionCall
	tool Tool

	// stop is closed to cancel the call; stopOnce guards closing it.
	stop     chan struct{}
	stopOnce sync.Once

	// The fields below are guarded by asyncRuntime.mu.
	state     asyncTaskState
	delivery  asyncDelivery
	result    FunctionResponse
	startedAt time.Time
	endedAt   time.Time
	// seq orders terminal transitions, so results are delivered in the order
	// the calls finished.
	seq uint64
}

// requestStop cancels the call's context. It may be called any number of
// times, before or after the call starts running.
func (t *asyncTask) requestStop() {
	t.stopOnce.Do(func() { close(t.stop) })
}

// asyncRuntime runs the asynchronous tool calls of one Execute. It owns every
// goroutine it starts: close cancels the calls that are still running and
// waits for their goroutines, so nothing outlives the Execute that started it.
//
// The runtime never holds its lock while a tool runs or while it waits; tools
// run in their own goroutines, and waiters block on a channel that is closed
// and replaced on every state change.
type asyncRuntime struct {
	mode    AsyncToolMode
	logger  *slog.Logger
	timeout time.Duration
	// sem bounds how many calls run at the same time.
	sem chan struct{}
	// run executes one call through the tool middleware chain. It is
	// executeToolCall bound to the agent's middlewares.
	run func(ctx context.Context, call *FunctionCall, tool Tool) (FunctionResponse, error)
	// events receives trace events. It is the context of Execute, so that the
	// events are recorded under the agent span rather than under a tool span.
	events context.Context

	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup

	mu      sync.Mutex
	tasks   map[string]*asyncTask // by task ID
	byCall  map[string]*asyncTask // by provider call ID
	order   []*asyncTask
	changed chan struct{}
	seq     uint64
	closed  bool
}

type asyncRuntimeConfig struct {
	mode           AsyncToolMode
	logger         *slog.Logger
	maxConcurrency int
	timeout        time.Duration
	run            func(ctx context.Context, call *FunctionCall, tool Tool) (FunctionResponse, error)
}

func newAsyncRuntime(ctx context.Context, cfg asyncRuntimeConfig) *asyncRuntime {
	maxConcurrency := cfg.maxConcurrency
	if maxConcurrency <= 0 {
		maxConcurrency = DefaultAsyncToolMaxConcurrency
	}
	logger := cfg.logger
	if logger == nil {
		logger = slog.New(slog.DiscardHandler)
	}
	// The calls must not end when the caller's context is done for reasons
	// the runtime does not see, but they must end when it is cancelled, so
	// they derive from it.
	rctx, cancel := context.WithCancel(ctx)
	return &asyncRuntime{
		mode:    cfg.mode,
		logger:  logger,
		timeout: cfg.timeout,
		sem:     make(chan struct{}, maxConcurrency),
		run:     cfg.run,
		events:  ctx,
		ctx:     rctx,
		cancel:  cancel,
		tasks:   map[string]*asyncTask{},
		byCall:  map[string]*asyncTask{},
		changed: make(chan struct{}),
	}
}

// notifyLocked wakes every waiter. mu must be held.
func (r *asyncRuntime) notifyLocked() {
	close(r.changed)
	r.changed = make(chan struct{})
}

// pendingLocked counts the calls whose final result has not been delivered.
func (r *asyncRuntime) pendingLocked() int {
	n := 0
	for _, t := range r.order {
		if t.delivery != deliveryResultSent && t.delivery != deliverySuppressed {
			n++
		}
	}
	return n
}

func (r *asyncRuntime) event(name string, t *asyncTask, duration time.Duration, pending int) {
	ev := AsyncToolEvent{
		Event:      name,
		Mode:       r.mode,
		DurationMS: duration.Milliseconds(),
		Pending:    pending,
	}
	if t != nil {
		ev.Tool = t.call.Name
		ev.CallID = t.call.ID
		ev.TaskID = t.id
	}
	if h := trace.HandlerFrom(r.events); h != nil {
		h.AddEvent(r.events, AsyncToolEventKind, ev)
	}
	r.logger.Debug("gollem async tool", "event", name, "tool", ev.Tool, "call_id", ev.CallID,
		"task_id", ev.TaskID, "duration_ms", ev.DurationMS, "pending", pending, "mode", r.mode)
}

// start launches call and returns its task. A call whose ID is already known
// is not launched again; the existing task is returned with started false, so
// a streamed call that is reported twice runs once.
func (r *asyncRuntime) start(call *FunctionCall, tool Tool) (task *asyncTask, started bool, err error) {
	r.mu.Lock()
	if r.closed {
		r.mu.Unlock()
		return nil, false, goerr.New("asynchronous tool runtime is closed", goerr.V("call_id", call.ID))
	}
	if call.ID != "" {
		if t, ok := r.byCall[call.ID]; ok {
			r.mu.Unlock()
			return t, false, nil
		}
	}

	t := &asyncTask{
		id:        "task_" + uuid.NewString(),
		call:      call,
		tool:      tool,
		state:     asyncTaskPending,
		delivery:  deliveryNone,
		startedAt: time.Now(),
		stop:      make(chan struct{}),
	}
	r.tasks[t.id] = t
	if call.ID != "" {
		r.byCall[call.ID] = t
	}
	r.order = append(r.order, t)
	pending := r.pendingLocked()
	r.wg.Add(2)
	r.mu.Unlock()

	r.event("started", t, 0, pending)
	go r.runTask(t)

	return t, true, nil
}

// runTask runs one call. It owns the call's context: the context ends when the
// runtime closes, when the call is stopped with requestStop, or when the
// per-call timeout passes. The caller has added 2 to r.wg: one for runTask and one
// for the watcher it starts.
func (r *asyncRuntime) runTask(t *asyncTask) {
	defer r.wg.Done()

	ctx, cancel := context.WithCancel(r.ctx)
	defer cancel()
	taskCtx := ctx
	if r.timeout > 0 {
		var cancelTimeout context.CancelFunc
		taskCtx, cancelTimeout = context.WithTimeout(ctx, r.timeout)
		defer cancelTimeout()
	}

	exited := make(chan struct{})
	defer close(exited)

	// The terminal state of a call whose context ends (timeout or
	// cancellation) is set at that moment, not when Tool.Run returns:
	// cancellation is cooperative, and the agent must not wait for a tool
	// that ignores it before telling the model.
	go func() {
		defer r.wg.Done()
		stop := t.stop
		for {
			select {
			case <-stop:
				cancel()
				stop = nil
			case <-taskCtx.Done():
				r.finishStopped(t, taskCtx)
				return
			case <-exited:
				return
			}
		}
	}()

	select {
	case r.sem <- struct{}{}:
	case <-taskCtx.Done():
		r.finishStopped(t, taskCtx)
		return
	}
	defer func() { <-r.sem }()

	if !r.setRunning(t) {
		return
	}
	resp := r.execute(taskCtx, t)
	if taskCtx.Err() != nil {
		// The outcome was already reported as cancelled or timed out (or is
		// about to be); a late return must not replace it.
		r.finishStopped(t, taskCtx)
		return
	}
	state := asyncTaskCompleted
	if resp.Error != nil {
		state = asyncTaskFailed
	}
	r.finish(t, state, resp)
}

// finishStopped ends t as cancelled or timed out, according to why ctx ended.
func (r *asyncRuntime) finishStopped(t *asyncTask, ctx context.Context) {
	state := asyncTaskCancelled
	reason := "The tool call was cancelled."
	if ctx.Err() == context.DeadlineExceeded {
		state = asyncTaskTimedOut
		reason = fmt.Sprintf("The tool call timed out after %s.", r.timeout)
	}
	r.finish(t, state, FunctionResponse{
		ID:    t.call.ID,
		Name:  t.call.Name,
		Error: goerr.New(reason + " " + stoppedOutcomeText),
	})
}

// execute runs the tool and turns a panic into a failed result, so that a
// panicking tool cannot take the runtime down with it.
func (r *asyncRuntime) execute(ctx context.Context, t *asyncTask) (resp FunctionResponse) {
	defer func() {
		if v := recover(); v != nil {
			r.logger.Error("gollem async tool panicked", "tool", t.call.Name, "call_id", t.call.ID,
				"panic", v, "stack", string(debug.Stack()))
			resp = FunctionResponse{
				ID:    t.call.ID,
				Name:  t.call.Name,
				Error: goerr.New(fmt.Sprintf("the tool panicked: %v", v)),
			}
		}
	}()

	resp, err := r.run(ctx, t.call, t.tool)
	if err != nil {
		return FunctionResponse{ID: t.call.ID, Name: t.call.Name, Error: err}
	}
	return resp
}

func (r *asyncRuntime) setRunning(t *asyncTask) bool {
	r.mu.Lock()
	if t.state != asyncTaskPending {
		r.mu.Unlock()
		return false
	}
	t.state = asyncTaskRunning
	pending := r.pendingLocked()
	r.mu.Unlock()
	r.event("running", t, 0, pending)
	return true
}

// finish moves t to a terminal state. A task that already has one keeps it:
// a tool that returns after its call was cancelled or timed out cannot
// overwrite that outcome, and a duplicate completion is ignored.
func (r *asyncRuntime) finish(t *asyncTask, state asyncTaskState, resp FunctionResponse) {
	r.mu.Lock()
	if t.state.terminal() {
		r.mu.Unlock()
		return
	}
	t.state = state
	t.result = resp
	t.endedAt = time.Now()
	r.seq++
	t.seq = r.seq
	duration := t.endedAt.Sub(t.startedAt)
	pending := r.pendingLocked()
	r.notifyLocked()
	r.mu.Unlock()

	r.event(string(state), t, duration, pending)
}

// first returns the first result of t for the batch of the next request: the
// final result when t has already finished, or else the running result (in
// native mode) or the task ID (in emulated mode).
func (r *asyncRuntime) first(t *asyncTask) FunctionResponse {
	r.mu.Lock()
	defer r.mu.Unlock()

	if t.state.terminal() {
		t.delivery = deliveryResultQueued
		return t.result
	}
	t.delivery = deliveryFirstQueued
	if r.mode == AsyncToolModeEmulated {
		return FunctionResponse{
			ID:   t.call.ID,
			Name: t.call.Name,
			Data: map[string]any{
				"status":  "running",
				"task_id": t.id,
				"message": "The tool is running in the background. Call " + emulatedWaitToolName + " or " +
					emulatedStatusToolName + " with this task_id to get its result.",
			},
		}
	}
	return FunctionResponse{
		ID:      t.call.ID,
		Name:    t.call.Name,
		Running: true,
		Data: map[string]any{
			"status":  "running",
			"message": "The tool is running in the background. Its result will be sent when it finishes.",
		},
	}
}

// lateResultsLocked returns the finished calls whose first result the model
// has received and whose final result has not been sent, in the order they
// finished. It does not change them.
func (r *asyncRuntime) lateResultsLocked(match func(*asyncTask) bool) []*asyncTask {
	var tasks []*asyncTask
	for _, t := range r.order {
		if t.state.terminal() && t.delivery == deliveryFirstSent && (match == nil || match(t)) {
			tasks = append(tasks, t)
		}
	}
	// order is the start order; sort by the order the calls finished.
	for i := 1; i < len(tasks); i++ {
		for j := i; j > 0 && tasks[j].seq < tasks[j-1].seq; j-- {
			tasks[j], tasks[j-1] = tasks[j-1], tasks[j]
		}
	}
	return tasks
}

// takeLate queues the late results that are ready and returns them. A late
// result is queued only after the model has received the call's first result,
// so a request never carries two results of one call.
func (r *asyncRuntime) takeLate() []FunctionResponse {
	r.mu.Lock()
	defer r.mu.Unlock()

	tasks := r.lateResultsLocked(nil)
	results := make([]FunctionResponse, 0, len(tasks))
	for _, t := range tasks {
		t.delivery = deliveryResultQueued
		results = append(results, t.result)
	}
	return results
}

// queueResult marks the final result of t as part of the next request. It is
// used by the emulated tools, which return results in their own output.
func (r *asyncRuntime) queueResultLocked(t *asyncTask) {
	if t.state.terminal() && t.delivery != deliveryResultSent && t.delivery != deliverySuppressed {
		t.delivery = deliveryResultQueued
	}
}

// confirm records that the model received every queued result. The agent calls
// it after a request that carried the batch succeeded.
// markFirstSent records that the model knows the calls are running without
// receiving a first result, because the provider sends none for them.
func (r *asyncRuntime) markFirstSent(callIDs []string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, t := range r.order {
		if t.delivery == deliveryFirstQueued && slices.Contains(callIDs, t.call.ID) {
			t.delivery = deliveryFirstSent
		}
	}
	r.notifyLocked()
}

func (r *asyncRuntime) confirm() {
	r.mu.Lock()
	var delivered []*asyncTask
	for _, t := range r.order {
		switch t.delivery {
		case deliveryFirstQueued:
			t.delivery = deliveryFirstSent
		case deliveryResultQueued:
			t.delivery = deliveryResultSent
			delivered = append(delivered, t)
		}
	}
	pending := r.pendingLocked()
	if len(delivered) > 0 {
		r.notifyLocked()
	}
	r.mu.Unlock()

	for _, t := range delivered {
		r.event("result_delivered", t, 0, pending)
	}
}

// outstanding reports whether a call still needs its final result delivered:
// it is running, or it has finished and its result has not been sent.
func (r *asyncRuntime) outstanding() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, t := range r.order {
		if t.delivery == deliveryFirstSent {
			return true
		}
	}
	return false
}

// running returns the call IDs of the calls that have not finished.
func (r *asyncRuntime) running() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	var ids []string
	for _, t := range r.order {
		if !t.state.terminal() && t.delivery != deliverySuppressed {
			ids = append(ids, t.call.ID)
		}
	}
	return ids
}

// waitFor blocks until a call selected by match has a result to deliver,
// until no selected call is running, until limit passes (0 means no limit) or
// until ctx is done. It returns how long it waited. A result that became ready
// before waitFor was called ends the wait at once.
func (r *asyncRuntime) waitFor(ctx context.Context, match func(*asyncTask) bool, ready func(*asyncTask) bool, limit time.Duration) time.Duration {
	start := time.Now()
	var timer <-chan time.Time
	if limit > 0 {
		t := time.NewTimer(limit)
		defer t.Stop()
		timer = t.C
	}

	for {
		r.mu.Lock()
		waiting := false
		done := false
		for _, t := range r.order {
			if t.delivery == deliverySuppressed || (match != nil && !match(t)) {
				continue
			}
			if ready(t) {
				done = true
				break
			}
			if !t.state.terminal() {
				waiting = true
			}
		}
		changed := r.changed
		r.mu.Unlock()

		if done || !waiting {
			return time.Since(start)
		}

		select {
		case <-changed:
		case <-timer:
			return time.Since(start)
		case <-ctx.Done():
			return time.Since(start)
		}
	}
}

// waitLate waits for a late result of a call selected by match. See waitFor.
func (r *asyncRuntime) waitLate(ctx context.Context, match func(*asyncTask) bool, limit time.Duration) time.Duration {
	return r.waitFor(ctx, match, func(t *asyncTask) bool {
		return t.state.terminal() && t.delivery == deliveryFirstSent
	}, limit)
}

// suppress cancels the calls with the given IDs at the provider's request and
// drops their results: the provider has told the model they did not happen.
func (r *asyncRuntime) suppress(callIDs []string) {
	r.mu.Lock()
	var stopped []*asyncTask
	for _, id := range callIDs {
		t, ok := r.byCall[id]
		if !ok || t.delivery == deliveryResultSent {
			continue
		}
		t.delivery = deliverySuppressed
		stopped = append(stopped, t)
	}
	r.notifyLocked()
	r.mu.Unlock()

	for _, t := range stopped {
		t.requestStop()
	}
}

// cancelTask cancels one call. It returns false when the call has already
// finished.
func (r *asyncRuntime) cancelTask(t *asyncTask) bool {
	r.mu.Lock()
	terminal := t.state.terminal()
	r.mu.Unlock()
	if terminal {
		return false
	}
	t.requestStop()
	return true
}

func (r *asyncRuntime) task(taskID string) (*asyncTask, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	t, ok := r.tasks[taskID]
	return t, ok
}

// close cancels every call that is still running, waits for the goroutines of
// all calls to return, and returns the final results that the model has not
// received for calls whose first result it has received. A call stopped here
// gets a failed result that says its outcome is unknown.
//
// Results that were queued for a request that did not complete are not
// returned: whether the provider recorded them is unknown, and returning them
// could send a second result for the same call.
//
// Cancellation is cooperative: close waits for Tool.Run to return, so a tool
// that ignores its context delays close until it returns.
func (r *asyncRuntime) close() []FunctionResponse {
	r.mu.Lock()
	r.closed = true
	r.mu.Unlock()

	r.cancel()
	r.wg.Wait()

	r.mu.Lock()
	defer r.mu.Unlock()
	tasks := r.lateResultsLocked(nil)
	results := make([]FunctionResponse, 0, len(tasks))
	for _, t := range tasks {
		t.delivery = deliveryResultQueued
		results = append(results, t.result)
	}
	return results
}

// confirmClosed marks the results returned by close as delivered, once they
// are recorded in the session history.
func (r *asyncRuntime) confirmClosed() {
	r.confirm()
}
