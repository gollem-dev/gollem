// Package asynctest provides tools for testing asynchronous tool calls
// deterministically: a tool that blocks until the test releases it, so a test
// can control the order in which calls finish without sleeping.
package asynctest

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gollem-dev/gollem"
)

// Timeout bounds every blocking step of a test.
const Timeout = 10 * time.Second

// BarrierTool blocks in Run until Release is called or its context ends.
type BarrierTool struct {
	name    string
	result  map[string]any
	release chan struct{}
	once    sync.Once
	started chan struct{}
	start   sync.Once
	calls   atomic.Int32
	done    atomic.Bool
	argsMu  sync.Mutex
	args    []map[string]any
}

// NewBarrierTool returns a BarrierTool that returns result once released.
func NewBarrierTool(name string, result map[string]any) *BarrierTool {
	return &BarrierTool{
		name:    name,
		result:  result,
		release: make(chan struct{}),
		started: make(chan struct{}),
	}
}

// Spec implements gollem.Tool.
func (t *BarrierTool) Spec() gollem.ToolSpec {
	return gollem.ToolSpec{
		Name:        t.name,
		Description: "A slow tool used by tests.",
		Parameters: map[string]*gollem.Parameter{
			"query": {Type: gollem.TypeString, Description: "What to look up."},
		},
	}
}

// Run implements gollem.Tool.
func (t *BarrierTool) Run(ctx context.Context, args map[string]any) (map[string]any, error) {
	t.calls.Add(1)
	t.argsMu.Lock()
	t.args = append(t.args, args)
	t.argsMu.Unlock()
	t.start.Do(func() { close(t.started) })
	select {
	case <-t.release:
		t.done.Store(true)
		return t.result, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// Release lets Run return its result.
func (t *BarrierTool) Release() {
	t.once.Do(func() { close(t.release) })
}

// WaitStarted fails the test unless Run starts within Timeout.
func (t *BarrierTool) WaitStarted(tb testing.TB) {
	tb.Helper()
	select {
	case <-t.started:
	case <-time.After(Timeout):
		tb.Fatalf("%s did not start", t.name)
	}
}

// WaitStartedOrTimeout waits until Run starts or Timeout passes. Unlike
// WaitStarted it does not report to a test, so a goroutine other than the
// test's own may call it.
func (t *BarrierTool) WaitStartedOrTimeout() bool {
	select {
	case <-t.started:
		return true
	case <-time.After(Timeout):
		return false
	}
}

// Calls returns how many times Run was called.
func (t *BarrierTool) Calls() int { return int(t.calls.Load()) }

// Args returns the arguments of every call of Run, in call order.
func (t *BarrierTool) Args() []map[string]any {
	t.argsMu.Lock()
	defer t.argsMu.Unlock()
	return append([]map[string]any(nil), t.args...)
}

// Done reports whether Run has returned its result.
func (t *BarrierTool) Done() bool { return t.done.Load() }

// QuickTool returns its result at once.
type QuickTool struct {
	name   string
	result map[string]any
	calls  atomic.Int32
}

// NewQuickTool returns a QuickTool.
func NewQuickTool(name string, result map[string]any) *QuickTool {
	return &QuickTool{name: name, result: result}
}

// Spec implements gollem.Tool.
func (t *QuickTool) Spec() gollem.ToolSpec {
	return gollem.ToolSpec{
		Name:        t.name,
		Description: "A fast tool used by tests.",
		Parameters: map[string]*gollem.Parameter{
			"query": {Type: gollem.TypeString, Description: "What to analyze."},
		},
	}
}

// Run implements gollem.Tool.
func (t *QuickTool) Run(ctx context.Context, args map[string]any) (map[string]any, error) {
	t.calls.Add(1)
	return t.result, nil
}

// Calls returns how many times Run was called.
func (t *QuickTool) Calls() int { return int(t.calls.Load()) }
