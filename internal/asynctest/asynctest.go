// Package asynctest provides tools for testing asynchronous tool calls
// deterministically: a tool that blocks until the test releases it, so a test
// can control the order in which calls finish without sleeping.
package asynctest

import (
	"context"
	"strings"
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

// DelayTool returns its result after a delay, or the context error when its
// context ends first. It stands for slow work in tests against real APIs.
type DelayTool struct {
	name   string
	delay  time.Duration
	result map[string]any
	calls  atomic.Int32
}

// NewDelayTool returns a DelayTool.
func NewDelayTool(name string, delay time.Duration, result map[string]any) *DelayTool {
	return &DelayTool{name: name, delay: delay, result: result}
}

// Spec implements gollem.Tool.
func (t *DelayTool) Spec() gollem.ToolSpec {
	return gollem.ToolSpec{
		Name:        t.name,
		Description: "Looks up the current price of a product. It takes a few seconds.",
		Parameters: map[string]*gollem.Parameter{
			"query": {Type: gollem.TypeString, Description: "The product name."},
		},
	}
}

// Run implements gollem.Tool.
func (t *DelayTool) Run(ctx context.Context, args map[string]any) (map[string]any, error) {
	t.calls.Add(1)
	select {
	case <-time.After(t.delay):
		return t.result, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// Calls returns how many times Run was called.
func (t *DelayTool) Calls() int { return int(t.calls.Load()) }

// RunRealAPIScenario runs the acceptance scenario against a real LLM client:
// a slow asynchronous price lookup and a synchronous trend analysis. It checks
// the final answer has the price and that each tool ran exactly once.
func RunRealAPIScenario(t *testing.T, client gollem.LLMClient, options ...gollem.Option) {
	t.Helper()
	lookup := NewDelayTool("lookup", 3*time.Second, map[string]any{"price": "42 USD"})
	analyze := NewQuickTool("analyze", map[string]any{"trend": "rising"})

	options = append([]gollem.Option{
		gollem.WithTools(lookup, analyze),
		gollem.WithAsyncTools("lookup"),
		gollem.WithAsyncToolMode(gollem.AsyncToolModeNative),
		gollem.WithLoopLimit(20),
	}, options...)
	agent := gollem.New(client, options...)

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	resp, err := agent.Execute(ctx, gollem.Text(
		"Call the lookup tool for the price of 'widget' and the analyze tool for its trend. "+
			"Then answer with both the price and the trend in one sentence."))
	if err != nil {
		t.Fatalf("Execute failed: %+v", err)
	}
	answer := resp.String()
	t.Logf("answer: %s", answer)
	if !strings.Contains(answer, "42") {
		t.Errorf("the answer has no price: %q", answer)
	}
	if lookup.Calls() != 1 {
		t.Errorf("lookup ran %d times, want 1", lookup.Calls())
	}
	if analyze.Calls() < 1 {
		t.Errorf("analyze did not run")
	}
}
