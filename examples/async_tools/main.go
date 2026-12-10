// Command async_tools runs one agent with a slow tool that runs
// asynchronously and a fast tool that runs synchronously, on Claude, OpenAI or
// Gemini, natively or emulated.
//
//	go run ./examples/async_tools --provider claude --model <model>
//	go run ./examples/async_tools --provider openai --model <model>
//	go run ./examples/async_tools --provider gemini --model <live model>
//	go run ./examples/async_tools --provider openai --mode emulated
//
// Credentials come from ANTHROPIC_API_KEY, OPENAI_API_KEY, or
// GEMINI_PROJECT_ID and GEMINI_LOCATION (Vertex AI).
package main

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"time"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/claude"
	"github.com/gollem-dev/gollem/llm/gemini"
	"github.com/gollem-dev/gollem/llm/openai"
	"github.com/m-mizutani/goerr/v2"
	"github.com/urfave/cli/v3"
)

// lookupPrice stands for slow work, such as a remote search.
type lookupPrice struct{}

func (lookupPrice) Spec() gollem.ToolSpec {
	return gollem.ToolSpec{
		Name:        "lookup_price",
		Description: "Looks up the current price of a product. It takes several seconds.",
		Parameters: map[string]*gollem.Parameter{
			"product": {Type: gollem.TypeString, Description: "The product name.", Required: true},
		},
	}
}

func (lookupPrice) Run(ctx context.Context, args map[string]any) (map[string]any, error) {
	select {
	case <-time.After(5 * time.Second):
		return map[string]any{"product": args["product"], "price": "42 USD"}, nil
	case <-ctx.Done():
		// The agent cancels a running call when Execute ends or the
		// provider cancels the call.
		return nil, ctx.Err()
	}
}

// analyzeTrend is fast and runs synchronously.
type analyzeTrend struct{}

func (analyzeTrend) Spec() gollem.ToolSpec {
	return gollem.ToolSpec{
		Name:        "analyze_trend",
		Description: "Returns the recent price trend of a product.",
		Parameters: map[string]*gollem.Parameter{
			"product": {Type: gollem.TypeString, Description: "The product name.", Required: true},
		},
	}
}

func (analyzeTrend) Run(ctx context.Context, args map[string]any) (map[string]any, error) {
	return map[string]any{"product": args["product"], "trend": "rising"}, nil
}

func newClient(ctx context.Context, cmd *cli.Command) (gollem.LLMClient, error) {
	model := cmd.String("model")
	switch cmd.String("provider") {
	case "claude":
		var opts []claude.Option
		if model != "" {
			opts = append(opts, claude.WithModel(model))
		}
		// Native support is read from the Models API; WithNativeAsyncTools
		// overrides it.
		return claude.New(ctx, cmd.String("anthropic-api-key"), opts...)
	case "openai":
		// Asynchronous calls exist only on the Responses API, and only for
		// some models, so native support is an explicit opt-in.
		opts := []openai.Option{openai.WithResponsesAPI(), openai.WithNativeAsyncTools(true)}
		if model != "" {
			opts = append(opts, openai.WithModel(model))
		}
		return openai.New(ctx, cmd.String("openai-api-key"), opts...)
	case "gemini":
		// Asynchronous function calling exists only on the Live API. The
		// Live connection closes when ctx ends.
		opts := []gemini.Option{gemini.WithLiveAPI(), gemini.WithNativeAsyncTools(true)}
		if model != "" {
			opts = append(opts, gemini.WithModel(model))
		}
		return gemini.New(ctx, cmd.String("gemini-project-id"), cmd.String("gemini-location"), opts...)
	}
	return nil, goerr.New("unknown provider", goerr.V("provider", cmd.String("provider")))
}

func run(ctx context.Context, cmd *cli.Command) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	client, err := newClient(ctx, cmd)
	if err != nil {
		return err
	}

	logger := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelDebug}))
	agent := gollem.New(client,
		gollem.WithTools(lookupPrice{}, analyzeTrend{}),
		// lookup_price runs in the background; the model keeps working.
		gollem.WithAsyncTools("lookup_price"),
		gollem.WithAsyncToolMode(gollem.AsyncToolMode(cmd.String("mode"))),
		gollem.WithAsyncToolTimeout(time.Minute),
		gollem.WithLogger(logger),
	)

	resp, err := agent.Execute(ctx, gollem.Text(
		"Find the price of the widget with lookup_price and its trend with analyze_trend, "+
			"then answer with both in one sentence."))
	if err != nil {
		return err
	}
	fmt.Println(resp.String())
	return nil
}

func main() {
	cmd := &cli.Command{
		Name:  "async_tools",
		Usage: "Run asynchronous tool calls on Claude, OpenAI or Gemini",
		Flags: []cli.Flag{
			&cli.StringFlag{Name: "provider", Value: "claude", Usage: "claude, openai or gemini"},
			&cli.StringFlag{Name: "model", Usage: "model name; the provider's default when empty"},
			&cli.StringFlag{Name: "mode", Value: string(gollem.AsyncToolModeAuto), Usage: "auto, native or emulated"},
			&cli.StringFlag{Name: "anthropic-api-key", Sources: cli.EnvVars("ANTHROPIC_API_KEY")},
			&cli.StringFlag{Name: "openai-api-key", Sources: cli.EnvVars("OPENAI_API_KEY")},
			&cli.StringFlag{Name: "gemini-project-id", Sources: cli.EnvVars("GEMINI_PROJECT_ID")},
			&cli.StringFlag{Name: "gemini-location", Sources: cli.EnvVars("GEMINI_LOCATION")},
		},
		Action: run,
	}
	if err := cmd.Run(context.Background(), os.Args); err != nil {
		fmt.Fprintf(os.Stderr, "error: %+v\n", err)
		os.Exit(1)
	}
}
