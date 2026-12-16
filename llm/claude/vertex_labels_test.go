package claude_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/claude"
	"github.com/m-mizutani/gt"
)

const vertexHeaderLabelPrefix = "x-goog-agent-platform-observability-label-"

// headerRecordingServer answers Messages API calls and records the request
// headers of each call.
type headerRecordingServer struct {
	srv     *httptest.Server
	mu      sync.Mutex
	headers []http.Header
}

func newHeaderRecordingServer(t *testing.T) *headerRecordingServer {
	t.Helper()
	s := &headerRecordingServer{}
	s.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		var body map[string]json.RawMessage
		if err := json.Unmarshal(raw, &body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		s.mu.Lock()
		s.headers = append(s.headers, r.Header.Clone())
		s.mu.Unlock()

		if string(body["stream"]) == "true" {
			w.Header().Set("Content-Type", "text/event-stream")
			events := append([][2]string{
				{"message_start", sseMessageStart},
				{"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`},
				{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}`},
				{"content_block_stop", `{"type":"content_block_stop","index":0}`},
			}, sseMessageEnd...)
			for _, ev := range events {
				_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", ev[0], ev[1])
			}
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)
	}))
	t.Cleanup(s.srv.Close)
	return s
}

func (s *headerRecordingServer) session(t *testing.T, options ...claude.VertexOption) gollem.Session {
	t.Helper()
	anthropicClient := anthropic.NewClient(
		option.WithAPIKey("test-key"),
		option.WithBaseURL(s.srv.URL),
		option.WithMaxRetries(0),
	)
	client := claude.NewVertexClientWithAnthropicClient(&anthropicClient,
		append([]claude.VertexOption{claude.WithVertexModel("claude-test")}, options...)...)
	session, err := client.NewSession(context.Background())
	gt.NoError(t, err)
	return session
}

func (s *headerRecordingServer) lastHeader(t *testing.T) http.Header {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	gt.A(t, s.headers).Longer(0).Required()
	return s.headers[len(s.headers)-1]
}

func TestVertexHeaderLabels(t *testing.T) {
	input := []gollem.Input{gollem.Text("hi")}

	t.Run("Generate merges client and context labels", func(t *testing.T) {
		srv := newHeaderRecordingServer(t)
		session := srv.session(t, claude.WithVertexHeaderLabels(map[string]string{"app": "bot", "env": "prod"}))
		ctx := claude.ContextWithVertexHeaderLabels(context.Background(), map[string]string{"env": "staging"})

		_, err := session.Generate(ctx, input)
		gt.NoError(t, err)
		h := srv.lastHeader(t)
		gt.Equal(t, "bot", h.Get("X-Goog-Agent-Platform-Observability-Label-App"))
		gt.Equal(t, "staging", h.Get(vertexHeaderLabelPrefix+"env"))
	})

	t.Run("keys differing only in case resolve to the context value", func(t *testing.T) {
		srv := newHeaderRecordingServer(t)
		session := srv.session(t, claude.WithVertexHeaderLabels(map[string]string{"tenant": "default"}))
		ctx := claude.ContextWithVertexHeaderLabels(context.Background(), map[string]string{"Tenant": "t-42"})
		for range 10 {
			_, err := session.Generate(ctx, input)
			gt.NoError(t, err)
			gt.Equal(t, []string{"t-42"}, srv.lastHeader(t).Values(vertexHeaderLabelPrefix+"tenant"))
		}
	})

	t.Run("Stream sends the labels", func(t *testing.T) {
		srv := newHeaderRecordingServer(t)
		session := srv.session(t, claude.WithVertexHeaderLabels(map[string]string{"app": "bot"}))

		ch, err := session.Stream(context.Background(), input)
		gt.NoError(t, err)
		_, texts, _, err := collectStream(t, ch)
		gt.NoError(t, err)
		gt.Equal(t, []string{"ok"}, texts)
		gt.Equal(t, "bot", srv.lastHeader(t).Get(vertexHeaderLabelPrefix+"app"))
	})

	t.Run("no labels sends no label header", func(t *testing.T) {
		srv := newHeaderRecordingServer(t)
		session := srv.session(t)

		_, err := session.Generate(context.Background(), input)
		gt.NoError(t, err)
		for name := range srv.lastHeader(t) {
			gt.False(t, strings.HasPrefix(strings.ToLower(name), vertexHeaderLabelPrefix))
		}
	})

	t.Run("an invalid context label fails before the request", func(t *testing.T) {
		srv := newHeaderRecordingServer(t)
		session := srv.session(t)
		ctx := claude.ContextWithVertexHeaderLabels(context.Background(), map[string]string{"a b": "v"})

		_, err := session.Generate(ctx, input)
		gt.Error(t, err)
		_, err = session.Stream(ctx, input)
		gt.Error(t, err)
		srv.mu.Lock()
		defer srv.mu.Unlock()
		gt.A(t, srv.headers).Length(0)
	})

	t.Run("NewWithVertex rejects an invalid client label before GCP auth", func(t *testing.T) {
		client, err := claude.NewWithVertex(context.Background(), "us-central1", "test-project",
			claude.WithVertexHeaderLabels(map[string]string{"a b": "v"}))
		gt.Error(t, err)
		gt.Nil(t, client)
		gt.S(t, err.Error()).Contains("header label")
	})
}
