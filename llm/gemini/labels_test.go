package gemini_test

import (
	"context"
	"net/http"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/gemini"
	"github.com/m-mizutani/gt"
	"google.golang.org/genai"
)

const headerLabelPrefix = "x-goog-agent-platform-observability-label-"

// labelRecorder is an apiClient mock that records the config of every
// Generate and Stream call.
type labelRecorder struct {
	*apiClientMock
	configs []*genai.GenerateContentConfig
}

func newLabelRecorder() *labelRecorder {
	r := &labelRecorder{}
	resp := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "ok"}}}},
		},
	}
	r.apiClientMock = &apiClientMock{
		GenerateContentFunc: func(ctx context.Context, model string, contents []*genai.Content, config *genai.GenerateContentConfig) (*genai.GenerateContentResponse, error) {
			r.configs = append(r.configs, config)
			return resp, nil
		},
		GenerateContentStreamFunc: func(ctx context.Context, model string, contents []*genai.Content, config *genai.GenerateContentConfig) <-chan gemini.StreamResponse {
			r.configs = append(r.configs, config)
			ch := make(chan gemini.StreamResponse, 1)
			ch <- gemini.StreamResponse{Resp: resp}
			close(ch)
			return ch
		},
	}
	return r
}

// newLabelSession builds a session through Client.NewSession, so that the
// client's labels reach it as they do in production, and swaps in rec.
func newLabelSession(t *testing.T, rec *labelRecorder, options ...gemini.Option) gollem.Session {
	t.Helper()
	client := gemini.NewClientWithOptions(options...)
	session, err := client.NewSession(context.Background())
	gt.NoError(t, err)
	gemini.SetSessionAPIClient(session.(*gemini.Session), rec)
	return session
}

func generate(t *testing.T, ctx context.Context, session gollem.Session) {
	t.Helper()
	_, err := session.Generate(ctx, []gollem.Input{gollem.Text("hi")})
	gt.NoError(t, err)
}

func headerOf(cfg *genai.GenerateContentConfig) http.Header {
	if cfg.HTTPOptions == nil {
		return nil
	}
	return cfg.HTTPOptions.Headers
}

func TestWithLabels(t *testing.T) {
	t.Run("Generate sends the client labels", func(t *testing.T) {
		rec := newLabelRecorder()
		session := newLabelSession(t, rec, gemini.WithLabels(map[string]string{"team": "search"}))
		generate(t, context.Background(), session)
		gt.A(t, rec.configs).Length(1).Required()
		gt.Equal(t, map[string]string{"team": "search"}, rec.configs[0].Labels)
	})

	t.Run("Stream sends the client labels", func(t *testing.T) {
		rec := newLabelRecorder()
		session := newLabelSession(t, rec, gemini.WithLabels(map[string]string{"team": "search"}))
		ch, err := session.Stream(context.Background(), []gollem.Input{gollem.Text("hi")})
		gt.NoError(t, err)
		for resp := range ch {
			gt.NoError(t, resp.Error)
		}
		gt.A(t, rec.configs).Length(1).Required()
		gt.Equal(t, map[string]string{"team": "search"}, rec.configs[0].Labels)
	})

	t.Run("options given twice are merged", func(t *testing.T) {
		rec := newLabelRecorder()
		session := newLabelSession(t, rec,
			gemini.WithLabels(map[string]string{"a": "1", "b": "2"}),
			gemini.WithLabels(map[string]string{"b": "3"}),
		)
		generate(t, context.Background(), session)
		gt.Equal(t, map[string]string{"a": "1", "b": "3"}, rec.configs[0].Labels)
	})

	t.Run("changing the given map later has no effect", func(t *testing.T) {
		clientLabels := map[string]string{"team": "search"}
		ctxLabels := map[string]string{"tenant": "t-42"}
		rec := newLabelRecorder()
		session := newLabelSession(t, rec, gemini.WithLabels(clientLabels))
		ctx := gemini.ContextWithLabels(context.Background(), ctxLabels)
		clientLabels["team"] = "changed"
		ctxLabels["tenant"] = "changed"
		generate(t, ctx, session)
		gt.Equal(t, map[string]string{"team": "search", "tenant": "t-42"}, rec.configs[0].Labels)
	})

	t.Run("no labels leaves Labels and HTTPOptions nil", func(t *testing.T) {
		rec := newLabelRecorder()
		session := newLabelSession(t, rec)
		generate(t, context.Background(), session)
		gt.Nil(t, rec.configs[0].Labels)
		gt.Nil(t, rec.configs[0].HTTPOptions)
	})
}

func TestWithHeaderLabels(t *testing.T) {
	t.Run("Generate sends the client header labels", func(t *testing.T) {
		rec := newLabelRecorder()
		session := newLabelSession(t, rec, gemini.WithHeaderLabels(map[string]string{"app": "bot"}))
		generate(t, context.Background(), session)
		gt.Equal(t, "bot", headerOf(rec.configs[0]).Get(headerLabelPrefix+"app"))
		gt.Nil(t, rec.configs[0].Labels)
	})

	t.Run("New rejects an invalid header label before reaching GCP", func(t *testing.T) {
		for _, key := range []string{"", "a b", "a\nb"} {
			_, err := gemini.New(context.Background(), "test-project", "test-location",
				gemini.WithHeaderLabels(map[string]string{key: "v"}))
			gt.Error(t, err)
			gt.S(t, err.Error()).Contains("header label")
		}
	})
}

func TestContextWithLabels(t *testing.T) {
	t.Run("context labels alone are sent", func(t *testing.T) {
		rec := newLabelRecorder()
		session := newLabelSession(t, rec)
		ctx := gemini.ContextWithLabels(context.Background(), map[string]string{"tenant": "t-42"})
		ctx = gemini.ContextWithHeaderLabels(ctx, map[string]string{"job": "j1"})
		generate(t, ctx, session)
		gt.Equal(t, map[string]string{"tenant": "t-42"}, rec.configs[0].Labels)
		gt.Equal(t, "j1", headerOf(rec.configs[0]).Get(headerLabelPrefix+"job"))
	})

	t.Run("nested contexts merge and the parent is unchanged", func(t *testing.T) {
		rec := newLabelRecorder()
		session := newLabelSession(t, rec)
		parent := gemini.ContextWithLabels(context.Background(), map[string]string{"a": "1"})
		child := gemini.ContextWithLabels(parent, map[string]string{"b": "2"})
		generate(t, child, session)
		generate(t, parent, session)
		gt.Equal(t, map[string]string{"a": "1", "b": "2"}, rec.configs[0].Labels)
		gt.Equal(t, map[string]string{"a": "1"}, rec.configs[1].Labels)
	})

	t.Run("context wins over the client for an equal key", func(t *testing.T) {
		rec := newLabelRecorder()
		session := newLabelSession(t, rec,
			gemini.WithLabels(map[string]string{"env": "prod", "team": "search"}),
			gemini.WithHeaderLabels(map[string]string{"env": "prod", "app": "bot"}),
		)
		ctx := gemini.ContextWithLabels(context.Background(), map[string]string{"env": "staging"})
		ctx = gemini.ContextWithHeaderLabels(ctx, map[string]string{"env": "staging"})
		generate(t, ctx, session)
		gt.Equal(t, map[string]string{"env": "staging", "team": "search"}, rec.configs[0].Labels)
		h := headerOf(rec.configs[0])
		gt.Equal(t, "staging", h.Get(headerLabelPrefix+"env"))
		gt.Equal(t, "bot", h.Get(headerLabelPrefix+"app"))
	})

	t.Run("header label keys differing only in case resolve to the context value", func(t *testing.T) {
		rec := newLabelRecorder()
		session := newLabelSession(t, rec, gemini.WithHeaderLabels(map[string]string{"tenant": "default"}))
		ctx := gemini.ContextWithHeaderLabels(context.Background(), map[string]string{"Tenant": "t-42"})
		for range 20 {
			generate(t, ctx, session)
		}
		for _, cfg := range rec.configs {
			gt.Equal(t, []string{"t-42"}, headerOf(cfg).Values(headerLabelPrefix+"tenant"))
		}
	})

	t.Run("an invalid context header label fails before the request", func(t *testing.T) {
		for _, labels := range []map[string]string{{"a:b": "v"}, {"a": "x\r\ny"}, {"a": "x\x01y"}} {
			rec := newLabelRecorder()
			session := newLabelSession(t, rec)
			ctx := gemini.ContextWithHeaderLabels(context.Background(), labels)

			_, err := session.Generate(ctx, []gollem.Input{gollem.Text("hi")})
			gt.Error(t, err)

			_, err = session.Stream(ctx, []gollem.Input{gollem.Text("hi")})
			gt.Error(t, err)
			gt.A(t, rec.configs).Length(0)

			// WebSearch validates before it reaches the genai client, so a
			// client without one is enough here.
			_, err = gemini.NewClientWithOptions().WebSearch(ctx, "q")
			gt.Error(t, err)
		}
	})
}
