package ollama_test

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/ollama"
	"github.com/m-mizutani/gt"
)

func TestWebSearch(t *testing.T) {
	var gotPath, gotAuth string
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath, gotAuth = r.URL.Path, r.Header.Get("Authorization")
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if err := json.Unmarshal(raw, &gotBody); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"results":[
			{"title":"Release notes","url":"https://example.com/release","content":"Go 1.99 is released."},
			{"title":"Blog","url":"https://example.com/blog","content":""}
		]}`)
	}))
	t.Cleanup(srv.Close)

	ctx := context.Background()
	client, err := ollama.New(ctx, "test-model", ollama.WithBaseURL(srv.URL), ollama.WithAPIKey("test-key"))
	gt.NoError(t, err).Required()
	res, err := client.WebSearch(ctx, "go latest release")
	gt.NoError(t, err).Required()

	gt.Equal(t, "/api/web_search", gotPath)
	gt.Equal(t, "Bearer test-key", gotAuth)
	gt.Equal(t, map[string]any{"query": "go latest release"}, gotBody)
	gt.Equal(t, &gollem.WebSearchResult{
		Query: "go latest release",
		Results: []gollem.SearchResult{
			{URL: "https://example.com/release", Title: "Release notes", Excerpts: []string{"Go 1.99 is released."}},
			{URL: "https://example.com/blog", Title: "Blog"},
		},
		WebSearchRequests: 1,
	}, res)
}

func TestWebSearchDomainsUnsupported(t *testing.T) {
	type testCase struct {
		opts     []gollem.WebSearchOption
		expected error
	}

	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			ctx := context.Background()
			// The base URL is never reached: the options are rejected first.
			client, err := ollama.New(ctx, "test-model", ollama.WithBaseURL("http://127.0.0.1:1"))
			gt.NoError(t, err).Required()
			res, err := client.WebSearch(ctx, "q", tc.opts...)
			gt.Nil(t, res)
			gt.True(t, errors.Is(err, tc.expected))
		}
	}

	t.Run("allowed and blocked domains", runTest(testCase{
		opts: []gollem.WebSearchOption{
			gollem.WithWebSearchAllowedDomains("example.com"), gollem.WithWebSearchBlockedDomains("example.org"),
		},
		expected: gollem.ErrInvalidParameter,
	}))
	t.Run("allowed domains", runTest(testCase{
		opts:     []gollem.WebSearchOption{gollem.WithWebSearchAllowedDomains("example.com")},
		expected: gollem.ErrUnsupportedOperation,
	}))
	t.Run("blocked domains", runTest(testCase{
		opts:     []gollem.WebSearchOption{gollem.WithWebSearchBlockedDomains("example.org")},
		expected: gollem.ErrUnsupportedOperation,
	}))
}
