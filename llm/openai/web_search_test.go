package openai_test

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/openai"
	"github.com/m-mizutani/gt"
)

// webSearchServer is a local Responses API endpoint that records the last
// request body and answers with a fixed response.
type webSearchServer struct {
	srv    *httptest.Server
	bodies []map[string]json.RawMessage
}

func newWebSearchServer(t *testing.T, response string) *webSearchServer {
	t.Helper()
	ws := &webSearchServer{}
	ws.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/responses" {
			http.Error(w, "unexpected path "+r.URL.Path, http.StatusNotFound)
			return
		}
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
		ws.bodies = append(ws.bodies, body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, response)
	}))
	t.Cleanup(ws.srv.Close)
	return ws
}

func (ws *webSearchServer) client(t *testing.T) *openai.Client {
	t.Helper()
	client, err := openai.New(context.Background(), "test-key",
		openai.WithBaseURL(ws.srv.URL+"/v1"), openai.WithModel("gpt-test"))
	gt.NoError(t, err).Required()
	return client
}

func assertJSON(t *testing.T, expected string, actual json.RawMessage) {
	t.Helper()
	var want, got any
	gt.NoError(t, json.Unmarshal([]byte(expected), &want)).Required()
	gt.NoError(t, json.Unmarshal(actual, &got)).Required()
	gt.Equal(t, want, got)
}

// webSearchResponse is a response that searched once and cited two pages.
const webSearchResponse = `{"id":"resp_1","object":"response","created_at":1,"status":"completed","model":"gpt-test",
"output":[
	{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"go latest release",
		"sources":[{"type":"url","url":"https://example.com/release"},{"type":"url","url":"https://example.com/blog"}]}},
	{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[
		{"type":"output_text","text":"Go 1.99 is out.","annotations":[
			{"type":"url_citation","start_index":0,"end_index":15,"url":"https://example.com/release","title":"Release notes"},
			{"type":"url_citation","start_index":0,"end_index":15,"url":"https://example.com/other","title":"Other"}
		]}
	]}
],
"usage":{"input_tokens":100,"input_tokens_details":{"cached_tokens":20,"cache_write_tokens":10},"output_tokens":50,"total_tokens":150}}`

func TestWebSearchRequest(t *testing.T) {
	type testCase struct {
		opts         []gollem.WebSearchOption
		expectedTool string
	}

	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			ws := newWebSearchServer(t, webSearchResponse)
			_, err := ws.client(t).WebSearch(context.Background(), "go latest release", tc.opts...)
			gt.NoError(t, err).Required()

			gt.A(t, ws.bodies).Length(1).Required()
			body := ws.bodies[0]
			assertJSON(t, `[`+tc.expectedTool+`]`, body["tools"])
			assertJSON(t, `{"type":"web_search"}`, body["tool_choice"])
			assertJSON(t, `1`, body["max_tool_calls"])
			assertJSON(t, `["web_search_call.action.sources"]`, body["include"])
			assertJSON(t, `"go latest release"`, body["input"])
			assertJSON(t, `"gpt-test"`, body["model"])
		}
	}

	t.Run("no domains", runTest(testCase{
		expectedTool: `{"type":"web_search"}`,
	}))
	t.Run("allowed domains", runTest(testCase{
		opts:         []gollem.WebSearchOption{gollem.WithWebSearchAllowedDomains("example.com")},
		expectedTool: `{"type":"web_search","filters":{"allowed_domains":["example.com"]}}`,
	}))
	t.Run("blocked domains", runTest(testCase{
		opts:         []gollem.WebSearchOption{gollem.WithWebSearchBlockedDomains("example.org")},
		expectedTool: `{"type":"web_search","filters":{"blocked_domains":["example.org"]}}`,
	}))
}

func TestWebSearchInvalidDomains(t *testing.T) {
	ws := newWebSearchServer(t, webSearchResponse)
	_, err := ws.client(t).WebSearch(context.Background(), "q",
		gollem.WithWebSearchAllowedDomains("example.com"), gollem.WithWebSearchBlockedDomains("example.org"))
	gt.True(t, errors.Is(err, gollem.ErrInvalidParameter))
	gt.A(t, ws.bodies).Length(0)
}

func TestWebSearchResponse(t *testing.T) {
	ws := newWebSearchServer(t, webSearchResponse)
	res, err := ws.client(t).WebSearch(context.Background(), "latest go")
	gt.NoError(t, err).Required()
	gt.Equal(t, &gollem.WebSearchResult{
		Query: "go latest release",
		Results: []gollem.SearchResult{
			{URL: "https://example.com/release", Title: "Release notes"},
			{URL: "https://example.com/blog"},
			{URL: "https://example.com/other", Title: "Other"},
		},
		InputToken:              100,
		OutputToken:             50,
		CacheCreationInputToken: 10,
		CacheReadInputToken:     20,
		WebSearchRequests:       1,
	}, res)
}

func TestWebSearchError(t *testing.T) {
	const response = `{"id":"resp_1","object":"response","created_at":1,"status":"completed","model":"gpt-test",
"output":[{"type":"web_search_call","id":"ws_1","status":"failed","action":{"type":"search","query":"q"}}],
"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`
	ws := newWebSearchServer(t, response)
	res, err := ws.client(t).WebSearch(context.Background(), "q")
	gt.Nil(t, res)
	var wsErr *gollem.WebSearchError
	gt.True(t, errors.As(err, &wsErr)).Required()
	gt.Equal(t, "failed", wsErr.Code)
}

func TestWebSearchNotSearched(t *testing.T) {
	const response = `{"id":"resp_1","object":"response","created_at":1,"status":"completed","model":"gpt-test",
"output":[{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"I know."}]}],
"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`
	ws := newWebSearchServer(t, response)
	res, err := ws.client(t).WebSearch(context.Background(), "q")
	gt.Nil(t, res)
	gt.True(t, errors.Is(err, gollem.ErrNoWebSearch))
}

func TestWebSearchLive(t *testing.T) {
	apiKey, ok := os.LookupEnv("TEST_OPENAI_API_KEY")
	if !ok {
		t.Skip("TEST_OPENAI_API_KEY is not set")
	}
	ctx := context.Background()
	client, err := openai.New(ctx, apiKey)
	gt.NoError(t, err).Required()
	res, err := client.WebSearch(ctx, "latest stable release of the Go programming language")
	gt.NoError(t, err).Required()
	gt.NotEqual(t, "", res.Query)
	gt.A(t, res.Results).Longer(0)
	t.Logf("result: %+v", res)
}
