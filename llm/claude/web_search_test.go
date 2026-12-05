package claude_test

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/claude"
	"github.com/m-mizutani/gt"
)

const webSearchTestModel = "claude-sonnet-5-5"

var (
	_ gollem.WebSearch = (*claude.Client)(nil)
	_ gollem.WebSearch = (*claude.VertexClient)(nil)
)

// webSearchClients are the two clients that implement gollem.WebSearch.
var webSearchClients = []struct {
	name string
	new  func(t *testing.T, baseURL string) gollem.WebSearch
}{
	{
		name: "Anthropic API",
		new: func(t *testing.T, baseURL string) gollem.WebSearch {
			t.Helper()
			client, err := claude.New(context.Background(), "test-key",
				claude.WithBaseURL(baseURL), claude.WithModel(webSearchTestModel))
			gt.NoError(t, err).Required()
			return client
		},
	},
	{
		name: "Vertex AI",
		new: func(t *testing.T, baseURL string) gollem.WebSearch {
			t.Helper()
			anthropicClient := anthropic.NewClient(
				option.WithAPIKey("test-key"),
				option.WithBaseURL(baseURL),
				option.WithMaxRetries(0),
			)
			client := claude.NewVertexClientWithAnthropicClient(&anthropicClient, claude.WithVertexModel(webSearchTestModel))
			return client
		},
	},
}

// webSearchMessage is a response that searched once. The text cites the first
// result twice with the same text, then the second result, then the first
// result again with other text, and has a citation of another type.
const webSearchMessage = `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[
	{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"go latest release"}},
	{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[
		{"type":"web_search_result","url":"https://example.com/release","title":"Release notes","encrypted_content":"ENCRYPTED_1","page_age":"April 30, 2025"},
		{"type":"web_search_result","url":"https://example.com/blog","title":"Blog","encrypted_content":"ENCRYPTED_2"},
		{"type":"web_search_result","url":"https://example.com/other","title":"Other","encrypted_content":"ENCRYPTED_3"}
	]},
	{"type":"text","text":"Go 1.99 is out.","citations":[
		{"type":"web_search_result_location","url":"https://example.com/release","title":"Release notes","encrypted_index":"I1","cited_text":"Go 1.99 is released."},
		{"type":"web_search_result_location","url":"https://example.com/release","title":"Release notes","encrypted_index":"I1","cited_text":"Go 1.99 is released."}
	]},
	{"type":"text","text":"It adds features.","citations":[
		{"type":"web_search_result_location","url":"https://example.com/blog","title":"Blog","encrypted_index":"I2","cited_text":"New features arrive."},
		{"type":"web_search_result_location","url":"https://example.com/release","title":"Release notes","encrypted_index":"I3","cited_text":"It is faster."},
		{"type":"char_location","cited_text":"not a web citation","document_index":0,"document_title":"doc","start_char_index":0,"end_char_index":5}
	]}
],"stop_reason":"end_turn","usage":{"input_tokens":100,"output_tokens":50,"cache_creation_input_tokens":10,"cache_read_input_tokens":20,"server_tool_use":{"web_search_requests":1}}}`

func TestWebSearchRequest(t *testing.T) {
	type testCase struct {
		opts []gollem.WebSearchOption
		// expectedTool is the web search tool expected in the request.
		expectedTool string
	}

	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			for _, c := range webSearchClients {
				t.Run(c.name, func(t *testing.T) {
					ss := newScriptedServer(t, webSearchMessage, nil)
					_, err := c.new(t, ss.srv.URL).WebSearch(context.Background(), "go latest release", tc.opts...)
					gt.NoError(t, err).Required()

					body := ss.lastBody(t)
					var tools []json.RawMessage
					gt.NoError(t, json.Unmarshal(body["tools"], &tools)).Required()
					gt.A(t, tools).Length(1).Required()
					assertJSONEqual(t, tc.expectedTool, tools[0])
					assertJSONEqual(t, `{"type":"tool","name":"web_search"}`, body["tool_choice"])

					// The query is the user message, and no response schema is sent.
					messages := recordedMessages(t, body)
					gt.A(t, messages).Length(1).Required()
					gt.Equal(t, "user", messages[0].Role)
					gt.Equal(t, "go latest release", messages[0].Content[0]["text"])
					_, hasOutputConfig := body["output_config"]
					gt.False(t, hasOutputConfig)
					gt.Equal(t, `"`+webSearchTestModel+`"`, string(body["model"]))
				})
			}
		}
	}

	t.Run("no domains", runTest(testCase{
		expectedTool: `{"type":"web_search_20250305","name":"web_search","max_uses":1}`,
	}))
	t.Run("allowed domains", runTest(testCase{
		opts:         []gollem.WebSearchOption{gollem.WithWebSearchAllowedDomains("example.com", "example.org")},
		expectedTool: `{"type":"web_search_20250305","name":"web_search","max_uses":1,"allowed_domains":["example.com","example.org"]}`,
	}))
	t.Run("blocked domains", runTest(testCase{
		opts:         []gollem.WebSearchOption{gollem.WithWebSearchBlockedDomains("example.net")},
		expectedTool: `{"type":"web_search_20250305","name":"web_search","max_uses":1,"blocked_domains":["example.net"]}`,
	}))
}

func TestWebSearchInvalidDomains(t *testing.T) {
	for _, c := range webSearchClients {
		t.Run(c.name, func(t *testing.T) {
			ss := newScriptedServer(t, webSearchMessage, nil)
			_, err := c.new(t, ss.srv.URL).WebSearch(context.Background(), "q",
				gollem.WithWebSearchAllowedDomains("example.com"), gollem.WithWebSearchBlockedDomains("example.org"))
			gt.True(t, errors.Is(err, gollem.ErrInvalidParameter))
			// Nothing was sent.
			gt.A(t, ss.bodies).Length(0)
		})
	}
}

func TestWebSearchResponse(t *testing.T) {
	for _, c := range webSearchClients {
		t.Run(c.name, func(t *testing.T) {
			ss := newScriptedServer(t, webSearchMessage, nil)
			res, err := c.new(t, ss.srv.URL).WebSearch(context.Background(), "latest go")
			gt.NoError(t, err).Required()

			gt.Equal(t, &gollem.WebSearchResult{
				Query: "go latest release",
				Results: []gollem.SearchResult{
					{
						URL:      "https://example.com/release",
						Title:    "Release notes",
						PageAge:  "April 30, 2025",
						Excerpts: []string{"Go 1.99 is released.", "It is faster."},
					},
					{URL: "https://example.com/blog", Title: "Blog", Excerpts: []string{"New features arrive."}},
					{URL: "https://example.com/other", Title: "Other"},
				},
				InputToken:              130,
				OutputToken:             50,
				CacheCreationInputToken: 10,
				CacheReadInputToken:     20,
				WebSearchRequests:       1,
			}, res)
		})
	}
}

func TestWebSearchError(t *testing.T) {
	const message = `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[
		{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"q"}},
		{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":{"type":"web_search_tool_result_error","error_code":"too_many_requests"}},
		{"type":"text","text":"The search failed."}
	],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1,"server_tool_use":{"web_search_requests":0}}}`

	for _, c := range webSearchClients {
		t.Run(c.name, func(t *testing.T) {
			ss := newScriptedServer(t, message, nil)
			res, err := c.new(t, ss.srv.URL).WebSearch(context.Background(), "q")
			gt.Nil(t, res)
			var wsErr *gollem.WebSearchError
			gt.True(t, errors.As(err, &wsErr)).Required()
			gt.Equal(t, "too_many_requests", wsErr.Code)
			gt.False(t, errors.Is(err, gollem.ErrNoWebSearch))
		})
	}
}

func TestWebSearchNotSearched(t *testing.T) {
	const message = `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[
		{"type":"text","text":"I already know the answer."}
	],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`

	for _, c := range webSearchClients {
		t.Run(c.name, func(t *testing.T) {
			ss := newScriptedServer(t, message, nil)
			res, err := c.new(t, ss.srv.URL).WebSearch(context.Background(), "q")
			gt.Nil(t, res)
			gt.True(t, errors.Is(err, gollem.ErrNoWebSearch))
		})
	}
}

func TestWebSearchLive(t *testing.T) {
	apiKey, ok := os.LookupEnv("TEST_CLAUDE_API_KEY")
	if !ok {
		t.Skip("TEST_CLAUDE_API_KEY is not set")
	}

	ctx, cancel := context.WithTimeout(context.Background(), testTimeout)
	defer cancel()

	client, err := claude.New(ctx, apiKey)
	gt.NoError(t, err).Required()

	// The request sets tool_choice to the web search tool, so this also checks
	// that the API accepts tool_choice for a server tool.
	res, err := client.WebSearch(ctx, "latest stable release of the Go programming language")
	gt.NoError(t, err).Required()
	gt.NotEqual(t, "", res.Query)
	gt.A(t, res.Results).Longer(0)
	gt.Equal(t, 1, res.WebSearchRequests)
	t.Logf("result: %+v", res)
}
