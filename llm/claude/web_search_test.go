package claude_test

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/claude"
	"github.com/m-mizutani/gt"
)

// The blocks below are what the API returns for a response that ran two web
// searches: one succeeded and one failed.
const (
	webSearchUseBlock1 = `{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"go latest release"}}`
	webSearchResult1   = `{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[` +
		`{"type":"web_search_result","url":"https://example.com/release","title":"Release notes","encrypted_content":"ENCRYPTED_1","page_age":"April 30, 2025"},` +
		`{"type":"web_search_result","url":"https://example.com/blog","title":"Blog","encrypted_content":"ENCRYPTED_2"}]}`
	webSearchUseBlock2 = `{"type":"server_tool_use","id":"srvtoolu_2","name":"web_search","input":{"query":"second query"}}`
	webSearchResult2   = `{"type":"web_search_tool_result","tool_use_id":"srvtoolu_2","content":{"type":"web_search_tool_result_error","error_code":"max_uses_exceeded"}}`
	webSearchCitation  = `{"type":"web_search_result_location","url":"https://example.com/release","title":"Release notes","encrypted_index":"INDEX_1","cited_text":"Go 1.99 is released."}`
	// charCitation is a citation of another type, which is not a web search
	// citation.
	charCitation  = `{"type":"char_location","cited_text":"other","document_index":0,"document_title":"doc","start_char_index":0,"end_char_index":5}`
	webSearchText = "The latest release is Go 1.99."
)

func webSearchMessageJSON() string {
	return `{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[` +
		webSearchUseBlock1 + `,` + webSearchResult1 + `,` + webSearchUseBlock2 + `,` + webSearchResult2 + `,` +
		`{"type":"text","text":"` + webSearchText + `","citations":[` + webSearchCitation + `,` + charCitation + `]}` +
		`],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":5,"server_tool_use":{"web_search_requests":2}}}`
}

// webSearchEvents is the streaming form of webSearchMessageJSON. The input of
// the first search arrives as input_json_delta fragments, and the input of the
// second only in content_block_start.
func webSearchEvents() [][2]string {
	return [][2]string{
		{"message_start", sseMessageStart},
		{"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}}}`},
		{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":"}}`},
		{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"go latest release\"}"}}`},
		{"content_block_stop", `{"type":"content_block_stop","index":0}`},
		{"content_block_start", `{"type":"content_block_start","index":1,"content_block":` + webSearchResult1 + `}`},
		{"content_block_stop", `{"type":"content_block_stop","index":1}`},
		{"content_block_start", `{"type":"content_block_start","index":2,"content_block":` + webSearchUseBlock2 + `}`},
		{"content_block_stop", `{"type":"content_block_stop","index":2}`},
		{"content_block_start", `{"type":"content_block_start","index":3,"content_block":` + webSearchResult2 + `}`},
		{"content_block_stop", `{"type":"content_block_stop","index":3}`},
		{"content_block_start", `{"type":"content_block_start","index":4,"content_block":{"type":"text","text":""}}`},
		{"content_block_delta", `{"type":"content_block_delta","index":4,"delta":{"type":"citations_delta","citation":` + webSearchCitation + `}}`},
		{"content_block_delta", `{"type":"content_block_delta","index":4,"delta":{"type":"citations_delta","citation":` + charCitation + `}}`},
		{"content_block_delta", `{"type":"content_block_delta","index":4,"delta":{"type":"text_delta","text":"` + webSearchText + `"}}`},
		{"content_block_stop", `{"type":"content_block_stop","index":4}`},
		{"message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5,"server_tool_use":{"web_search_requests":2}}}`},
		{"message_stop", `{"type":"message_stop"}`},
	}
}

func newWebSearchServer(t *testing.T) *scriptedServer {
	t.Helper()
	return newScriptedServer(t, webSearchMessageJSON(), webSearchEvents())
}

// webSearchOutput is what a call reports, gathered from every response of a
// stream.
type webSearchOutput struct {
	texts         []string
	functionCalls []*gollem.FunctionCall
	searches      []gollem.WebSearchCall
	citations     []gollem.WebSearchCitation
	requests      int
	finishReason  string
}

// sendWebSearch calls Generate or Stream and gathers the output. For a stream
// it also checks that WebSearchRequests is set on the response that carries
// FinishReason.
func (p requestPath) sendWebSearch(t *testing.T, session gollem.Session) webSearchOutput {
	t.Helper()
	ctx := context.Background()
	input := []gollem.Input{gollem.Text("question")}
	if !p.stream {
		resp, err := session.Generate(ctx, input)
		gt.NoError(t, err).Required()
		return webSearchOutput{
			texts:         resp.Texts,
			functionCalls: resp.FunctionCalls,
			searches:      resp.WebSearches,
			citations:     resp.WebSearchCitations,
			requests:      resp.WebSearchRequests,
			finishReason:  resp.FinishReason,
		}
	}

	ch, err := session.Stream(ctx, input)
	gt.NoError(t, err).Required()
	var out webSearchOutput
	for resp := range ch {
		gt.NoError(t, resp.Error).Required()
		out.texts = append(out.texts, resp.Texts...)
		out.functionCalls = append(out.functionCalls, resp.FunctionCalls...)
		out.searches = append(out.searches, resp.WebSearches...)
		out.citations = append(out.citations, resp.WebSearchCitations...)
		if resp.WebSearchRequests != 0 {
			gt.NotEqual(t, "", resp.FinishReason)
			out.requests = resp.WebSearchRequests
		}
		if resp.FinishReason != "" {
			out.finishReason = resp.FinishReason
		}
	}
	return out
}

// sentTools returns the "tools" field of a request body.
func sentTools(t *testing.T, body map[string]json.RawMessage) []map[string]any {
	t.Helper()
	raw, ok := body["tools"]
	if !ok {
		return nil
	}
	var tools []map[string]any
	gt.NoError(t, json.Unmarshal(raw, &tools)).Required()
	return tools
}

type webSearchTestTool struct{}

func (webSearchTestTool) Spec() gollem.ToolSpec {
	return gollem.ToolSpec{Name: "lookup", Description: "Look up a value"}
}

func (webSearchTestTool) Run(ctx context.Context, args map[string]any) (map[string]any, error) {
	return map[string]any{}, nil
}

func TestWebSearchRequest(t *testing.T) {
	const model = "claude-sonnet-5-5"

	type testCase struct {
		webSearch *gollem.WebSearch
		// expected is the web search tool expected after the function tool,
		// or nil when no web search tool is expected.
		expected map[string]any
	}

	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			for _, p := range requestPaths {
				t.Run(p.name, func(t *testing.T) {
					ss := newScriptedServer(t, messageJSON(`{"type":"text","text":"ok"}`), append([][2]string{
						{"message_start", sseMessageStart},
					}, sseMessageEnd...))
					opts := []gollem.SessionOption{gollem.WithSessionTools(webSearchTestTool{})}
					if tc.webSearch != nil {
						opts = append(opts, gollem.WithSessionWebSearch(*tc.webSearch))
					}
					session := p.newSession(t, ss.srv.URL, model, opts...)
					p.send(t, session)

					tools := sentTools(t, ss.lastBody(t))
					if tc.expected == nil {
						gt.A(t, tools).Length(1).Required()
						gt.Equal(t, "lookup", tools[0]["name"])
						return
					}
					gt.A(t, tools).Length(2).Required()
					gt.Equal(t, "lookup", tools[0]["name"])
					gt.Equal(t, tc.expected, tools[1])
				})
			}
		}
	}

	t.Run("blocked domains without max uses", runTest(testCase{
		webSearch: &gollem.WebSearch{BlockedDomains: []string{"example.org"}},
		expected: map[string]any{
			"type":            "web_search_20250305",
			"name":            "web_search",
			"blocked_domains": []any{"example.org"},
		},
	}))

	t.Run("allowed domains with max uses", runTest(testCase{
		webSearch: &gollem.WebSearch{AllowedDomains: []string{"example.com"}, MaxUses: 3},
		expected: map[string]any{
			"type":            "web_search_20250305",
			"name":            "web_search",
			"allowed_domains": []any{"example.com"},
			"max_uses":        float64(3),
		},
	}))

	t.Run("empty domain list is not sent", runTest(testCase{
		webSearch: &gollem.WebSearch{AllowedDomains: []string{}, BlockedDomains: []string{"example.org"}},
		expected: map[string]any{
			"type":            "web_search_20250305",
			"name":            "web_search",
			"blocked_domains": []any{"example.org"},
		},
	}))

	t.Run("web search not enabled", runTest(testCase{}))
}

func TestWebSearchUnreadableQuery(t *testing.T) {
	const model = "claude-sonnet-5-5"
	const useBlock = `{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":123}}`
	events := append([][2]string{
		{"message_start", sseMessageStart},
		{"content_block_start", `{"type":"content_block_start","index":0,"content_block":` + useBlock + `}`},
		{"content_block_stop", `{"type":"content_block_stop","index":0}`},
	}, sseMessageEnd...)

	for _, p := range requestPaths {
		t.Run(p.name, func(t *testing.T) {
			ss := newScriptedServer(t, messageJSON(useBlock), events)
			session := p.newSession(t, ss.srv.URL, model, gollem.WithSessionWebSearch(gollem.WebSearch{}))
			ctx := context.Background()
			input := []gollem.Input{gollem.Text("question")}

			if !p.stream {
				_, err := session.Generate(ctx, input)
				gt.Error(t, err)
			} else {
				ch, err := session.Stream(ctx, input)
				gt.NoError(t, err).Required()
				var streamErr error
				for resp := range ch {
					if resp.Error != nil {
						streamErr = resp.Error
					}
				}
				gt.Error(t, streamErr)
			}

			// The failed call is not added to the history.
			h, err := session.History()
			gt.NoError(t, err).Required()
			gt.A(t, h.Messages).Length(0)
		})
	}
}

func TestWebSearchInvalidConfig(t *testing.T) {
	type testCase struct {
		webSearch gollem.WebSearch
	}

	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			ctx := context.Background()
			opt := gollem.WithSessionWebSearch(tc.webSearch)

			client, err := claude.New(ctx, "test-key", claude.WithBaseURL("http://127.0.0.1:1/"))
			gt.NoError(t, err).Required()
			_, err = client.NewSession(ctx, opt)
			gt.True(t, errors.Is(err, gollem.ErrInvalidParameter))

			vertex := claude.NewVertexClientWithOptions()
			_, err = vertex.NewSession(ctx, opt)
			gt.True(t, errors.Is(err, gollem.ErrInvalidParameter))
		}
	}

	t.Run("allowed and blocked domains together", runTest(testCase{
		webSearch: gollem.WebSearch{AllowedDomains: []string{"example.com"}, BlockedDomains: []string{"example.org"}},
	}))

	t.Run("negative max uses", runTest(testCase{
		webSearch: gollem.WebSearch{MaxUses: -1},
	}))
}

func TestWebSearchResponse(t *testing.T) {
	const model = "claude-sonnet-5-5"
	expectedSearches := []gollem.WebSearchCall{
		{
			ID:    "srvtoolu_1",
			Query: "go latest release",
			Results: []gollem.WebSearchResult{
				{URL: "https://example.com/release", Title: "Release notes", PageAge: "April 30, 2025"},
				{URL: "https://example.com/blog", Title: "Blog"},
			},
		},
		{ID: "srvtoolu_2", Query: "second query", ErrorCode: "max_uses_exceeded"},
	}
	expectedCitations := []gollem.WebSearchCitation{
		{URL: "https://example.com/release", Title: "Release notes", CitedText: "Go 1.99 is released."},
	}

	for _, p := range requestPaths {
		t.Run(p.name, func(t *testing.T) {
			ss := newWebSearchServer(t)
			session := p.newSession(t, ss.srv.URL, model, gollem.WithSessionWebSearch(gollem.WebSearch{}))
			out := p.sendWebSearch(t, session)

			gt.Equal(t, expectedSearches, out.searches)
			gt.Equal(t, expectedCitations, out.citations)
			gt.Equal(t, 2, out.requests)
			gt.Equal(t, "end_turn", out.finishReason)
			gt.Equal(t, webSearchText, strings.Join(out.texts, ""))
			// The input of a server_tool_use block is not a function call.
			gt.A(t, out.functionCalls).Length(0)
		})
	}
}

func TestWebSearchError(t *testing.T) {
	const model = "claude-sonnet-5-5"
	const resultBlock = `{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":{"type":"web_search_tool_result_error","error_code":"too_many_requests"}}`
	const useBlock = `{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"q"}}`
	events := append([][2]string{
		{"message_start", sseMessageStart},
		{"content_block_start", `{"type":"content_block_start","index":0,"content_block":` + useBlock + `}`},
		{"content_block_stop", `{"type":"content_block_stop","index":0}`},
		{"content_block_start", `{"type":"content_block_start","index":1,"content_block":` + resultBlock + `}`},
		{"content_block_stop", `{"type":"content_block_stop","index":1}`},
	}, sseMessageEnd...)

	for _, p := range requestPaths {
		t.Run(p.name, func(t *testing.T) {
			ss := newScriptedServer(t, messageJSON(useBlock+`,`+resultBlock), events)
			session := p.newSession(t, ss.srv.URL, model, gollem.WithSessionWebSearch(gollem.WebSearch{}))
			out := p.sendWebSearch(t, session)
			gt.Equal(t, []gollem.WebSearchCall{
				{ID: "srvtoolu_1", Query: "q", ErrorCode: "too_many_requests"},
			}, out.searches)

			h, err := session.History()
			gt.NoError(t, err).Required()
			contents := assistantContents(t, h)
			gt.A(t, contents).Length(2).Required()
			result, err := contents[1].GetWebSearchResultContent()
			gt.NoError(t, err).Required()
			gt.Equal(t, "too_many_requests", result.ErrorCode)
			gt.A(t, result.Results).Length(0)
		})
	}
}

// sentBlocksOfType returns every block of typ in the messages of a request.
func sentBlocksOfType(messages []map[string]any, typ string) []map[string]any {
	var out []map[string]any
	for _, msg := range messages {
		blocks, _ := msg["content"].([]any)
		for _, b := range blocks {
			block, _ := b.(map[string]any)
			if block["type"] == typ {
				out = append(out, block)
			}
		}
	}
	return out
}

func decodeBlock(t *testing.T, s string) map[string]any {
	t.Helper()
	var v map[string]any
	gt.NoError(t, json.Unmarshal([]byte(s), &v)).Required()
	return v
}

// assertWebSearchBlocksSent checks that the last request sent the four web
// search blocks of webSearchMessageJSON unchanged.
func assertWebSearchBlocksSent(t *testing.T, ss *scriptedServer) {
	t.Helper()
	messages := ss.lastMessages(t)
	gt.Equal(t, []map[string]any{
		decodeBlock(t, webSearchUseBlock1), decodeBlock(t, webSearchUseBlock2),
	}, sentBlocksOfType(messages, "server_tool_use"))
	gt.Equal(t, []map[string]any{
		decodeBlock(t, webSearchResult1), decodeBlock(t, webSearchResult2),
	}, sentBlocksOfType(messages, "web_search_tool_result"))
}

func TestWebSearchHistory(t *testing.T) {
	const model = "claude-sonnet-5-5"
	issuer := gollem.Issuer{Provider: gollem.LLMTypeClaude, Model: model}
	ws := gollem.WithSessionWebSearch(gollem.WebSearch{})

	for _, p := range requestPaths {
		t.Run(p.name, func(t *testing.T) {
			ss := newWebSearchServer(t)
			session := p.newSession(t, ss.srv.URL, model, ws)
			p.sendWebSearch(t, session)

			// The history holds the query, the results and the error code, and
			// keeps the blocks for the same issuer.
			h, err := session.History()
			gt.NoError(t, err).Required()
			contents := assistantContents(t, h)
			gt.A(t, contents).Length(5).Required()

			call1, err := contents[0].GetWebSearchCallContent()
			gt.NoError(t, err).Required()
			gt.Equal(t, gollem.WebSearchCallContent{ID: "srvtoolu_1", Query: "go latest release"}, *call1)
			result1, err := contents[1].GetWebSearchResultContent()
			gt.NoError(t, err).Required()
			gt.Equal(t, gollem.WebSearchResultContent{
				CallID: "srvtoolu_1",
				Results: []gollem.WebSearchResult{
					{URL: "https://example.com/release", Title: "Release notes", PageAge: "April 30, 2025"},
					{URL: "https://example.com/blog", Title: "Blog"},
				},
			}, *result1)
			call2, err := contents[2].GetWebSearchCallContent()
			gt.NoError(t, err).Required()
			gt.Equal(t, gollem.WebSearchCallContent{ID: "srvtoolu_2", Query: "second query"}, *call2)
			result2, err := contents[3].GetWebSearchResultContent()
			gt.NoError(t, err).Required()
			gt.Equal(t, gollem.WebSearchResultContent{CallID: "srvtoolu_2", ErrorCode: "max_uses_exceeded"}, *result2)
			for _, c := range contents[:4] {
				if c.Provider == nil {
					t.Fatal("web search content has no provider data")
				}
				gt.Equal(t, issuer, c.Provider.Issuer)
			}
			// The page content is not exposed in the gollem content.
			gt.False(t, strings.Contains(string(contents[1].Data), "ENCRYPTED"))
			saved := restoreHistory(t, session)

			t.Run("same session", func(t *testing.T) {
				p.sendWebSearch(t, session)
				assertWebSearchBlocksSent(t, ss)
			})

			t.Run("restored history", func(t *testing.T) {
				next := p.newSession(t, ss.srv.URL, model, ws, gollem.WithSessionHistory(saved))
				p.sendWebSearch(t, next)
				assertWebSearchBlocksSent(t, ss)
			})

			t.Run("another issuer", func(t *testing.T) {
				next := p.newSession(t, ss.srv.URL, "claude-opus-5-5", ws, gollem.WithSessionHistory(saved))
				p.sendWebSearch(t, next)
				messages := ss.lastMessages(t)
				gt.A(t, sentBlocksOfType(messages, "server_tool_use")).Length(0)
				gt.A(t, sentBlocksOfType(messages, "web_search_tool_result")).Length(0)
				// The text of the answer is still sent.
				gt.A(t, sentBlocksOfType(messages, "text")).Longer(1)
			})
		})
	}
}

func TestWebSearchHistoryWithoutBlock(t *testing.T) {
	issuer := gollem.Issuer{Provider: gollem.LLMTypeClaude, Model: "claude-sonnet-5-5"}
	content, err := gollem.NewWebSearchCallContent("srvtoolu_1", "q")
	gt.NoError(t, err).Required()
	// The content is issued by the destination but carries no block.
	content.Provider = &gollem.ProviderData{Issuer: issuer}

	h := &gollem.History{
		LLType:  gollem.LLMTypeClaude,
		Version: gollem.HistoryVersion,
		Messages: []gollem.Message{
			{Role: gollem.RoleAssistant, Contents: []gollem.MessageContent{content}},
		},
	}
	_, err = claude.ToMessages(h, issuer)
	gt.True(t, errors.Is(err, gollem.ErrInvalidHistoryData))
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
	session, err := client.NewSession(ctx, gollem.WithSessionWebSearch(gollem.WebSearch{MaxUses: 2}))
	gt.NoError(t, err).Required()

	resp, err := session.Generate(ctx, []gollem.Input{
		gollem.Text("Search the web for the latest stable release of the Go programming language and answer with its version."),
	})
	gt.NoError(t, err).Required()
	gt.A(t, resp.WebSearches).Longer(0)
	gt.True(t, resp.WebSearchRequests > 0)
	t.Logf("searches: %+v", resp.WebSearches)
	t.Logf("citations: %+v", resp.WebSearchCitations)

	// The searches are sent back in the next request of the same session.
	_, err = session.Generate(ctx, []gollem.Input{gollem.Text("Answer in one sentence.")})
	gt.NoError(t, err)
}
