package claude

import (
	"context"
	"encoding/json"
	"errors"
	"slices"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/goerr/v2"
)

// webSearchSystemPrompt is the system prompt of a Search call. Excerpts are
// taken only from the citations of the generated text, so the model is asked
// to quote the results.
const webSearchSystemPrompt = "Search the web exactly once with the given query. " +
	"Then, for each search result, quote verbatim the passages that are relevant to the query, citing the result."

// webSearchToolName is the name of the web search server tool.
const webSearchToolName = "web_search"

// ErrNoWebSearch is returned by WebSearch.Search when the model answered
// without searching the web.
var ErrNoWebSearch = errors.New("the model answered without searching the web")

// WebSearchError is returned by WebSearch.Search when the search failed on the
// provider's side. Retrieve it with errors.As.
type WebSearchError struct {
	// Code is the provider's error code, unchanged, such as
	// "too_many_requests", "unavailable", "invalid_input" or
	// "query_too_long".
	Code string
}

// Error implements error.
func (e *WebSearchError) Error() string {
	return "web search failed: " + e.Code
}

// WebSearch runs a single web search with Claude's server-side web search
// tool. Create it with NewWebSearch.
type WebSearch struct {
	apiClient apiClient
	model     string
	params    generationParameters
}

// NewWebSearch creates a WebSearch that calls the Messages API through client,
// with the client's model, authentication and generation parameters (max
// tokens, temperature, top-p and effort). client is a *Client (Anthropic API)
// or a *VertexClient (Vertex AI). The client's system prompt and thinking
// configuration are not used: Search sends its own system prompt, and it
// requires the web search tool through tool_choice, which the API does not
// allow together with thinking.
func NewWebSearch[C *Client | *VertexClient](client C) *WebSearch {
	switch c := any(client).(type) {
	case *Client:
		return &WebSearch{apiClient: &realAPIClient{client: c.client}, model: c.defaultModel, params: c.params}
	case *VertexClient:
		return &WebSearch{apiClient: &realAPIClient{client: c.client}, model: c.defaultModel, params: c.params}
	}
	// The type constraint admits only the two cases above.
	panic("unreachable")
}

// SearchOption is an option of WebSearch.Search.
type SearchOption func(cfg *searchConfig)

type searchConfig struct {
	allowedDomains []string
	blockedDomains []string
}

// WithAllowedDomains limits the search results to these domains. It cannot be
// used together with WithBlockedDomains.
func WithAllowedDomains(domains ...string) SearchOption {
	return func(cfg *searchConfig) {
		cfg.allowedDomains = append(cfg.allowedDomains, domains...)
	}
}

// WithBlockedDomains removes these domains from the search results. It cannot
// be used together with WithAllowedDomains.
func WithBlockedDomains(domains ...string) SearchOption {
	return func(cfg *searchConfig) {
		cfg.blockedDomains = append(cfg.blockedDomains, domains...)
	}
}

// WebSearchResult is the result of WebSearch.Search.
type WebSearchResult struct {
	// Query is the query the model actually searched with. It can differ from
	// the query given to Search.
	Query string
	// Results is the search results, in the order the provider returned them.
	Results []SearchResult

	// InputToken is the number of input tokens, including the tokens read
	// from and written to the prompt cache.
	InputToken int
	// OutputToken is the number of output tokens.
	OutputToken int
	// CacheCreationInputToken is the number of input tokens written to the
	// prompt cache.
	CacheCreationInputToken int
	// CacheReadInputToken is the number of input tokens read from the prompt
	// cache.
	CacheReadInputToken int
	// WebSearchRequests is the number of web searches the provider billed
	// (usage.server_tool_use.web_search_requests). Web searches are billed
	// separately from tokens.
	WebSearchRequests int
}

// SearchResult is one result of a web search. The page content the provider
// read is not included: Claude returns it encrypted.
type SearchResult struct {
	URL   string
	Title string
	// PageAge is how recent the page is, as the provider wrote it (e.g.
	// "April 30, 2025"). Empty when the provider gave none.
	PageAge string
	// Excerpts is the text of the page that the generated answer cited
	// (cited_text of each web_search_result_location citation for this URL),
	// in the order cited, without duplicates. Empty when the answer cited
	// nothing from this result.
	Excerpts []string
}

// Search calls the Messages API once with the web search tool
// (web_search_20250305) limited to one search, and returns the query the model
// searched with, the results with the excerpts the answer cited, and the
// token and search counts to calculate the cost.
//
// It returns gollem.ErrInvalidParameter before sending when both
// WithAllowedDomains and WithBlockedDomains are given, a *WebSearchError when
// the search failed on the provider's side, and ErrNoWebSearch when the model
// answered without searching. It does not retry.
//
// No response schema is sent, because Claude does not allow citations
// together with structured outputs.
func (x *WebSearch) Search(ctx context.Context, query string, opts ...SearchOption) (*WebSearchResult, error) {
	var cfg searchConfig
	for _, opt := range opts {
		opt(&cfg)
	}
	if len(cfg.allowedDomains) > 0 && len(cfg.blockedDomains) > 0 {
		return nil, goerr.Wrap(gollem.ErrInvalidParameter, "allowed and blocked domains cannot be used together")
	}

	request, err := x.buildRequest(query, cfg)
	if err != nil {
		return nil, err
	}

	resp, err := x.apiClient.MessagesNew(ctx, request)
	if err != nil {
		return nil, goerr.Wrap(err, "failed to call web search", tokenLimitErrorOptions(err)...)
	}
	return webSearchResultFrom(resp)
}

// buildRequest builds the Messages request of a Search call.
func (x *WebSearch) buildRequest(query string, cfg searchConfig) (anthropic.MessageNewParams, error) {
	tool := anthropic.WebSearchTool20250305Param{
		MaxUses: anthropic.Int(1),
	}
	if len(cfg.allowedDomains) > 0 {
		tool.AllowedDomains = cfg.allowedDomains
	}
	if len(cfg.blockedDomains) > 0 {
		tool.BlockedDomains = cfg.blockedDomains
	}

	request := anthropic.MessageNewParams{
		Model:     anthropic.Model(x.model),
		MaxTokens: x.params.MaxTokens,
		System:    []anthropic.TextBlockParam{{Text: webSearchSystemPrompt}},
		Messages:  []anthropic.MessageParam{anthropic.NewUserMessage(anthropic.NewTextBlock(query))},
		Tools:     []anthropic.ToolUnionParam{{OfWebSearchTool20250305: &tool}},
		ToolChoice: anthropic.ToolChoiceUnionParam{
			OfTool: &anthropic.ToolChoiceToolParam{Name: webSearchToolName},
		},
	}
	if err := setTemperatureAndTopP(&request, x.params.Temperature, x.params.TopP); err != nil {
		return anthropic.MessageNewParams{}, goerr.Wrap(err, "failed to set generation parameters")
	}
	if x.params.effort != "" {
		request.OutputConfig.Effort = anthropic.OutputConfigEffort(x.params.effort)
	}
	return request, nil
}

// webSearchResultFrom reads the first web search of resp: its query, its
// results and the excerpts the text cited from them.
func webSearchResultFrom(resp *anthropic.Message) (*WebSearchResult, error) {
	totalInput, cacheCreation, cacheRead := cacheTokensFromUsage(resp.Usage)
	result := &WebSearchResult{
		InputToken:              totalInput,
		OutputToken:             int(resp.Usage.OutputTokens),
		CacheCreationInputToken: cacheCreation,
		CacheReadInputToken:     cacheRead,
		WebSearchRequests:       int(resp.Usage.ServerToolUse.WebSearchRequests),
	}

	// searchID is the ID of the first web_search server_tool_use block.
	var searchID string
	var searched bool
	// excerpts holds the cited text of each URL, in the order cited.
	excerpts := make(map[string][]string)
	for _, content := range resp.Content {
		switch content.Type {
		case "server_tool_use":
			block := content.AsServerToolUse()
			if block.Name != anthropic.ServerToolUseBlockNameWebSearch || searchID != "" {
				continue
			}
			q, err := webSearchQuery(block.Input)
			if err != nil {
				return nil, goerr.Wrap(err, "failed to read web search query", goerr.V("id", block.ID))
			}
			searchID = block.ID
			result.Query = q
		case "web_search_tool_result":
			block := content.AsWebSearchToolResult()
			if block.ToolUseID != searchID || searched {
				continue
			}
			searched = true
			if !block.Content.JSON.OfWebSearchResultBlockArray.Valid() {
				return nil, goerr.Wrap(&WebSearchError{Code: string(block.Content.ErrorCode)}, "web search failed",
					goerr.V("query", result.Query))
			}
			for _, r := range block.Content.OfWebSearchResultBlockArray {
				result.Results = append(result.Results, SearchResult{URL: r.URL, Title: r.Title, PageAge: r.PageAge})
			}
		case "text":
			for _, c := range content.AsText().Citations {
				if c.Type != "web_search_result_location" {
					continue
				}
				loc := c.AsWebSearchResultLocation()
				if !slices.Contains(excerpts[loc.URL], loc.CitedText) {
					excerpts[loc.URL] = append(excerpts[loc.URL], loc.CitedText)
				}
			}
		}
	}

	if !searched {
		return nil, goerr.Wrap(ErrNoWebSearch, "no web search result in the response",
			goerr.V("stop_reason", string(resp.StopReason)))
	}

	// Each URL's excerpts go to the first result with that URL.
	for i := range result.Results {
		url := result.Results[i].URL
		result.Results[i].Excerpts = excerpts[url]
		delete(excerpts, url)
	}
	return result, nil
}

// webSearchQuery returns the query in the input of a web_search server_tool_use
// block.
func webSearchQuery(input any) (string, error) {
	data, err := json.Marshal(input)
	if err != nil {
		return "", goerr.Wrap(err, "failed to encode web search input")
	}
	var v struct {
		Query string `json:"query"`
	}
	if err := json.Unmarshal(data, &v); err != nil {
		return "", goerr.Wrap(err, "failed to decode web search input", goerr.V("input", string(data)))
	}
	return v.Query, nil
}
