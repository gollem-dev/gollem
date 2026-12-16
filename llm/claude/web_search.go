package claude

import (
	"context"
	"encoding/json"
	"slices"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/goerr/v2"
)

// webSearchSystemPrompt is the system prompt of a web search. Excerpts are
// taken only from the citations of the generated text, so the model is asked
// to quote the results.
const webSearchSystemPrompt = "Search the web exactly once with the given query. " +
	"Then, for each search result, quote verbatim the passages that are relevant to the query, citing the result."

// WebSearch runs one web search with Claude's server-side web search tool
// (web_search_20250305). It calls the
// Messages API once with the client's model, authentication and generation
// parameters (max tokens, temperature, top-p and effort) and the tool limited
// to one search. tool_choice is not sent, because current models reject
// tool_choice of type "tool" or "any"; a short system prompt from gollem asks
// the model to search once and to quote the relevant passages of each result,
// which become SearchResult.Excerpts. When the model answers without
// searching, it returns gollem.ErrNoWebSearch. The client's system prompt and
// thinking configuration are not used. No response schema is sent, because
// Claude does not allow citations together with structured outputs.
func (c *Client) WebSearch(ctx context.Context, query string, opts ...gollem.WebSearchOption) (*gollem.WebSearchResult, error) {
	return webSearch(ctx, &realAPIClient{client: c.client}, c.defaultModel, c.params, query, opts...)
}

// WebSearch runs one web search through Vertex AI. It behaves the same as
// Client.WebSearch, and sends the labels of the client and ctx the same way as
// Generate does.
func (c *VertexClient) WebSearch(ctx context.Context, query string, opts ...gollem.WebSearchOption) (*gollem.WebSearchResult, error) {
	labelOpts, err := vertexLabelOptions(ctx, c.labels, c.headerLabels)
	if err != nil {
		return nil, err
	}
	return webSearch(ctx, &realAPIClient{client: c.client, requestOptions: labelOpts}, c.defaultModel, c.params, query, opts...)
}

// webSearch is the web search shared by Client and VertexClient.
func webSearch(ctx context.Context, api apiClient, model string, params generationParameters, query string, opts ...gollem.WebSearchOption) (*gollem.WebSearchResult, error) {
	cfg := gollem.NewWebSearchConfig(opts...)
	allowed, blocked := cfg.AllowedDomains(), cfg.BlockedDomains()
	if len(allowed) > 0 && len(blocked) > 0 {
		return nil, goerr.Wrap(gollem.ErrInvalidParameter, "allowed and blocked domains cannot be used together")
	}

	request, err := buildWebSearchRequest(model, params, query, allowed, blocked)
	if err != nil {
		return nil, err
	}

	resp, err := api.MessagesNew(ctx, request)
	if err != nil {
		return nil, goerr.Wrap(err, "failed to call web search", tokenLimitErrorOptions(err)...)
	}
	return webSearchResultFrom(resp)
}

// buildWebSearchRequest builds the Messages request of a web search.
func buildWebSearchRequest(model string, params generationParameters, query string, allowed, blocked []string) (anthropic.MessageNewParams, error) {
	tool := anthropic.WebSearchTool20250305Param{
		MaxUses: anthropic.Int(1),
	}
	if len(allowed) > 0 {
		tool.AllowedDomains = allowed
	}
	if len(blocked) > 0 {
		tool.BlockedDomains = blocked
	}

	request := anthropic.MessageNewParams{
		Model:     anthropic.Model(model),
		MaxTokens: params.MaxTokens,
		System:    []anthropic.TextBlockParam{{Text: webSearchSystemPrompt}},
		Messages:  []anthropic.MessageParam{anthropic.NewUserMessage(anthropic.NewTextBlock(query))},
		Tools:     []anthropic.ToolUnionParam{{OfWebSearchTool20250305: &tool}},
	}
	if err := setTemperatureAndTopP(&request, params.Temperature, params.TopP); err != nil {
		return anthropic.MessageNewParams{}, goerr.Wrap(err, "failed to set generation parameters")
	}
	if params.effort != "" {
		request.OutputConfig.Effort = anthropic.OutputConfigEffort(params.effort)
	}
	return request, nil
}

// webSearchResultFrom reads the first web search of resp: its query, its
// results and the excerpts the text cited from them.
func webSearchResultFrom(resp *anthropic.Message) (*gollem.WebSearchResult, error) {
	totalInput, cacheCreation, cacheRead := cacheTokensFromUsage(resp.Usage)
	result := &gollem.WebSearchResult{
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
				return nil, goerr.Wrap(&gollem.WebSearchError{Code: string(block.Content.ErrorCode)}, "web search failed",
					goerr.V("query", result.Query))
			}
			for _, r := range block.Content.OfWebSearchResultBlockArray {
				result.Results = append(result.Results, gollem.SearchResult{URL: r.URL, Title: r.Title, PageAge: r.PageAge})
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
		return nil, goerr.Wrap(gollem.ErrNoWebSearch, "no web search result in the response",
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
