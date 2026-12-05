package openai

import (
	"context"
	"encoding/json"

	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/goerr/v2"
	"github.com/sashabaranov/go-openai"
)

// webSearchInstructions is the instructions of a web search request.
const webSearchInstructions = "Search the web exactly once with the given query, and cite each result you use."

// webSearchAction is the action of a web_search_call output item.
type webSearchAction struct {
	Type    string   `json:"type"`
	Query   string   `json:"query"`
	Queries []string `json:"queries"`
	Sources []struct {
		Type string `json:"type"`
		URL  string `json:"url"`
	} `json:"sources"`
}

// WebSearch runs one web search with the Responses API web_search tool,
// whether or not the client is configured with WithResponsesAPI. It calls
// the API once with the client's model, API key, base URL, max tokens,
// temperature, top-p and reasoning effort, the tool forced with tool_choice,
// max_tool_calls 1, and web_search_call.action.sources included.
//
// Results are the sources the search consulted, in the order returned, then
// any other URL the answer cited. Titles come from the url_citation
// annotations. The API returns neither page text nor page age, so Excerpts
// and PageAge are empty. WebSearchRequests is the number of web_search_call
// items whose action is a search, the unit OpenAI bills.
func (c *Client) WebSearch(ctx context.Context, query string, opts ...gollem.WebSearchOption) (*gollem.WebSearchResult, error) {
	return webSearch(ctx, c.client, c.defaultModel, c.params, query, opts...)
}

// webSearch is the body of Client.WebSearch, with the API client replaceable
// for tests.
func webSearch(ctx context.Context, api responsesAPI, model string, params generationParameters, query string, opts ...gollem.WebSearchOption) (*gollem.WebSearchResult, error) {
	cfg := gollem.NewWebSearchConfig(opts...)
	allowed, blocked := cfg.AllowedDomains(), cfg.BlockedDomains()
	if len(allowed) > 0 && len(blocked) > 0 {
		return nil, goerr.Wrap(gollem.ErrInvalidParameter, "allowed and blocked domains cannot be used together")
	}

	resp, err := api.CreateResponse(ctx, buildWebSearchRequest(model, params, query, allowed, blocked))
	if err != nil {
		return nil, goerr.Wrap(err, "failed to call web search", tokenLimitErrorOptions(err)...)
	}
	if resp.Error != nil {
		return nil, goerr.New("web search response failed",
			goerr.V("code", resp.Error.Code), goerr.V("message", resp.Error.Message), goerr.V("response_id", resp.ID))
	}
	return webSearchResultFrom(&resp)
}

// buildWebSearchRequest builds the Responses API request of a web search.
func buildWebSearchRequest(model string, params generationParameters, query string, allowed, blocked []string) openai.CreateResponseRequest {
	tool := openai.Tool{Type: openai.ToolTypeWebSearch}
	filters := map[string]any{}
	if len(allowed) > 0 {
		filters["allowed_domains"] = allowed
	}
	if len(blocked) > 0 {
		filters["blocked_domains"] = blocked
	}
	if len(filters) > 0 {
		tool.Parameters = map[string]any{"filters": filters}
	}

	store := false
	req := openai.CreateResponseRequest{
		Model:           model,
		Input:           query,
		Instructions:    webSearchInstructions,
		Store:           &store,
		Include:         []openai.ResponseInclude{openai.ResponseIncludeWebSearchCallActionSources},
		MaxOutputTokens: params.MaxTokens,
		MaxToolCalls:    1,
		Tools:           []openai.ResponseTool{tool},
		ToolChoice:      map[string]any{"type": string(openai.ToolTypeWebSearch)},
	}
	if params.Temperature != 0 {
		temperature := params.Temperature
		req.Temperature = &temperature
	}
	if params.TopP != 0 {
		topP := params.TopP
		req.TopP = &topP
	}
	if params.ReasoningEffort != "" {
		req.Reasoning = &openai.ResponseReasoning{Effort: params.ReasoningEffort}
	}
	return req
}

// webSearchResultFrom reads the first web search of resp and the citations of
// its answer.
func webSearchResultFrom(resp *openai.CreateResponseResponse) (*gollem.WebSearchResult, error) {
	items, err := decodeOutputItems(resp.Output)
	if err != nil {
		return nil, err
	}

	usage := usageFromResponse(resp.Usage)
	result := &gollem.WebSearchResult{
		InputToken:              usage.input,
		OutputToken:             usage.output,
		CacheCreationInputToken: usage.cacheWrite,
		CacheReadInputToken:     usage.cacheRead,
	}

	var searched bool
	// index maps a URL to its position in result.Results.
	index := make(map[string]int)
	addResult := func(url, title string) {
		if i, ok := index[url]; ok {
			if result.Results[i].Title == "" {
				result.Results[i].Title = title
			}
			return
		}
		index[url] = len(result.Results)
		result.Results = append(result.Results, gollem.SearchResult{URL: url, Title: title})
	}

	for _, item := range items {
		switch item.Type {
		case "web_search_call":
			action, err := decodeWebSearchAction(item.Action)
			if err != nil {
				return nil, err
			}
			if action.Type != "search" {
				continue
			}
			result.WebSearchRequests++
			if searched {
				continue
			}
			searched = true
			if item.Status == "failed" {
				return nil, goerr.Wrap(&gollem.WebSearchError{Code: item.Status}, "web search failed",
					goerr.V("id", item.ID))
			}
			result.Query = action.Query
			if result.Query == "" && len(action.Queries) > 0 {
				result.Query = action.Queries[0]
			}
			for _, s := range action.Sources {
				if s.URL != "" {
					addResult(s.URL, "")
				}
			}
		case responseItemMessage:
			for _, content := range item.Content {
				for _, a := range content.Annotations {
					if a.Type == "url_citation" && a.URL != "" {
						addResult(a.URL, a.Title)
					}
				}
			}
		}
	}

	if !searched {
		return nil, goerr.Wrap(gollem.ErrNoWebSearch, "no web search in the response",
			goerr.V("status", string(resp.Status)))
	}
	return result, nil
}

// decodeWebSearchAction decodes the action of a web_search_call item, which
// the SDK leaves as a generic value.
func decodeWebSearchAction(action any) (webSearchAction, error) {
	var v webSearchAction
	if action == nil {
		return v, nil
	}
	data, err := json.Marshal(action)
	if err != nil {
		return webSearchAction{}, goerr.Wrap(err, "failed to encode web search action")
	}
	if err := json.Unmarshal(data, &v); err != nil {
		return webSearchAction{}, goerr.Wrap(err, "failed to decode web search action", goerr.V("action", string(data)))
	}
	return v, nil
}
