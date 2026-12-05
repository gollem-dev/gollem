package ollama

import (
	"context"

	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/goerr/v2"
)

// webSearchRequest is the body of the web search API.
type webSearchRequest struct {
	Query string `json:"query"`
}

// webSearchResponse is the response of the web search API.
type webSearchResponse struct {
	Results []struct {
		Title   string `json:"title"`
		URL     string `json:"url"`
		Content string `json:"content"`
	} `json:"results"`
}

// WebSearch runs a web search with Ollama's web search API (POST
// /api/web_search) on the client's base URL with the client's API key. The
// API is served by ollama.com and needs an API key of an Ollama account, so
// create the client with WithBaseURL("https://ollama.com") and WithAPIKey; a
// local Ollama server does not serve it and the call returns an error.
//
// The API searches without a model: Query is the query that was passed, the
// token counts are 0, and WebSearchRequests is 1. Each result's Excerpts holds
// the content snippet the API returned. PageAge is empty. Domain options
// return gollem.ErrUnsupportedOperation, because the API has no domain
// filter.
func (c *Client) WebSearch(ctx context.Context, query string, opts ...gollem.WebSearchOption) (*gollem.WebSearchResult, error) {
	cfg := gollem.NewWebSearchConfig(opts...)
	allowed, blocked := cfg.AllowedDomains(), cfg.BlockedDomains()
	if len(allowed) > 0 && len(blocked) > 0 {
		return nil, goerr.Wrap(gollem.ErrInvalidParameter, "allowed and blocked domains cannot be used together")
	}
	if len(allowed) > 0 || len(blocked) > 0 {
		return nil, goerr.Wrap(gollem.ErrUnsupportedOperation, "Ollama web search has no domain filter")
	}

	resp, err := c.api.webSearch(ctx, &webSearchRequest{Query: query})
	if err != nil {
		return nil, goerr.Wrap(err, "failed to call web search")
	}

	result := &gollem.WebSearchResult{Query: query, WebSearchRequests: 1}
	for _, r := range resp.Results {
		sr := gollem.SearchResult{URL: r.URL, Title: r.Title}
		if r.Content != "" {
			sr.Excerpts = []string{r.Content}
		}
		result.Results = append(result.Results, sr)
	}
	return result, nil
}
