package gollem

import (
	"context"
	"slices"
)

// WebSearch is implemented by an LLMClient that can run a web search on the
// provider's servers: pass a query, get the results and the counts to
// calculate the cost.
//
// It is optional: an LLMClient that does not implement it keeps working, and a
// caller obtains it with a type assertion. Currently the Claude clients
// (Anthropic API and Vertex AI) implement it.
//
//	if ws, ok := client.(gollem.WebSearch); ok {
//		res, err := ws.WebSearch(ctx, "query")
//	}
type WebSearch interface {
	// WebSearch runs one web search with query. It returns
	// ErrInvalidParameter before sending when both WithWebSearchAllowedDomains
	// and WithWebSearchBlockedDomains are given, a *WebSearchError when the
	// search failed on the provider's side, and ErrNoWebSearch when the model
	// answered without searching. It does not retry.
	WebSearch(ctx context.Context, query string, opts ...WebSearchOption) (*WebSearchResult, error)
}

// WebSearchError is returned by WebSearch.WebSearch when the search failed on
// the provider's side. Retrieve it with errors.As.
type WebSearchError struct {
	// Code is the provider's error code, unchanged. For Claude it is, for
	// example, "too_many_requests", "unavailable", "invalid_input" or
	// "query_too_long".
	Code string
}

// Error implements error.
func (e *WebSearchError) Error() string {
	return "web search failed: " + e.Code
}

// WebSearchResult is the result of WebSearch.WebSearch.
type WebSearchResult struct {
	// Query is the query the model actually searched with. It can differ from
	// the query that was passed.
	Query string
	// Results is the search results, in the order the provider returned them.
	Results []SearchResult

	// InputToken is the number of input tokens, including the tokens read
	// from and written to the prompt cache.
	InputToken int
	// OutputToken is the number of output tokens.
	OutputToken int
	// CacheCreationInputToken is the number of input tokens written to the
	// prompt cache. 0 for providers that do not report it.
	CacheCreationInputToken int
	// CacheReadInputToken is the number of input tokens read from the prompt
	// cache.
	CacheReadInputToken int
	// WebSearchRequests is the number of web searches the provider billed.
	// Web searches are billed separately from tokens. For Claude it is
	// usage.server_tool_use.web_search_requests.
	WebSearchRequests int
}

// SearchResult is one result of a web search.
type SearchResult struct {
	URL   string
	Title string
	// PageAge is how recent the page is, as the provider wrote it (e.g.
	// "April 30, 2025"). Empty when the provider gave none.
	PageAge string
	// Excerpts is the text of the page that the model quoted, in the order
	// quoted, without duplicates. Empty when the model quoted nothing from
	// this result or the provider does not return page text. For Claude it is
	// the cited_text of each web_search_result_location citation for this URL.
	Excerpts []string
}

// WebSearchConfig is the configuration of one WebSearch.WebSearch call. This
// is required for only LLM client implementations.
type WebSearchConfig struct {
	allowedDomains []string
	blockedDomains []string
}

// NewWebSearchConfig creates a web search configuration. This is required for
// only LLM client implementations.
func NewWebSearchConfig(opts ...WebSearchOption) WebSearchConfig {
	var cfg WebSearchConfig
	for _, opt := range opts {
		opt(&cfg)
	}
	return cfg
}

// AllowedDomains returns the domains the results are limited to. The returned
// slice is a copy.
func (c *WebSearchConfig) AllowedDomains() []string {
	return slices.Clone(c.allowedDomains)
}

// BlockedDomains returns the domains removed from the results. The returned
// slice is a copy.
func (c *WebSearchConfig) BlockedDomains() []string {
	return slices.Clone(c.blockedDomains)
}

// WebSearchOption is an option of WebSearch.WebSearch.
type WebSearchOption func(cfg *WebSearchConfig)

// WithWebSearchAllowedDomains limits the search results to these domains. It
// cannot be used together with WithWebSearchBlockedDomains.
func WithWebSearchAllowedDomains(domains ...string) WebSearchOption {
	return func(cfg *WebSearchConfig) {
		cfg.allowedDomains = append(cfg.allowedDomains, domains...)
	}
}

// WithWebSearchBlockedDomains removes these domains from the search results.
// It cannot be used together with WithWebSearchAllowedDomains.
func WithWebSearchBlockedDomains(domains ...string) WebSearchOption {
	return func(cfg *WebSearchConfig) {
		cfg.blockedDomains = append(cfg.blockedDomains, domains...)
	}
}
