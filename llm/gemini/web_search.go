package gemini

import (
	"context"

	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/goerr/v2"
	"google.golang.org/genai"
)

// webSearchInstruction is the system instruction of a web search request.
const webSearchInstruction = "Search the web with the given query and answer using the search results."

// WebSearch runs a web search with Grounding with Google Search. It calls
// GenerateContent once with the client's model and generation config
// (temperature, top-p, max tokens, thinking and so on) and the google_search
// tool. Gemini has no setting to require the search or to limit it to one
// query, so the request relies on the instruction, and the model may run more
// than one query.
//
// Query is the first query the model ran. Results are the web grounding
// chunks; their URLs are the redirect URLs Google returns. The API returns
// neither page text nor page age, so Excerpts and PageAge are empty.
// WebSearchRequests is the number of queries the model ran, the unit Gemini 3
// and later bill; Gemini 2.5 and earlier bill once per grounded prompt
// instead.
//
// WithWebSearchBlockedDomains is sent as excludeDomains.
// WithWebSearchAllowedDomains returns gollem.ErrUnsupportedOperation, because
// the API cannot limit the results to domains.
//
// The labels of the client and ctx are sent the same way as Generate does.
func (c *Client) WebSearch(ctx context.Context, query string, opts ...gollem.WebSearchOption) (*gollem.WebSearchResult, error) {
	config := &genai.GenerateContentConfig{}
	if c.generationConfig != nil {
		*config = *c.generationConfig
	}
	if err := applyLabels(ctx, config, c.labels, c.headerLabels); err != nil {
		return nil, err
	}
	return webSearch(ctx, &realAPIClient{client: c.client}, c.defaultModel, config, query, opts...)
}

// webSearch is the body of Client.WebSearch, with the API client replaceable
// for tests.
func webSearch(ctx context.Context, api apiClient, model string, baseConfig *genai.GenerateContentConfig, query string, opts ...gollem.WebSearchOption) (*gollem.WebSearchResult, error) {
	cfg := gollem.NewWebSearchConfig(opts...)
	allowed, blocked := cfg.AllowedDomains(), cfg.BlockedDomains()
	if len(allowed) > 0 && len(blocked) > 0 {
		return nil, goerr.Wrap(gollem.ErrInvalidParameter, "allowed and blocked domains cannot be used together")
	}
	if len(allowed) > 0 {
		return nil, goerr.Wrap(gollem.ErrUnsupportedOperation, "Gemini cannot limit web search results to domains")
	}

	config := &genai.GenerateContentConfig{}
	if baseConfig != nil {
		*config = *baseConfig
	}
	// A web search returns text with grounding; a response format or a
	// function tool from the client configuration does not apply.
	config.ResponseMIMEType = ""
	config.ResponseSchema = nil
	config.ResponseJsonSchema = nil
	config.ToolConfig = nil
	config.SystemInstruction = &genai.Content{Role: "system", Parts: []*genai.Part{{Text: webSearchInstruction}}}
	search := &genai.GoogleSearch{}
	if len(blocked) > 0 {
		search.ExcludeDomains = blocked
	}
	config.Tools = []*genai.Tool{{GoogleSearch: search}}

	contents := []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{{Text: query}}}}
	resp, err := api.GenerateContent(ctx, model, contents, config)
	if err != nil {
		return nil, goerr.Wrap(err, "failed to call web search", tokenLimitErrorOptions(err)...)
	}
	return webSearchResultFrom(resp)
}

// webSearchResultFrom reads the grounding metadata of the first candidate.
func webSearchResultFrom(resp *genai.GenerateContentResponse) (*gollem.WebSearchResult, error) {
	result := &gollem.WebSearchResult{}
	if u := resp.UsageMetadata; u != nil {
		// The same token counts as Response: thinking tokens are output tokens.
		result.InputToken = int(u.PromptTokenCount)
		result.OutputToken = int(u.CandidatesTokenCount) + int(u.ThoughtsTokenCount)
		result.CacheReadInputToken = int(u.CachedContentTokenCount)
	}

	var meta *genai.GroundingMetadata
	if len(resp.Candidates) > 0 && resp.Candidates[0] != nil {
		meta = resp.Candidates[0].GroundingMetadata
	}
	if meta == nil || len(meta.WebSearchQueries) == 0 {
		var finishReason string
		if len(resp.Candidates) > 0 && resp.Candidates[0] != nil {
			finishReason = string(resp.Candidates[0].FinishReason)
		}
		return nil, goerr.Wrap(gollem.ErrNoWebSearch, "no web search in the response",
			goerr.V("finish_reason", finishReason))
	}

	result.Query = meta.WebSearchQueries[0]
	result.WebSearchRequests = len(meta.WebSearchQueries)
	for _, chunk := range meta.GroundingChunks {
		if chunk == nil || chunk.Web == nil {
			continue
		}
		result.Results = append(result.Results, gollem.SearchResult{URL: chunk.Web.URI, Title: chunk.Web.Title})
	}
	return result, nil
}
