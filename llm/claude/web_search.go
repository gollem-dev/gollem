package claude

import (
	"encoding/json"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/internal/convert"
	"github.com/gollem-dev/gollem/internal/jsonutil"
	"github.com/m-mizutani/goerr/v2"
)

// webSearchResultLocation is the citation type that cites a web search result.
const webSearchResultLocation = "web_search_result_location"

// validateWebSearch rejects web search settings that the API would reject for
// the tool itself (both domain lists, or a negative max uses), so that the
// error is returned by NewSession instead of by the first request. The use
// together with a response schema is not rejected here: without structured
// outputs the schema is sent as a message, which the API accepts.
func validateWebSearch(cfg gollem.SessionConfig) error {
	ws := cfg.WebSearch()
	if ws == nil {
		return nil
	}
	if len(ws.AllowedDomains) > 0 && len(ws.BlockedDomains) > 0 {
		return goerr.Wrap(gollem.ErrInvalidParameter, "web search cannot set both allowed and blocked domains")
	}
	if ws.MaxUses < 0 {
		return goerr.Wrap(gollem.ErrInvalidParameter, "web search max uses must not be negative",
			goerr.V("max_uses", ws.MaxUses))
	}
	return nil
}

// withWebSearchTool returns tools followed by the web search tool when the
// session enables web search, and tools unchanged otherwise. The web search
// tool is placed after the function tools so that the end of the tool list
// stays the same when the function tools change. tools is not modified.
func withWebSearchTool(tools []anthropic.ToolUnionParam, cfg gollem.SessionConfig) []anthropic.ToolUnionParam {
	ws := cfg.WebSearch()
	if ws == nil {
		return tools
	}

	// An empty list is not sent: the SDK omits only a nil slice, and an empty
	// list would be sent although validateWebSearch treats it as not set.
	var tool anthropic.WebSearchTool20250305Param
	if len(ws.AllowedDomains) > 0 {
		tool.AllowedDomains = ws.AllowedDomains
	}
	if len(ws.BlockedDomains) > 0 {
		tool.BlockedDomains = ws.BlockedDomains
	}
	// MaxUses 0 means the provider's default, so max_uses is not sent.
	if ws.MaxUses > 0 {
		tool.MaxUses = anthropic.Int(int64(ws.MaxUses))
	}

	result := make([]anthropic.ToolUnionParam, 0, len(tools)+1)
	result = append(result, tools...)
	return append(result, anthropic.ToolUnionParam{OfWebSearchTool20250305: &tool})
}

// webSearchQuery returns the query in the input of a web_search server_tool_use
// block.
func webSearchQuery(input any) (string, error) {
	if input == nil {
		return "", nil
	}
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

// webSearchCallFromParam converts a web_search_tool_result block to a
// WebSearchCall. query is the query of the server_tool_use block with the same
// ID, or empty when it is unknown.
func webSearchCallFromParam(block *anthropic.WebSearchToolResultBlockParam, query string) gollem.WebSearchCall {
	call := gollem.WebSearchCall{
		ID:    block.ToolUseID,
		Query: query,
	}
	if e := block.Content.OfRequestWebSearchToolResultError; e != nil {
		call.ErrorCode = string(e.ErrorCode)
		return call
	}
	for _, r := range block.Content.OfWebSearchToolResultBlockItem {
		call.Results = append(call.Results, gollem.WebSearchResult{
			URL:     r.URL,
			Title:   r.Title,
			PageAge: r.PageAge.Value,
		})
	}
	return call
}

// webSearchCallFromBlock converts a web_search_tool_result block of a response
// to a WebSearchCall. See webSearchCallFromParam.
func webSearchCallFromBlock(block anthropic.WebSearchToolResultBlock, query string) gollem.WebSearchCall {
	p := block.ToParam()
	return webSearchCallFromParam(&p, query)
}

// webSearchCitationFrom converts a web_search_result_location citation to a
// WebSearchCitation.
func webSearchCitationFrom(c anthropic.CitationsWebSearchResultLocation) gollem.WebSearchCitation {
	return gollem.WebSearchCitation{
		URL:       c.URL,
		Title:     c.Title,
		CitedText: c.CitedText,
	}
}

// webSearchCitations returns the web search citations of a text block. Other
// citation types are ignored.
func webSearchCitations(citations []anthropic.TextCitationUnion) []gollem.WebSearchCitation {
	var result []gollem.WebSearchCitation
	for _, c := range citations {
		if c.Type == webSearchResultLocation {
			result = append(result, webSearchCitationFrom(c.AsWebSearchResultLocation()))
		}
	}
	return result
}

// webSearchBlockContent converts a web_search server_tool_use block or a
// web_search_tool_result block to a gollem MessageContent. The block itself is
// recorded as JSON in the ProviderData of issuer: the API requires both blocks
// back unchanged to continue the conversation, and the result block holds page
// content that only Claude can read. The MessageContent holds only the query,
// the results without page content, and the error code.
//
// A server_tool_use block of another server tool is
// convert.ErrUnsupportedContentType.
func webSearchBlockContent(block anthropic.ContentBlockParamUnion, issuer gollem.Issuer) (gollem.MessageContent, error) {
	var mc gollem.MessageContent
	var err error
	var data []byte
	switch {
	case block.OfServerToolUse != nil:
		b := block.OfServerToolUse
		if b.Name != anthropic.ServerToolUseBlockParamNameWebSearch {
			return gollem.MessageContent{}, convert.ErrUnsupportedContentType
		}
		query, qErr := webSearchQuery(b.Input)
		if qErr != nil {
			return gollem.MessageContent{}, goerr.Wrap(qErr, "failed to read web search query", goerr.V("id", b.ID))
		}
		mc, err = gollem.NewWebSearchCallContent(b.ID, query)
		if err != nil {
			return gollem.MessageContent{}, err
		}
		data, err = json.Marshal(b)
	case block.OfWebSearchToolResult != nil:
		b := block.OfWebSearchToolResult
		call := webSearchCallFromParam(b, "")
		mc, err = gollem.NewWebSearchResultContent(b.ToolUseID, call.Results, call.ErrorCode)
		if err != nil {
			return gollem.MessageContent{}, err
		}
		data, err = json.Marshal(b)
	default:
		return gollem.MessageContent{}, goerr.New("not a web search block")
	}
	if err != nil {
		return gollem.MessageContent{}, goerr.Wrap(err, "failed to encode web search block")
	}

	meta, err := marshalClaudePartMeta(claudePartMeta{Block: string(data)})
	if err != nil {
		return gollem.MessageContent{}, err
	}
	mc.Provider = &gollem.ProviderData{Issuer: issuer, Data: meta}
	return mc, nil
}

// webSearchBlockParam restores the block recorded by webSearchBlockContent.
// A web search content without a recorded block of its own type cannot be
// sent, so it is ErrInvalidHistoryData.
func webSearchBlockParam(content gollem.MessageContent) (anthropic.ContentBlockParamUnion, error) {
	if content.Provider == nil {
		return anthropic.ContentBlockParamUnion{}, goerr.Wrap(gollem.ErrInvalidHistoryData,
			"web search content has no provider data", goerr.V("type", content.Type))
	}
	meta, err := unmarshalClaudePartMeta(content.Provider.Data)
	if err != nil {
		return anthropic.ContentBlockParamUnion{}, err
	}
	if meta.Block == "" {
		return anthropic.ContentBlockParamUnion{}, goerr.Wrap(gollem.ErrInvalidHistoryData,
			"web search content has no recorded block", goerr.V("type", content.Type))
	}

	var block anthropic.ContentBlockParamUnion
	if err := json.Unmarshal([]byte(meta.Block), &block); err != nil {
		return anthropic.ContentBlockParamUnion{}, goerr.Wrap(gollem.ErrInvalidHistoryData,
			"failed to decode recorded web search block", goerr.V("type", content.Type), goerr.V("error", err.Error()))
	}

	switch content.Type {
	case gollem.MessageContentTypeWebSearchCall:
		if block.OfServerToolUse == nil {
			return anthropic.ContentBlockParamUnion{}, goerr.Wrap(gollem.ErrInvalidHistoryData,
				"recorded block is not a server_tool_use block", goerr.V("type", content.Type))
		}
	case gollem.MessageContentTypeWebSearchResult:
		if block.OfWebSearchToolResult == nil {
			return anthropic.ContentBlockParamUnion{}, goerr.Wrap(gollem.ErrInvalidHistoryData,
				"recorded block is not a web_search_tool_result block", goerr.V("type", content.Type))
		}
	}
	return block, nil
}

// streamedServerToolUse returns the server_tool_use block a stream started in
// b, with its input fixed: the input_json_delta text when any arrived, the
// input of content_block_start otherwise, and {} when that is empty too. The
// returned query is the web search query, or empty for another server tool.
func streamedServerToolUse(b *streamBlock) (*anthropic.ServerToolUseBlockParam, string, error) {
	p := b.serverToolUse.ToParam()

	input := json.RawMessage(b.input.String())
	if len(input) == 0 && p.Input != nil {
		data, err := json.Marshal(p.Input)
		if err != nil {
			return nil, "", goerr.Wrap(err, "failed to encode server tool input", goerr.V("id", p.ID))
		}
		input = data
	}
	if len(input) == 0 || string(input) == "null" {
		input = json.RawMessage("{}")
	}
	if _, err := jsonutil.DecodeObject(input); err != nil {
		return nil, "", goerr.Wrap(err, "failed to decode server tool input", goerr.V("id", p.ID))
	}
	p.Input = input

	if p.Name != anthropic.ServerToolUseBlockParamNameWebSearch {
		return &p, "", nil
	}
	query, err := webSearchQuery(input)
	if err != nil {
		return nil, "", goerr.Wrap(err, "failed to read web search query", goerr.V("id", p.ID))
	}
	return &p, query, nil
}
