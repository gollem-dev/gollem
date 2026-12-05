package gemini

import (
	"context"

	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/goerr/v2"
)

// WebSearch is not supported by the Gemini client. It always returns
// gollem.ErrUnsupportedOperation.
func (c *Client) WebSearch(ctx context.Context, query string, opts ...gollem.WebSearchOption) (*gollem.WebSearchResult, error) {
	return nil, goerr.Wrap(gollem.ErrUnsupportedOperation, "Gemini client does not support web search")
}
