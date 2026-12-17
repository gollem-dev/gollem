package ollama

import (
	"context"

	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/goerr/v2"
)

// Decide returns gollem.ErrUnsupportedOperation, because Ollama has no
// decision API.
//
// Experimental: LLMClient.Decide may change in a breaking way in a future
// release.
func (c *Client) Decide(ctx context.Context, input []gollem.Input, questions map[string]gollem.DecisionQuestion) (*gollem.DecisionResult, error) {
	return nil, goerr.Wrap(gollem.ErrUnsupportedOperation, "Ollama does not support decision")
}
