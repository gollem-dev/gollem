package claude

import (
	"context"

	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/goerr/v2"
)

// Decide returns gollem.ErrUnsupportedOperation, because Claude has no
// decision API.
//
// Experimental: LLMClient.Decide may change in a breaking way in a future
// release.
func (c *Client) Decide(ctx context.Context, input []gollem.Input, questions map[string]gollem.DecisionQuestion) (*gollem.DecisionResult, error) {
	return nil, goerr.Wrap(gollem.ErrUnsupportedOperation, "Claude does not support decision")
}

// Decide returns gollem.ErrUnsupportedOperation, because Claude on Vertex AI
// has no decision API.
//
// Experimental: LLMClient.Decide may change in a breaking way in a future
// release.
func (c *VertexClient) Decide(ctx context.Context, input []gollem.Input, questions map[string]gollem.DecisionQuestion) (*gollem.DecisionResult, error) {
	return nil, goerr.Wrap(gollem.ErrUnsupportedOperation, "Claude on Vertex AI does not support decision")
}
