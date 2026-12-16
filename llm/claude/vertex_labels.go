package claude

import (
	"context"

	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/gollem-dev/gollem/internal/vertexlabel"
	"github.com/m-mizutani/goerr/v2"
)

type ctxVertexHeaderLabelsKey struct{}

// WithVertexHeaderLabels sets header labels sent with every Generate and
// Stream call of a VertexClient, one request header per label in the form
// "x-goog-agent-platform-observability-label-KEY: VALUE". They are meant for
// the Vertex AI inference request metadata log; whether Vertex AI writes them
// for Claude models follows Vertex AI's behavior.
//
// A key must be a valid HTTP header name token and a value must not contain
// a control character; NewWithVertex returns an error otherwise. Keys are
// converted to lower case, because HTTP header names are case insensitive. Giving the option more than
// once merges the maps; a later option wins for an equal key. Labels set with
// ContextWithVertexHeaderLabels override these for an equal key. CountToken
// does not send them.
func WithVertexHeaderLabels(labels map[string]string) VertexOption {
	return func(c *VertexClient) {
		c.headerLabels = vertexlabel.MergeHeaderLabels(c.headerLabels, labels)
	}
}

// ContextWithVertexHeaderLabels returns a child context of ctx whose
// VertexClient Generate and Stream calls add header labels to the ones set
// with WithVertexHeaderLabels. A label given here wins over the client's for
// an equal key, and over a label set by an outer ContextWithVertexHeaderLabels.
// ctx itself is not changed, and the map is copied. The labels are validated
// when Generate or Stream is called, which returns an error for an invalid
// label. Labels set with the gemini package's context functions do not reach
// a VertexClient.
func ContextWithVertexHeaderLabels(ctx context.Context, labels map[string]string) context.Context {
	return context.WithValue(ctx, ctxVertexHeaderLabelsKey{}, vertexlabel.MergeHeaderLabels(vertexHeaderLabelsFromContext(ctx), labels))
}

func vertexHeaderLabelsFromContext(ctx context.Context) map[string]string {
	labels, _ := ctx.Value(ctxVertexHeaderLabelsKey{}).(map[string]string)
	return labels
}

// vertexHeaderLabelOptions merges the client's header labels with the ones of
// ctx and returns them as request options, one header per label.
func vertexHeaderLabelOptions(ctx context.Context, clientLabels map[string]string) ([]option.RequestOption, error) {
	labels := vertexlabel.MergeHeaderLabels(clientLabels, vertexHeaderLabelsFromContext(ctx))
	if err := vertexlabel.ValidateHeaderLabels(labels); err != nil {
		return nil, goerr.Wrap(err, "invalid header label given with ContextWithVertexHeaderLabels")
	}
	opts := make([]option.RequestOption, 0, len(labels))
	for k, v := range labels {
		opts = append(opts, option.WithHeader(vertexlabel.HeaderPrefix+k, v))
	}
	return opts, nil
}
