package claude

import (
	"context"
	"encoding/base64"
	"encoding/json"

	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/gollem-dev/gollem/internal/vertexlabel"
	"github.com/m-mizutani/goerr/v2"
)

// vertexLabelsHeader is the request header that carries request labels of a
// partner model on Vertex AI, as base64 of a JSON object.
const vertexLabelsHeader = "X-Vertex-AI-Labels"

type ctxVertexLabelsKey struct{}
type ctxVertexHeaderLabelsKey struct{}

// WithVertexLabels sets request labels sent with every Generate, Stream and
// WebSearch call of a VertexClient. Claude takes them in the
// "X-Vertex-AI-Labels" header (base64 of a JSON object) instead of the request
// body. Vertex AI passes them to Cloud Billing; they are not written to the
// inference request metadata log, for which WithVertexHeaderLabels is used.
// Vertex AI returns an error for a model that does not support request labels.
//
// Giving the option more than once merges the maps; a later option wins for an
// equal key. Labels set with ContextWithVertexLabels override these for an
// equal key. The format of keys and values is validated by Vertex AI, not by
// gollem. CountToken and GenerateEmbedding do not send labels.
func WithVertexLabels(labels map[string]string) VertexOption {
	return func(c *VertexClient) {
		c.labels = vertexlabel.Merge(c.labels, labels)
	}
}

// WithVertexHeaderLabels sets header labels sent with every Generate, Stream
// and WebSearch call of a VertexClient, one request header per label in the
// form "x-goog-agent-platform-observability-label-KEY: VALUE". Vertex AI
// writes them to the inference request metadata log.
//
// A key must be a valid HTTP header name token and a value must not contain
// a control character; NewWithVertex returns an error otherwise. Keys are
// converted to lower case, because HTTP header names are case insensitive.
// Giving the option more than once merges the maps; a later option wins for an
// equal key. Labels set with ContextWithVertexHeaderLabels override these for
// an equal key. CountToken and GenerateEmbedding do not send them.
func WithVertexHeaderLabels(labels map[string]string) VertexOption {
	return func(c *VertexClient) {
		c.headerLabels = vertexlabel.MergeHeaderLabels(c.headerLabels, labels)
	}
}

// ContextWithVertexLabels returns a child context of ctx whose VertexClient
// Generate, Stream and WebSearch calls add labels to the request labels set
// with WithVertexLabels. A label given here wins over the client's for an
// equal key, and over a label set by an outer ContextWithVertexLabels. ctx
// itself is not changed, and the map is copied. Labels set with the gemini
// package's context functions do not reach a VertexClient.
func ContextWithVertexLabels(ctx context.Context, labels map[string]string) context.Context {
	return context.WithValue(ctx, ctxVertexLabelsKey{}, vertexlabel.Merge(vertexLabelsFromContext(ctx), labels))
}

// ContextWithVertexHeaderLabels is the header label counterpart of
// ContextWithVertexLabels. The labels are validated when Generate, Stream or
// WebSearch is called, which returns an error for an invalid label.
func ContextWithVertexHeaderLabels(ctx context.Context, labels map[string]string) context.Context {
	return context.WithValue(ctx, ctxVertexHeaderLabelsKey{}, vertexlabel.MergeHeaderLabels(vertexHeaderLabelsFromContext(ctx), labels))
}

func vertexLabelsFromContext(ctx context.Context) map[string]string {
	labels, _ := ctx.Value(ctxVertexLabelsKey{}).(map[string]string)
	return labels
}

func vertexHeaderLabelsFromContext(ctx context.Context) map[string]string {
	labels, _ := ctx.Value(ctxVertexHeaderLabelsKey{}).(map[string]string)
	return labels
}

// vertexLabelOptions merges the client's request labels and header labels with
// the ones of ctx and returns them as request options: one
// "X-Vertex-AI-Labels" header for the request labels, and one header per
// header label.
func vertexLabelOptions(ctx context.Context, clientLabels, clientHeaderLabels map[string]string) ([]option.RequestOption, error) {
	headerLabels := vertexlabel.MergeHeaderLabels(clientHeaderLabels, vertexHeaderLabelsFromContext(ctx))
	if err := vertexlabel.ValidateHeaderLabels(headerLabels); err != nil {
		return nil, goerr.Wrap(err, "invalid header label given with ContextWithVertexHeaderLabels")
	}
	opts := make([]option.RequestOption, 0, len(headerLabels)+1)
	for k, v := range headerLabels {
		opts = append(opts, option.WithHeader(vertexlabel.HeaderPrefix+k, v))
	}

	if labels := vertexlabel.Merge(clientLabels, vertexLabelsFromContext(ctx)); labels != nil {
		raw, err := json.Marshal(labels)
		if err != nil {
			return nil, goerr.Wrap(err, "failed to encode request labels")
		}
		opts = append(opts, option.WithHeader(vertexLabelsHeader, base64.StdEncoding.EncodeToString(raw)))
	}
	return opts, nil
}
