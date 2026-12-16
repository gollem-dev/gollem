package gemini

import (
	"context"
	"maps"
	"net/http"

	"github.com/gollem-dev/gollem/internal/vertexlabel"
	"github.com/m-mizutani/goerr/v2"
	"google.golang.org/genai"
)

type ctxLabelsKey struct{}
type ctxHeaderLabelsKey struct{}

// WithLabels sets request body labels sent in the "labels" field of every
// Generate and Stream call. Vertex AI passes them to Cloud Billing and to the
// inference request metadata log, where they appear in the entry's labels.
//
// Giving the option more than once merges the maps; a later option wins for an
// equal key. Labels set with ContextWithLabels override these for an equal key.
// The format of keys and values is validated by Vertex AI, not by gollem.
// CountToken and GenerateEmbedding do not send labels, because Vertex AI
// accepts no labels on countTokens and embedContent.
func WithLabels(labels map[string]string) Option {
	return func(c *Client) {
		c.labels = vertexlabel.Merge(c.labels, labels)
	}
}

// WithHeaderLabels sets header labels sent with every Generate, Stream and WebSearch call,
// one request header per label in the form
// "x-goog-agent-platform-observability-label-KEY: VALUE". Vertex AI writes
// them to the inference request metadata log.
//
// A key must be a valid HTTP header name token and a value must not contain
// a control character; New returns an error otherwise. Keys are converted to
// lower case, because HTTP header names are case insensitive. Giving the option more than once merges
// the maps; a later option wins for an equal key. Labels set with
// ContextWithHeaderLabels override these for an equal key. CountToken and
// GenerateEmbedding do not send them.
func WithHeaderLabels(labels map[string]string) Option {
	return func(c *Client) {
		c.headerLabels = vertexlabel.MergeHeaderLabels(c.headerLabels, labels)
	}
}

// ContextWithLabels returns a child context of ctx whose Generate and Stream
// calls (and WebSearch calls) add labels to the request body labels set with WithLabels. A label
// given here wins over the client's for an equal key, and over a label set by
// an outer ContextWithLabels. ctx itself is not changed, and the map is copied.
func ContextWithLabels(ctx context.Context, labels map[string]string) context.Context {
	return context.WithValue(ctx, ctxLabelsKey{}, vertexlabel.Merge(labelsFromContext(ctx), labels))
}

// ContextWithHeaderLabels is the header label counterpart of
// ContextWithLabels. The labels are validated when Generate or Stream is
// called, which returns an error for an invalid label.
func ContextWithHeaderLabels(ctx context.Context, labels map[string]string) context.Context {
	return context.WithValue(ctx, ctxHeaderLabelsKey{}, vertexlabel.MergeHeaderLabels(headerLabelsFromContext(ctx), labels))
}

func labelsFromContext(ctx context.Context) map[string]string {
	labels, _ := ctx.Value(ctxLabelsKey{}).(map[string]string)
	return labels
}

func headerLabelsFromContext(ctx context.Context) map[string]string {
	labels, _ := ctx.Value(ctxHeaderLabelsKey{}).(map[string]string)
	return labels
}

// applyLabels merges the client's labels with the ones of ctx and writes them
// to cfg: request body labels to Labels, header labels to HTTPOptions.Headers.
// cfg is a per-call copy; the maps and the HTTPOptions it points to are
// replaced, not changed in place.
func applyLabels(ctx context.Context, cfg *genai.GenerateContentConfig, clientLabels, clientHeaderLabels map[string]string) error {
	if labels := vertexlabel.Merge(clientLabels, labelsFromContext(ctx)); labels != nil {
		cfg.Labels = labels
	}
	headerLabels := vertexlabel.MergeHeaderLabels(clientHeaderLabels, headerLabelsFromContext(ctx))
	if err := vertexlabel.ValidateHeaderLabels(headerLabels); err != nil {
		return goerr.Wrap(err, "invalid header label given with ContextWithHeaderLabels")
	}
	header := vertexlabel.Header(headerLabels)
	if header == nil {
		return nil
	}
	httpOptions := genai.HTTPOptions{}
	if cfg.HTTPOptions != nil {
		httpOptions = *cfg.HTTPOptions
	}
	merged := httpOptions.Headers.Clone()
	if merged == nil {
		merged = http.Header{}
	}
	maps.Copy(merged, header)
	httpOptions.Headers = merged
	cfg.HTTPOptions = &httpOptions
	return nil
}
