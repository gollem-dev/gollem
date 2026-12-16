// Package vertexlabel holds the label handling shared by the Vertex AI clients
// of gollem: merging labels from the client and the context, and validating
// header labels before they become HTTP header fields.
package vertexlabel

import (
	"maps"
	"net/http"
	"strings"

	"github.com/m-mizutani/goerr/v2"
	"golang.org/x/net/http/httpguts"
)

// HeaderPrefix is the prefix of the request header that carries a header label
// to the Vertex AI inference request metadata log. The label key follows it.
const HeaderPrefix = "x-goog-agent-platform-observability-label-"

// Merge returns a new map holding base overridden by each of overrides in
// order, so that a later map wins for an equal key. It returns nil when the
// result is empty, so that callers can send nothing for no labels.
func Merge(base map[string]string, overrides ...map[string]string) map[string]string {
	size := len(base)
	for _, o := range overrides {
		size += len(o)
	}
	if size == 0 {
		return nil
	}
	merged := make(map[string]string, size)
	maps.Copy(merged, base)
	for _, o := range overrides {
		maps.Copy(merged, o)
	}
	return merged
}

// MergeHeaderLabels is Merge for header labels. It converts every key to
// lower case before merging, because HTTP header names are case insensitive:
// without it, "tenant" and "Tenant" would stay two entries and become the same
// header with an unpredictable value.
func MergeHeaderLabels(base map[string]string, overrides ...map[string]string) map[string]string {
	lowered := make([]map[string]string, len(overrides))
	for i, o := range overrides {
		lowered[i] = lowerKeys(o)
	}
	return Merge(lowerKeys(base), lowered...)
}

func lowerKeys(labels map[string]string) map[string]string {
	if len(labels) == 0 {
		return nil
	}
	lowered := make(map[string]string, len(labels))
	for k, v := range labels {
		lowered[strings.ToLower(k)] = v
	}
	return lowered
}

// ValidateHeaderLabels checks that every key appended to HeaderPrefix is a
// valid HTTP field name and that every value is a valid HTTP field value, by
// the same rules net/http applies when it sends the request.
func ValidateHeaderLabels(labels map[string]string) error {
	for k, v := range labels {
		if k == "" {
			return goerr.New("header label key must not be empty")
		}
		if !httpguts.ValidHeaderFieldName(HeaderPrefix + k) {
			return goerr.New("header label key contains a character not allowed in an HTTP header name",
				goerr.V("key", k))
		}
		if !httpguts.ValidHeaderFieldValue(v) {
			return goerr.New("header label value contains a character not allowed in an HTTP header value",
				goerr.V("key", k))
		}
	}
	return nil
}

// Header returns the header labels as HTTP header fields, or nil when there
// are none. The labels must have passed ValidateHeaderLabels.
func Header(labels map[string]string) http.Header {
	if len(labels) == 0 {
		return nil
	}
	h := make(http.Header, len(labels))
	for k, v := range labels {
		h.Set(HeaderPrefix+k, v)
	}
	return h
}
