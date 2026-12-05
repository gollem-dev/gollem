package gollem_test

import (
	"errors"
	"fmt"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/gt"
)

func TestWebSearchConfig(t *testing.T) {
	t.Run("no options", func(t *testing.T) {
		cfg := gollem.NewWebSearchConfig()
		gt.A(t, cfg.AllowedDomains()).Length(0)
		gt.A(t, cfg.BlockedDomains()).Length(0)
	})

	t.Run("domains are accumulated", func(t *testing.T) {
		cfg := gollem.NewWebSearchConfig(
			gollem.WithWebSearchAllowedDomains("example.com"),
			gollem.WithWebSearchAllowedDomains("example.org"),
			gollem.WithWebSearchBlockedDomains("example.net"),
		)
		gt.Equal(t, []string{"example.com", "example.org"}, cfg.AllowedDomains())
		gt.Equal(t, []string{"example.net"}, cfg.BlockedDomains())
	})

	t.Run("returned slices are copies", func(t *testing.T) {
		cfg := gollem.NewWebSearchConfig(gollem.WithWebSearchBlockedDomains("example.com"))
		cfg.BlockedDomains()[0] = "example.org"
		gt.Equal(t, []string{"example.com"}, cfg.BlockedDomains())
	})
}

func TestWebSearchError(t *testing.T) {
	err := fmt.Errorf("wrapped: %w", &gollem.WebSearchError{Code: "unavailable"})
	var wsErr *gollem.WebSearchError
	gt.True(t, errors.As(err, &wsErr)).Required()
	gt.Equal(t, "unavailable", wsErr.Code)
	gt.Equal(t, "web search failed: unavailable", wsErr.Error())
}
