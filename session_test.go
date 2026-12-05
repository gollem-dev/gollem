package gollem_test

import (
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/gt"
)

func TestSessionPromptCacheOption(t *testing.T) {
	t.Run("disabled by default", func(t *testing.T) {
		cfg := gollem.NewSessionConfig()
		gt.False(t, cfg.PromptCache())
	})

	t.Run("enabled via WithSessionPromptCache", func(t *testing.T) {
		cfg := gollem.NewSessionConfig(gollem.WithSessionPromptCache(true))
		gt.True(t, cfg.PromptCache())
	})

	t.Run("explicitly disabled", func(t *testing.T) {
		cfg := gollem.NewSessionConfig(gollem.WithSessionPromptCache(false))
		gt.False(t, cfg.PromptCache())
	})
}

func TestSessionWebSearchOption(t *testing.T) {
	t.Run("nil when not set", func(t *testing.T) {
		cfg := gollem.NewSessionConfig()
		gt.Nil(t, cfg.WebSearch())
	})

	t.Run("returns the settings", func(t *testing.T) {
		cfg := gollem.NewSessionConfig(gollem.WithSessionWebSearch(gollem.WebSearch{
			AllowedDomains: []string{"example.com"},
			MaxUses:        2,
		}))
		ws := cfg.WebSearch()
		if ws == nil {
			t.Fatal("web search settings are nil")
		}
		gt.Equal(t, gollem.WebSearch{AllowedDomains: []string{"example.com"}, MaxUses: 2}, *ws)
	})

	t.Run("slices are copied", func(t *testing.T) {
		domains := []string{"example.com"}
		cfg := gollem.NewSessionConfig(gollem.WithSessionWebSearch(gollem.WebSearch{BlockedDomains: domains}))
		// Changing the caller's slice does not change the configuration.
		domains[0] = "example.org"
		ws := cfg.WebSearch()
		gt.Equal(t, []string{"example.com"}, ws.BlockedDomains)
		// Changing the returned slice does not change the configuration.
		ws.BlockedDomains[0] = "example.net"
		gt.Equal(t, []string{"example.com"}, cfg.WebSearch().BlockedDomains)
	})
}
