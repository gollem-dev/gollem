package gemini

import (
	"context"

	"github.com/gollem-dev/gollem"
	"google.golang.org/genai"
)

// Export convert functions for testing
var (
	ConvertTool                = convertTool
	ConvertParameterToSchema   = convertParameterToSchema
	TokenLimitErrorOptions     = tokenLimitErrorOptions
	ContentsToTraceMessages    = contentsToTraceMessages
	GeminiFallbackToolCallID   = geminiFallbackToolCallID
	IsGeminiFallbackToolCallID = isGeminiFallbackToolCallID
	ProcessResponse            = processResponse
	MergeStreamedParts         = mergeStreamedParts
	NewHistoryContent          = newHistoryContent
	ConvertToolToNewSDK        = convertToolToNewSDK
	SetResponseSchema          = setResponseSchema
	ToContents                 = toContents
	NewHistory                 = newHistory
	WebSearchWithAPIClient     = webSearch
)

// GetGenerationConfig returns the generationConfig for testing
func (c *Client) GetGenerationConfig() *genai.GenerateContentConfig {
	return c.generationConfig
}

// NewClientWithOptions builds a Client through the same defaults and option
// handling New uses, for tests that must not reach GCP.
func NewClientWithOptions(options ...Option) *Client {
	return newConfiguredClient("test-project", "test-location", options...)
}

// Export for testing
type APIClient = apiClient

// NewSessionWithAPIClient creates a new session with a custom API client for testing
func NewSessionWithAPIClient(client apiClient, cfg gollem.SessionConfig, model string) (*Session, error) {
	issuer := gollem.Issuer{Provider: gollem.LLMTypeGemini, Model: model}

	// Initialize historyContents from config
	var historyContents []*genai.Content
	if cfg.History() != nil {
		var err error
		historyContents, err = toContents(cfg.History(), issuer)
		if err != nil {
			return nil, err
		}
	}

	// Create generation config
	config := &genai.GenerateContentConfig{}

	return &Session{
		apiClient:       client,
		model:           model,
		config:          config,
		historyContents: historyContents,
		issuer:          issuer,
		cfg:             cfg,
	}, nil
}

// SetSessionAPIClient sets the API client for testing
func SetSessionAPIClient(s *Session, client apiClient) {
	s.apiClient = client
}

// SetSessionModel sets the model for testing
func SetSessionModel(s *Session, model string) {
	s.model = model
}

// SetSessionConfig sets the config for testing
func SetSessionConfig(s *Session, config *genai.GenerateContentConfig) {
	s.config = config
}

// SetSessionCfg sets the cfg for testing
func SetSessionCfg(s *Session, cfg gollem.SessionConfig) {
	s.cfg = cfg
}

// LiveConn is the connection interface of a live session.
type LiveConn = liveConn

// SetLiveConnector replaces the Live API connection of c.
func SetLiveConnector(c *Client, connect func(ctx context.Context, model string, config *genai.LiveConnectConfig) (LiveConn, error)) {
	c.liveConnector = connect
}

// SetGenAIClient sets the underlying genai client of c.
func SetGenAIClient(c *Client, client *genai.Client) {
	c.client = client
}
