package gollem

import "context"

// Session is a session for the LLM. It maintains conversation state across
// multiple calls and can be used with the Agent (via Execute) or standalone
// for direct LLM interaction.
type Session interface {
	// Generate sends input to the LLM and returns the complete response.
	// Optional GenerateOption values override session-level defaults
	// (e.g. max tokens, response schema) for this single call only.
	Generate(ctx context.Context, input []Input, opts ...GenerateOption) (*Response, error)

	// Stream sends input to the LLM and returns a channel that yields
	// response chunks as they arrive. Optional GenerateOption values
	// override session-level defaults for this single call only.
	// The channel is closed when the response is complete.
	Stream(ctx context.Context, input []Input, opts ...GenerateOption) (<-chan *Response, error)

	History() (*History, error)
	AppendHistory(*History) error
	CountToken(ctx context.Context, input ...Input) (int, error)
}

// SessionConfig is the configuration for the new session. This is required for only LLM client implementations.
type SessionConfig struct {
	history        *History
	contentType    ContentType
	systemPrompt   string
	tools          []Tool
	responseSchema *Parameter
	promptCache    bool
	webSearch      *WebSearch

	// Middleware fields (ToolMiddleware excluded - managed at Agent layer)
	contentBlockMiddlewares  []ContentBlockMiddleware
	contentStreamMiddlewares []ContentStreamMiddleware
}

// History returns the history of the session.
func (c *SessionConfig) History() *History {
	return c.history
}

// SystemPrompt returns the system prompt of the session.
func (c *SessionConfig) SystemPrompt() string {
	return c.systemPrompt
}

// ContentType returns the content type of the session.
func (c *SessionConfig) ContentType() ContentType {
	return c.contentType
}

// Tools returns the tools of the session.
func (c *SessionConfig) Tools() []Tool {
	return c.tools
}

// ContentBlockMiddlewares returns the content block middlewares of the session.
func (c *SessionConfig) ContentBlockMiddlewares() []ContentBlockMiddleware {
	return c.contentBlockMiddlewares
}

// ContentStreamMiddlewares returns the content stream middlewares of the session.
func (c *SessionConfig) ContentStreamMiddlewares() []ContentStreamMiddleware {
	return c.contentStreamMiddlewares
}

// ResponseSchema returns the response schema of the session.
func (c *SessionConfig) ResponseSchema() *Parameter {
	return c.responseSchema
}

// PromptCache reports whether provider prompt caching is enabled for the session.
func (c *SessionConfig) PromptCache() bool {
	return c.promptCache
}

// WebSearch returns the web search settings of the session, or nil when web
// search is not enabled. The returned value is a copy, so changing it does not
// change the session configuration.
func (c *SessionConfig) WebSearch() *WebSearch {
	if c.webSearch == nil {
		return nil
	}
	ws := c.webSearch.clone()
	return &ws
}

// NewSessionConfig creates a new session configuration. This is required for only LLM client implementations.
func NewSessionConfig(options ...SessionOption) SessionConfig {
	cfg := SessionConfig{}
	for _, option := range options {
		option(&cfg)
	}
	return cfg
}

// SessionOption is the option for the session configuration. This is required for only LLM client implementations.
type SessionOption func(cfg *SessionConfig)

// WithSessionHistory sets the history for the session.
// Usage:
// session, err := llmClient.NewSession(ctx, gollem.WithSessionHistory(history))
func WithSessionHistory(history *History) SessionOption {
	return func(cfg *SessionConfig) {
		cfg.history = history
	}
}

// WithSessionContentType sets the content type for the session.
// Usage:
// session, err := llmClient.NewSession(ctx, gollem.WithSessionContentType(gollem.ContentTypeJSON))
func WithSessionContentType(contentType ContentType) SessionOption {
	return func(cfg *SessionConfig) {
		cfg.contentType = contentType
	}
}

// WithSessionTools sets the tools for the session.
// Usage:
// session, err := llmClient.NewSession(ctx, gollem.WithSessionTools(tools))
func WithSessionTools(tools ...Tool) SessionOption {
	return func(cfg *SessionConfig) {
		cfg.tools = append(cfg.tools, tools...)
	}
}

// WithSessionSystemPrompt sets the system prompt for the session.
// Usage:
// session, err := llmClient.NewSession(ctx, gollem.WithSessionSystemPrompt("You are a helpful assistant."))
func WithSessionSystemPrompt(systemPrompt string) SessionOption {
	return func(cfg *SessionConfig) {
		cfg.systemPrompt = systemPrompt
	}
}

// WithSessionContentBlockMiddleware sets the content block middlewares for the session.
// Usage:
// session, err := llmClient.NewSession(ctx, gollem.WithSessionContentBlockMiddleware(middleware1, middleware2))
func WithSessionContentBlockMiddleware(middlewares ...ContentBlockMiddleware) SessionOption {
	return func(cfg *SessionConfig) {
		cfg.contentBlockMiddlewares = append(cfg.contentBlockMiddlewares, middlewares...)
	}
}

// WithSessionContentStreamMiddleware sets the content stream middlewares for the session.
// Usage:
// session, err := llmClient.NewSession(ctx, gollem.WithSessionContentStreamMiddleware(middleware1, middleware2))
func WithSessionContentStreamMiddleware(middlewares ...ContentStreamMiddleware) SessionOption {
	return func(cfg *SessionConfig) {
		cfg.contentStreamMiddlewares = append(cfg.contentStreamMiddlewares, middlewares...)
	}
}

// WithSessionResponseSchema sets the response schema for the session.
// The schema defines the structure of JSON output from the LLM.
// This option should be used with ContentTypeJSON.
//
// Usage:
//
//	schema := &gollem.Parameter{
//	    Title: "UserProfile",
//	    Description: "User profile information",
//	    Type: gollem.TypeObject,
//	    Properties: map[string]*gollem.Parameter{
//	        "name": {Type: gollem.TypeString, Description: "User name", Required: true},
//	        "age": {Type: gollem.TypeInteger, Description: "User age"},
//	    },
//	}
//	session, err := client.NewSession(ctx,
//	    gollem.WithSessionContentType(gollem.ContentTypeJSON),
//	    gollem.WithSessionResponseSchema(schema))
func WithSessionResponseSchema(schema *Parameter) SessionOption {
	return func(cfg *SessionConfig) {
		cfg.responseSchema = schema
	}
}

// WithSessionPromptCache enables provider prompt caching for the session.
// Currently only the Claude provider acts on it: when enabled it injects
// ephemeral cache_control breakpoints on the stable prefix (system prompt and
// tools) and on the growing conversation tail, so repeated prefixes are served
// from Claude's prompt cache. OpenAI and Gemini cache automatically regardless
// of this flag, and the Ollama server reuses its own KV cache; it does not
// change their requests. Default: disabled.
//
// Usage:
// session, err := client.NewSession(ctx, gollem.WithSessionPromptCache(true))
func WithSessionPromptCache(enabled bool) SessionOption {
	return func(cfg *SessionConfig) {
		cfg.promptCache = enabled
	}
}

// WebSearch is the settings of the web search that the provider runs on its
// own servers during a Generate or Stream call. The results are reported in
// Response.WebSearches, Response.WebSearchCitations and
// Response.WebSearchRequests.
type WebSearch struct {
	// AllowedDomains limits the search results to these domains. It cannot be
	// set together with BlockedDomains.
	AllowedDomains []string
	// BlockedDomains removes these domains from the search results. It cannot
	// be set together with AllowedDomains.
	BlockedDomains []string
	// MaxUses is the maximum number of searches in one Generate or Stream
	// call. 0 means the provider's default.
	MaxUses int
}

// clone returns a copy of ws that shares no slice with it.
func (ws WebSearch) clone() WebSearch {
	return WebSearch{
		AllowedDomains: cloneStrings(ws.AllowedDomains),
		BlockedDomains: cloneStrings(ws.BlockedDomains),
		MaxUses:        ws.MaxUses,
	}
}

// cloneStrings returns a copy of s, keeping nil as nil.
func cloneStrings(s []string) []string {
	if s == nil {
		return nil
	}
	return append([]string{}, s...)
}

// WithSessionWebSearch enables the web search that the provider runs on its
// own servers. Currently only the Claude provider supports it (both the
// Anthropic API and Vertex AI clients); the other providers return
// ErrUnsupportedWebSearch from NewSession, so that a requested search is never
// dropped silently. A client returns ErrInvalidParameter from NewSession when
// both AllowedDomains and BlockedDomains are set or MaxUses is negative.
//
// It is a session option and not a per-call option: the search tool is sent as
// part of the tool list, and Claude binds thinking blocks to the tool list they
// were generated with, so the tool list cannot change in the middle of a
// conversation.
//
// Do not use it together with a response schema (WithSessionResponseSchema or
// a per-call schema): Claude does not allow citations, which web search
// results carry, together with structured outputs.
//
// Usage:
//
//	session, err := client.NewSession(ctx, gollem.WithSessionWebSearch(gollem.WebSearch{
//	    AllowedDomains: []string{"example.com"},
//	    MaxUses:        3,
//	}))
func WithSessionWebSearch(ws WebSearch) SessionOption {
	return func(cfg *SessionConfig) {
		c := ws.clone()
		cfg.webSearch = &c
	}
}

// ContentType represents the type of content to be generated by the LLM.
type ContentType string

const (
	// ContentTypeText represents plain text content.
	ContentTypeText ContentType = "text"
	// ContentTypeJSON represents JSON content.
	ContentTypeJSON ContentType = "json"
)
