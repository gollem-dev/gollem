package gemini

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/trace"
	"github.com/m-mizutani/goerr/v2"
	"google.golang.org/genai"
)

// Live API sessions.
//
// Asynchronous function calling exists only on the Live API
// (BidiGenerateContent over a WebSocket), not on GenerateContent. A function
// declared with behavior NON_BLOCKING runs while the model keeps talking; its
// FunctionResponse is sent later with the call's id and a scheduling value
// that tells the model what to do with it: INTERRUPT, WHEN_IDLE or SILENT.
// A session created with WithLiveAPI uses one Live connection for its whole
// life. GenerateContent sessions never send Live fields.
//
// https://ai.google.dev/gemini-api/docs/live-tools
// https://ai.google.dev/api/live

// liveConn is the part of *genai.Session that a live session uses.
type liveConn interface {
	SendClientContent(input genai.LiveClientContentInput) error
	SendToolResponse(input genai.LiveToolResponseInput) error
	Receive() (*genai.LiveServerMessage, error)
	Close() error
}

// liveConnector opens a Live connection.
type liveConnector func(ctx context.Context, model string, config *genai.LiveConnectConfig) (liveConn, error)

// WithLiveAPI makes sessions use the Live API instead of GenerateContent.
// The model must be a Live API model. Each session keeps one WebSocket
// connection, which is closed when the context given to NewSession ends or
// when the session's Close method is called; the conversation state is kept
// by the server for the life of the connection.
//
// A live session supports text, image and PDF inputs, tools and content
// middleware that does not change the history. It does not support JSON
// output, response schemas, per-call generate options or CountToken.
func WithLiveAPI() Option {
	return func(c *Client) {
		c.liveAPI = true
	}
}

// WithLiveResponseModality sets the response modality of live sessions.
// Default: genai.ModalityAudio, with output audio transcription enabled so
// that the response text is the transcription. Audio data itself is not
// returned. genai.ModalityText returns text directly, for models that
// support it.
func WithLiveResponseModality(modality genai.Modality) Option {
	return func(c *Client) {
		c.liveModality = modality
	}
}

// WithFunctionResponseScheduling sets the scheduling of the results of
// asynchronous (NON_BLOCKING) calls on live sessions.
// Default: genai.FunctionResponseSchedulingWhenIdle.
//
//   - INTERRUPT: the model stops what it is doing and reports the result.
//   - WHEN_IDLE: the model reports the result after its current work.
//   - SILENT: the model does not respond to the result and uses it later.
//
// With SILENT, Generate returns without a model turn after sending only late
// results, because the model does not respond to them.
func WithFunctionResponseScheduling(scheduling genai.FunctionResponseScheduling) Option {
	return func(c *Client) {
		c.liveScheduling = scheduling
	}
}

// WithNativeAsyncTools enables native asynchronous function calling for the
// tools named by gollem.WithAsyncTools. It has an effect only with
// WithLiveAPI, and only for a Live model that supports asynchronous function
// calling (as of the Gemini API documentation, Gemini 2.5 Flash Live Preview
// supports it and Gemini 3.1 Flash Live Preview does not). There is no API to
// ask a model for it, so it is never enabled automatically.
func WithNativeAsyncTools(enabled bool) Option {
	return func(c *Client) {
		c.nativeAsyncTools = enabled
	}
}

// NativeAsyncTools implements gollem.AsyncToolClient.
func (c *Client) NativeAsyncTools(ctx context.Context) (bool, error) {
	return c.liveAPI && c.nativeAsyncTools, nil
}

func (c *Client) connectLive(ctx context.Context, model string, config *genai.LiveConnectConfig) (liveConn, error) {
	if c.liveConnector != nil {
		return c.liveConnector(ctx, model, config)
	}
	if c.client == nil {
		return nil, goerr.New("the Gemini client is not initialized")
	}
	conn, err := c.client.Live.Connect(ctx, model, config)
	if err != nil {
		return nil, goerr.Wrap(err, "failed to connect to the Live API", goerr.V("model", model))
	}
	return conn, nil
}

// liveConnectConfig builds the setup of a live session.
func (c *Client) liveConnectConfig(cfg gollem.SessionConfig) (*genai.LiveConnectConfig, error) {
	if cfg.ContentType() == gollem.ContentTypeJSON || cfg.ResponseSchema() != nil {
		return nil, goerr.Wrap(gollem.ErrUnsupportedOperation, "a Live API session does not support JSON output or a response schema")
	}

	modality := c.liveModality
	if modality == "" {
		modality = genai.ModalityAudio
	}
	config := &genai.LiveConnectConfig{
		ResponseModalities: []genai.Modality{modality},
	}
	if modality == genai.ModalityAudio {
		config.OutputAudioTranscription = &genai.AudioTranscriptionConfig{}
	}
	if g := c.generationConfig; g != nil {
		config.Temperature = g.Temperature
		config.TopP = g.TopP
		config.TopK = g.TopK
		config.MaxOutputTokens = g.MaxOutputTokens
		config.Seed = g.Seed
		config.ThinkingConfig = g.ThinkingConfig
	}

	systemPrompt := cfg.SystemPrompt()
	if systemPrompt == "" {
		systemPrompt = c.systemPrompt
	}
	if systemPrompt != "" {
		config.SystemInstruction = &genai.Content{Parts: []*genai.Part{{Text: systemPrompt}}}
	}

	if len(cfg.Tools()) > 0 {
		async := len(cfg.AsyncTools()) > 0
		decls := make([]*genai.FunctionDeclaration, 0, len(cfg.Tools()))
		for _, tool := range cfg.Tools() {
			decl := convertToolToNewSDK(tool)
			// behavior is sent only when a tool runs asynchronously, so a
			// session without asynchronous tools sends the same setup as
			// before, also to models that do not support the field.
			if async {
				decl.Behavior = genai.BehaviorBlocking
				if cfg.IsAsyncTool(decl.Name) {
					decl.Behavior = genai.BehaviorNonBlocking
				}
			}
			decls = append(decls, decl)
		}
		config.Tools = []*genai.Tool{{FunctionDeclarations: decls}}
	}
	return config, nil
}

func (c *Client) newLiveSession(ctx context.Context, cfg gollem.SessionConfig) (*LiveSession, error) {
	config, err := c.liveConnectConfig(cfg)
	if err != nil {
		return nil, err
	}

	issuer := gollem.Issuer{Provider: gollem.LLMTypeGemini, Model: c.defaultModel, Scope: c.issuerScope}
	var restored []*genai.Content
	if cfg.History() != nil {
		restored, err = toContents(cfg.History(), issuer)
		if err != nil {
			return nil, goerr.Wrap(err, "failed to convert history to Gemini format")
		}
	}

	conn, err := c.connectLive(ctx, c.defaultModel, config)
	if err != nil {
		return nil, err
	}

	scheduling := c.liveScheduling
	if scheduling == "" {
		scheduling = genai.FunctionResponseSchedulingWhenIdle
	}
	s := &LiveSession{
		conn:       conn,
		model:      c.defaultModel,
		issuer:     issuer,
		cfg:        cfg,
		systemText: systemPromptText(config),
		scheduling: scheduling,
		liveCalls:  map[string]bool{},
		notify:     make(chan struct{}),
		done:       make(chan struct{}),
	}
	go s.receive()
	stop := context.AfterFunc(ctx, func() {
		// The connection belongs to the context it was opened with; a close
		// error cannot be reported to anyone at this point.
		_ = s.Close()
	})
	s.mu.Lock()
	s.stopClose = stop
	s.mu.Unlock()

	if len(restored) > 0 {
		// The server keeps the conversation, so a restored history is sent
		// as context without asking the model to respond.
		if err := s.sendContext(restored); err != nil {
			closeErr := s.Close()
			return nil, goerr.Wrap(err, "failed to send the restored history to the Live API", goerr.V("close_error", closeErr))
		}
	}
	return s, nil
}

func systemPromptText(config *genai.LiveConnectConfig) string {
	if config.SystemInstruction == nil || len(config.SystemInstruction.Parts) == 0 {
		return ""
	}
	return config.SystemInstruction.Parts[0].Text
}

// LiveSession is a session on the Live API, created by a Client with
// WithLiveAPI. It implements gollem.Session and gollem.AsyncToolSession.
type LiveSession struct {
	conn       liveConn
	model      string
	issuer     gollem.Issuer
	cfg        gollem.SessionConfig
	systemText string
	scheduling genai.FunctionResponseScheduling

	// exchangeMu makes Generate and Stream run one at a time; each reads the
	// server messages of its own exchange.
	exchangeMu sync.Mutex
	// sendMu serializes writes to the connection.
	sendMu sync.Mutex

	mu sync.Mutex
	// history is a local copy of the conversation that the server keeps.
	history []*genai.Content
	// liveCalls are the IDs of the calls made on this connection.
	liveCalls map[string]bool
	// heldLate are results of asynchronous calls that wait until the model
	// completes its turn, because the model was waiting for the results of
	// synchronous calls when they were given.
	heldLate []*genai.FunctionResponse
	// broken is set when an exchange stopped in the middle of a model turn:
	// the rest of that turn would be read as the answer to the next request.
	broken error
	queue  []*genai.LiveServerMessage
	recv   error
	notify chan struct{}
	done   chan struct{}

	closeOnce sync.Once
	closeErr  error
	// stopClose stops closing the connection when the context of NewSession
	// ends. It is guarded by mu.
	stopClose func() bool
}

var _ gollem.AsyncToolSession = (*LiveSession)(nil)

// receive reads every server message into the queue until the connection
// ends. It runs for the life of the connection, so messages that arrive while
// tools run are not lost.
func (s *LiveSession) receive() {
	defer close(s.done)
	for {
		msg, err := s.conn.Receive()
		s.mu.Lock()
		if err != nil {
			s.recv = err
		} else {
			s.queue = append(s.queue, msg)
		}
		close(s.notify)
		s.notify = make(chan struct{})
		s.mu.Unlock()
		if err != nil {
			return
		}
	}
}

// next returns the next server message.
func (s *LiveSession) next(ctx context.Context) (*genai.LiveServerMessage, error) {
	for {
		s.mu.Lock()
		if len(s.queue) > 0 {
			msg := s.queue[0]
			s.queue = s.queue[1:]
			s.mu.Unlock()
			return msg, nil
		}
		if s.recv != nil {
			err := s.recv
			s.mu.Unlock()
			return nil, goerr.Wrap(err, "the Live API connection ended")
		}
		ch := s.notify
		s.mu.Unlock()

		select {
		case <-ch:
		case <-ctx.Done():
			return nil, goerr.Wrap(ctx.Err(), "context done while waiting for the Live API")
		}
	}
}

// Close closes the Live connection and waits for its reader to stop.
func (s *LiveSession) Close() error {
	s.closeOnce.Do(func() {
		s.mu.Lock()
		stop := s.stopClose
		s.mu.Unlock()
		if stop != nil {
			stop()
		}
		if err := s.conn.Close(); err != nil {
			s.closeErr = goerr.Wrap(err, "failed to close the Live API connection")
		}
		<-s.done
	})
	return s.closeErr
}

func (s *LiveSession) sendContext(contents []*genai.Content) error {
	turnComplete := false
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	if err := s.conn.SendClientContent(genai.LiveClientContentInput{Turns: contents, TurnComplete: &turnComplete}); err != nil {
		return goerr.Wrap(err, "failed to send client content")
	}
	s.mu.Lock()
	s.history = append(s.history, contents...)
	s.mu.Unlock()
	return nil
}

func (s *LiveSession) sendToolResponse(responses []*genai.FunctionResponse) error {
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	if err := s.conn.SendToolResponse(genai.LiveToolResponseInput{FunctionResponses: responses}); err != nil {
		return goerr.Wrap(err, "failed to send tool response")
	}
	parts := make([]*genai.Part, 0, len(responses))
	for _, r := range responses {
		parts = append(parts, &genai.Part{FunctionResponse: r})
	}
	s.mu.Lock()
	s.history = append(s.history, &genai.Content{Role: "user", Parts: parts})
	s.mu.Unlock()
	return nil
}

// History implements gollem.Session. It returns the local copy of the
// conversation that the server keeps.
func (s *LiveSession) History() (*gollem.History, error) {
	s.mu.Lock()
	contents := append([]*genai.Content(nil), s.history...)
	s.mu.Unlock()
	return newHistory(contents, s.issuer)
}

// AppendHistory implements gollem.Session. Results of calls made on this
// connection are sent as tool responses with SILENT scheduling, so the model
// records them without responding. Model turns are kept in the local history
// only, because the server already has every turn the model generated.
// Anything else is sent as context without asking the model to respond.
func (s *LiveSession) AppendHistory(h *gollem.History) error {
	if h == nil {
		return nil
	}
	contents, err := toContents(h, s.issuer)
	if err != nil {
		return goerr.Wrap(err, "failed to convert history to Gemini format")
	}

	var other []*genai.Content
	for _, content := range contents {
		if content.Role == "model" {
			if len(other) > 0 {
				if err := s.sendContext(other); err != nil {
					return err
				}
				other = nil
			}
			s.mu.Lock()
			s.history = append(s.history, content)
			s.mu.Unlock()
			continue
		}
		responses, ok := s.liveResponses(content)
		if !ok {
			other = append(other, content)
			continue
		}
		if len(other) > 0 {
			if err := s.sendContext(other); err != nil {
				return err
			}
			other = nil
		}
		for _, r := range responses {
			r.Scheduling = genai.FunctionResponseSchedulingSilent
		}
		if err := s.sendToolResponse(responses); err != nil {
			return err
		}
	}
	if len(other) > 0 {
		return s.sendContext(other)
	}
	return nil
}

// liveResponses returns the function responses of content when every part of
// it answers a call made on this connection.
func (s *LiveSession) liveResponses(content *genai.Content) ([]*genai.FunctionResponse, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	responses := make([]*genai.FunctionResponse, 0, len(content.Parts))
	for _, p := range content.Parts {
		if p.FunctionResponse == nil || !s.liveCalls[p.FunctionResponse.ID] {
			return nil, false
		}
		r := *p.FunctionResponse
		responses = append(responses, &r)
	}
	return responses, len(responses) > 0
}

// CountToken implements gollem.Session. The Live API has no token counting.
func (s *LiveSession) CountToken(ctx context.Context, input ...gollem.Input) (int, error) {
	return 0, goerr.Wrap(gollem.ErrUnsupportedOperation, "the Live API does not count tokens")
}

// IsAsyncToolCall implements gollem.AsyncToolSession. Every call of a
// NON_BLOCKING function runs asynchronously.
func (s *LiveSession) IsAsyncToolCall(call *gollem.FunctionCall) bool {
	return s.cfg.IsAsyncTool(call.Name)
}

// AsyncToolWait implements gollem.AsyncToolSession. The Live API has no wait
// tool: results are pushed to the model with their scheduling.
func (s *LiveSession) AsyncToolWait(call *gollem.FunctionCall, resp *gollem.Response) *gollem.AsyncToolWait {
	return nil
}

// AsyncToolWaitResult implements gollem.AsyncToolSession. It is never called,
// because AsyncToolWait returns nil.
func (s *LiveSession) AsyncToolWaitResult(wait *gollem.AsyncToolWait, result gollem.AsyncToolWaitResult) gollem.FunctionResponse {
	return gollem.FunctionResponse{ID: wait.Call.ID, Name: wait.Call.Name, Data: map[string]any{}}
}

// AsyncToolNeedsRunningResult implements gollem.AsyncToolSession. A
// NON_BLOCKING call has no response until its result is ready.
func (s *LiveSession) AsyncToolNeedsRunningResult() bool { return false }

// liveRequest is the input of one exchange, split by how it is sent.
type liveRequest struct {
	parts []*genai.Part
	// sync are results of BLOCKING calls; the model is waiting for them.
	sync []*genai.FunctionResponse
	// late are results of NON_BLOCKING calls.
	late []*genai.FunctionResponse
}

func (s *LiveSession) splitInputs(inputs []gollem.Input) (*liveRequest, error) {
	req := &liveRequest{}
	for _, in := range inputs {
		switch v := in.(type) {
		case gollem.Text:
			req.parts = append(req.parts, &genai.Part{Text: string(v)})
		case gollem.Image:
			if v.MimeType() == string(gollem.ImageMimeTypeGIF) {
				return nil, goerr.New("GIF format is not supported by Gemini", goerr.V("mime_type", v.MimeType()))
			}
			req.parts = append(req.parts, &genai.Part{InlineData: &genai.Blob{MIMEType: v.MimeType(), Data: v.Data()}})
		case gollem.PDF:
			req.parts = append(req.parts, &genai.Part{InlineData: &genai.Blob{MIMEType: "application/pdf", Data: v.Data()}})
		case gollem.FunctionResponse:
			if v.Running {
				// A NON_BLOCKING call has no response until its result.
				continue
			}
			id := v.ID
			if isGeminiFallbackToolCallID(id) {
				id = ""
			}
			r := &genai.FunctionResponse{ID: id, Name: v.Name, Response: v.Data}
			if v.Error != nil {
				r.Response = map[string]any{"error_message": fmt.Sprintf("%+v", v.Error)}
			}
			if r.Response == nil {
				r.Response = map[string]any{}
			}
			if s.cfg.IsAsyncTool(v.Name) {
				r.Scheduling = s.scheduling
				req.late = append(req.late, r)
			} else {
				req.sync = append(req.sync, r)
			}
		default:
			return nil, goerr.Wrap(gollem.ErrInvalidParameter, "invalid input")
		}
	}
	return req, nil
}

// liveStop is why reading a model turn stopped.
type liveStop int

const (
	// liveStopTurnComplete: the model completed its turn and is idle.
	liveStopTurnComplete liveStop = iota
	// liveStopToolCall: the model waits for the results of BLOCKING calls.
	liveStopToolCall
)

// exchange sends the inputs and reads the model's answer, passing each part
// of it to emit as it arrives. It returns the contents it sent, for tracing.
func (s *LiveSession) exchange(ctx context.Context, inputs []gollem.Input, emit func(*gollem.ContentResponse) bool) ([]*genai.Content, error) {
	s.mu.Lock()
	broken := s.broken
	s.mu.Unlock()
	if broken != nil {
		return nil, goerr.Wrap(broken, "the Live API session stopped in the middle of a model turn and cannot continue")
	}

	req, err := s.splitInputs(inputs)
	if err != nil {
		return nil, err
	}

	sent, err := s.exchangeInputs(ctx, req, emit)
	if err != nil {
		// Whether the server received a message or a turn is in progress is
		// unknown, so the session cannot continue.
		s.mu.Lock()
		s.broken = err
		s.mu.Unlock()
	}
	return sent, err
}

func (s *LiveSession) exchangeInputs(ctx context.Context, req *liveRequest, emit func(*gollem.ContentResponse) bool) ([]*genai.Content, error) {

	var sent []*genai.Content
	expectTurn := false
	if len(req.sync) > 0 {
		if err := s.sendToolResponse(req.sync); err != nil {
			return sent, err
		}
		sent = append(sent, toolResponseContent(req.sync))
		expectTurn = true
	}
	if len(req.parts) > 0 {
		content := &genai.Content{Role: "user", Parts: req.parts}
		if err := s.sendTurn(content); err != nil {
			return sent, err
		}
		sent = append(sent, content)
		expectTurn = true
	}

	s.mu.Lock()
	late := append(s.heldLate, req.late...)
	s.heldLate = nil
	s.mu.Unlock()

	if !expectTurn {
		if len(late) == 0 {
			return sent, goerr.Wrap(gollem.ErrInvalidParameter, "no input to send to the Live API")
		}
		// The model is idle, so the results are given now.
		if err := s.sendToolResponse(late); err != nil {
			return sent, err
		}
		sent = append(sent, toolResponseContent(late))
		late = nil
		if s.scheduling == genai.FunctionResponseSchedulingSilent {
			return sent, nil
		}
	}

	for {
		stop, err := s.readTurn(ctx, emit)
		if err != nil {
			return sent, err
		}
		if stop == liveStopToolCall || len(late) == 0 {
			if len(late) > 0 {
				s.mu.Lock()
				s.heldLate = append(late, s.heldLate...)
				s.mu.Unlock()
			}
			return sent, nil
		}
		// The model completed its turn: the held results can be given.
		if err := s.sendToolResponse(late); err != nil {
			return sent, err
		}
		sent = append(sent, toolResponseContent(late))
		late = nil
		if s.scheduling == genai.FunctionResponseSchedulingSilent {
			return sent, nil
		}
	}
}

func (s *LiveSession) sendTurn(content *genai.Content) error {
	turnComplete := true
	s.sendMu.Lock()
	defer s.sendMu.Unlock()
	if err := s.conn.SendClientContent(genai.LiveClientContentInput{Turns: []*genai.Content{content}, TurnComplete: &turnComplete}); err != nil {
		return goerr.Wrap(err, "failed to send client content")
	}
	s.mu.Lock()
	s.history = append(s.history, content)
	s.mu.Unlock()
	return nil
}

func toolResponseContent(responses []*genai.FunctionResponse) *genai.Content {
	parts := make([]*genai.Part, 0, len(responses))
	for _, r := range responses {
		parts = append(parts, &genai.Part{FunctionResponse: r})
	}
	return &genai.Content{Role: "user", Parts: parts}
}

// readTurn reads server messages until the model completes its turn or waits
// for the results of BLOCKING calls. Calls of NON_BLOCKING functions are
// emitted as they arrive while the model keeps going.
func (s *LiveSession) readTurn(ctx context.Context, emit func(*gollem.ContentResponse) bool) (liveStop, error) {
	var texts strings.Builder
	var modelParts []*genai.Part
	flush := func() {
		if texts.Len() > 0 {
			modelParts = append(modelParts, &genai.Part{Text: texts.String()})
			texts.Reset()
		}
		if len(modelParts) == 0 {
			return
		}
		s.mu.Lock()
		s.history = append(s.history, &genai.Content{Role: "model", Parts: modelParts})
		s.mu.Unlock()
		modelParts = nil
	}
	send := func(resp *gollem.ContentResponse) error {
		if !emit(resp) {
			return goerr.Wrap(context.Canceled, "the receiver of the Live API response stopped")
		}
		return nil
	}

	for {
		msg, err := s.next(ctx)
		if err != nil {
			return 0, err
		}

		if u := msg.UsageMetadata; u != nil {
			if err := send(&gollem.ContentResponse{
				InputToken:          int(u.PromptTokenCount),
				OutputToken:         int(u.ResponseTokenCount),
				CacheReadInputToken: int(u.CachedContentTokenCount),
			}); err != nil {
				return 0, err
			}
		}

		if c := msg.ToolCallCancellation; c != nil && len(c.IDs) > 0 {
			if err := send(&gollem.ContentResponse{CancelledFunctionCalls: c.IDs}); err != nil {
				return 0, err
			}
		}

		if tc := msg.ToolCall; tc != nil && len(tc.FunctionCalls) > 0 {
			// Text before the calls stays before them in the history.
			if texts.Len() > 0 {
				modelParts = append(modelParts, &genai.Part{Text: texts.String()})
				texts.Reset()
			}
			calls := make([]*gollem.FunctionCall, 0, len(tc.FunctionCalls))
			blocking := false
			for i, fc := range tc.FunctionCalls {
				id := fc.ID
				if id == "" {
					id = geminiFallbackToolCallID(fc.Name, i)
				}
				args := fc.Args
				if args == nil {
					args = map[string]any{}
				}
				calls = append(calls, &gollem.FunctionCall{ID: id, Name: fc.Name, Arguments: args})
				modelParts = append(modelParts, &genai.Part{FunctionCall: &genai.FunctionCall{ID: fc.ID, Name: fc.Name, Args: args}})
				if !s.cfg.IsAsyncTool(fc.Name) {
					blocking = true
				}
			}
			s.mu.Lock()
			for _, c := range calls {
				s.liveCalls[c.ID] = true
			}
			s.mu.Unlock()
			if err := send(&gollem.ContentResponse{FunctionCalls: calls}); err != nil {
				return 0, err
			}
			if blocking {
				flush()
				return liveStopToolCall, nil
			}
		}

		sc := msg.ServerContent
		if sc == nil {
			continue
		}
		var chunk gollem.ContentResponse
		if sc.ModelTurn != nil {
			for _, p := range sc.ModelTurn.Parts {
				switch {
				case p.Thought && p.Text != "":
					chunk.Thoughts = append(chunk.Thoughts, p.Text)
				case p.Text != "":
					chunk.Texts = append(chunk.Texts, p.Text)
					texts.WriteString(p.Text)
				}
			}
		}
		if t := sc.OutputTranscription; t != nil && t.Text != "" {
			chunk.Texts = append(chunk.Texts, t.Text)
			texts.WriteString(t.Text)
		}
		if sc.TurnComplete {
			chunk.FinishReason = string(sc.TurnCompleteReason)
			if chunk.FinishReason == "" {
				chunk.FinishReason = "TURN_COMPLETE"
			}
		}
		if len(chunk.Texts) > 0 || len(chunk.Thoughts) > 0 || chunk.FinishReason != "" {
			if err := send(&chunk); err != nil {
				return 0, err
			}
		}
		if sc.TurnComplete {
			flush()
			return liveStopTurnComplete, nil
		}
	}
}

// checkGenerateOptions rejects per-call options, which the Live API cannot
// apply to one turn of a connection whose setup is fixed.
func checkGenerateOptions(opts []gollem.GenerateOption) error {
	g := gollem.NewGenerateConfig(opts...)
	if g.ResponseSchema() != nil || g.MaxTokens() != nil || g.ToolCallsDisabled() {
		return goerr.Wrap(gollem.ErrUnsupportedOperation, "a Live API session does not support per-call generate options")
	}
	return nil
}

// contentRequest builds the middleware request. A middleware cannot change
// the history, because the server keeps it.
func (s *LiveSession) contentRequest(input []gollem.Input) (*gollem.ContentRequest, []byte, error) {
	h, err := s.History()
	if err != nil {
		return nil, nil, err
	}
	before, err := json.Marshal(h)
	if err != nil {
		return nil, nil, goerr.Wrap(err, "failed to encode history")
	}
	return &gollem.ContentRequest{Inputs: input, History: h, SystemPrompt: s.systemText}, before, nil
}

func checkHistoryUnchanged(req *gollem.ContentRequest, before []byte) error {
	after, err := json.Marshal(req.History)
	if err != nil {
		return goerr.Wrap(err, "failed to encode history")
	}
	if string(after) != string(before) {
		return goerr.Wrap(gollem.ErrUnsupportedOperation, "a middleware changed the history of a Live API session, whose history is kept by the server")
	}
	return nil
}

// Generate implements gollem.Session. It returns when the model completes its
// turn or waits for the results of BLOCKING calls. Calls of NON_BLOCKING
// functions are returned together with the rest of the turn.
func (s *LiveSession) Generate(ctx context.Context, input []gollem.Input, opts ...gollem.GenerateOption) (*gollem.Response, error) {
	if err := checkGenerateOptions(opts); err != nil {
		return nil, err
	}
	s.exchangeMu.Lock()
	defer s.exchangeMu.Unlock()

	contentReq, before, err := s.contentRequest(input)
	if err != nil {
		return nil, err
	}

	base := func(ctx context.Context, req *gollem.ContentRequest) (*gollem.ContentResponse, error) {
		if err := checkHistoryUnchanged(req, before); err != nil {
			return nil, err
		}
		resp := &gollem.ContentResponse{}
		var traceData *trace.LLMCallData
		var llmErr error
		if h := trace.HandlerFrom(ctx); h != nil {
			ctx = h.StartLLMCall(ctx)
			defer func() { h.EndLLMCall(ctx, traceData, llmErr) }()
		}
		sent, err := s.exchange(ctx, req.Inputs, func(chunk *gollem.ContentResponse) bool {
			mergeContentResponse(resp, chunk)
			return true
		})
		traceData = buildGeminiTraceData(contentToResponse(resp), s.model, req.SystemPrompt, sent)
		if err != nil {
			llmErr = err
			return nil, err
		}
		return resp, nil
	}

	handler := gollem.BuildContentBlockChain(s.cfg.ContentBlockMiddlewares(), base)
	resp, err := handler(ctx, contentReq)
	if err != nil {
		return nil, err
	}
	return contentToResponse(resp), nil
}

// Stream implements gollem.Session. Text and calls are delivered as they
// arrive, so the agent starts a NON_BLOCKING call while the model is still
// talking.
func (s *LiveSession) Stream(ctx context.Context, input []gollem.Input, opts ...gollem.GenerateOption) (<-chan *gollem.Response, error) {
	if err := checkGenerateOptions(opts); err != nil {
		return nil, err
	}
	s.exchangeMu.Lock()
	contentReq, before, err := s.contentRequest(input)
	if err != nil {
		s.exchangeMu.Unlock()
		return nil, err
	}

	base := func(ctx context.Context, req *gollem.ContentRequest) (<-chan *gollem.ContentResponse, error) {
		if err := checkHistoryUnchanged(req, before); err != nil {
			return nil, err
		}
		ch := make(chan *gollem.ContentResponse)
		go func() {
			defer close(ch)
			var traceData *trace.LLMCallData
			var llmErr error
			if h := trace.HandlerFrom(ctx); h != nil {
				ctx = h.StartLLMCall(ctx)
				defer func() { h.EndLLMCall(ctx, traceData, llmErr) }()
			}
			total := &gollem.ContentResponse{}
			sent, err := s.exchange(ctx, req.Inputs, func(chunk *gollem.ContentResponse) bool {
				mergeContentResponse(total, chunk)
				return sendOrDone(ctx, ch, chunk)
			})
			traceData = buildGeminiTraceData(contentToResponse(total), s.model, req.SystemPrompt, sent)
			if err != nil {
				llmErr = err
				sendOrDone(ctx, ch, &gollem.ContentResponse{Error: err})
			}
		}()
		return ch, nil
	}

	handler := gollem.BuildContentStreamChain(s.cfg.ContentStreamMiddlewares(), base)
	stream, err := handler(ctx, contentReq)
	if err != nil {
		s.exchangeMu.Unlock()
		return nil, err
	}
	if stream == nil {
		s.exchangeMu.Unlock()
		return nil, goerr.New("middleware returned nil channel without error")
	}

	out := make(chan *gollem.Response)
	go func() {
		defer s.exchangeMu.Unlock()
		defer close(out)
		for chunk := range stream {
			resp := contentToResponse(chunk)
			if !sendOrDone(ctx, out, resp) {
				// The caller stopped reading; drain so the writer can finish.
				for range stream {
				}
				return
			}
		}
	}()
	return out, nil
}

// sendOrDone sends v on ch unless ctx is done first.
func sendOrDone[T any](ctx context.Context, ch chan<- T, v T) bool {
	select {
	case ch <- v:
		return true
	case <-ctx.Done():
		return false
	}
}

func mergeContentResponse(dst, src *gollem.ContentResponse) {
	dst.Texts = append(dst.Texts, src.Texts...)
	dst.Thoughts = append(dst.Thoughts, src.Thoughts...)
	dst.FunctionCalls = append(dst.FunctionCalls, src.FunctionCalls...)
	dst.CancelledFunctionCalls = append(dst.CancelledFunctionCalls, src.CancelledFunctionCalls...)
	if src.InputToken > 0 {
		dst.InputToken = src.InputToken
	}
	if src.OutputToken > 0 {
		dst.OutputToken = src.OutputToken
	}
	if src.CacheReadInputToken > 0 {
		dst.CacheReadInputToken = src.CacheReadInputToken
	}
	if src.FinishReason != "" {
		dst.FinishReason = src.FinishReason
	}
}

func contentToResponse(c *gollem.ContentResponse) *gollem.Response {
	if c.Error != nil {
		return &gollem.Response{Error: c.Error}
	}
	return &gollem.Response{
		Texts:                  c.Texts,
		Thoughts:               c.Thoughts,
		FunctionCalls:          c.FunctionCalls,
		InputToken:             c.InputToken,
		OutputToken:            c.OutputToken,
		CacheReadInputToken:    c.CacheReadInputToken,
		FinishReason:           c.FinishReason,
		CancelledFunctionCalls: c.CancelledFunctionCalls,
	}
}
