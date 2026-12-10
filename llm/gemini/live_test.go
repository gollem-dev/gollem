package gemini_test

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"cloud.google.com/go/auth"
	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/internal/asynctest"
	"github.com/gollem-dev/gollem/llm/gemini"
	"github.com/gorilla/websocket"
	"github.com/m-mizutani/gt"
	"google.golang.org/genai"
)

type staticToken struct{}

func (staticToken) Token(ctx context.Context) (*auth.Token, error) {
	return &auth.Token{Value: "test-token", Expiry: time.Now().Add(time.Hour)}, nil
}

// liveConn is the server side of one Live API connection of the fake.
type liveConn struct {
	t    *testing.T
	ws   *websocket.Conn
	read chan map[string]any
}

// next returns the next client message, failing the test if none arrives.
func (c *liveConn) next() map[string]any {
	select {
	case msg, ok := <-c.read:
		if !ok {
			c.t.Errorf("the client closed the connection")
			return map[string]any{}
		}
		return msg
	case <-time.After(asynctest.Timeout):
		c.t.Errorf("no client message")
		return map[string]any{}
	}
}

// send writes a server message.
func (c *liveConn) send(msg string) {
	if err := c.ws.WriteMessage(websocket.TextMessage, []byte(msg)); err != nil {
		c.t.Errorf("failed to write server message: %v", err)
	}
}

// closed reports whether the client closed the connection within the
// timeout without sending another message.
func (c *liveConn) closed() bool {
	select {
	case msg, ok := <-c.read:
		if ok {
			c.t.Errorf("unexpected client message %v", msg)
		}
		return !ok
	case <-time.After(asynctest.Timeout):
		return false
	}
}

// liveServer is a fake Live API WebSocket endpoint. script runs the server
// side of each connection; it reads the setup message first.
type liveServer struct {
	srv  *httptest.Server
	done chan struct{}
	// generateContent records GenerateContent request bodies.
	mu              sync.Mutex
	generateContent []map[string]any
}

func newLiveServer(t *testing.T, script func(c *liveConn)) *liveServer {
	s := &liveServer{done: make(chan struct{})}
	upgrader := websocket.Upgrader{}
	s.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.Contains(r.URL.Path, ":generateContent") {
			body, err := io.ReadAll(r.Body)
			if err != nil {
				t.Errorf("failed to read body: %v", err)
				return
			}
			var m map[string]any
			if err := json.Unmarshal(body, &m); err != nil {
				t.Errorf("failed to decode body: %v", err)
				return
			}
			s.mu.Lock()
			s.generateContent = append(s.generateContent, m)
			s.mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"plain answer"}]},"finishReason":"STOP"}]}`)
			return
		}

		ws, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			t.Errorf("failed to upgrade: %v", err)
			return
		}
		defer func() { _ = ws.Close() }()
		c := &liveConn{t: t, ws: ws, read: make(chan map[string]any, 16)}
		go func() {
			defer close(c.read)
			for {
				_, data, err := ws.ReadMessage()
				if err != nil {
					return
				}
				var m map[string]any
				if err := json.Unmarshal(data, &m); err != nil {
					t.Errorf("failed to decode client message: %v", err)
					return
				}
				c.read <- m
			}
		}()
		defer close(s.done)
		script(c)
	}))
	t.Cleanup(s.srv.Close)
	return s
}

// wait waits for the script to finish.
func (s *liveServer) wait(t *testing.T) {
	t.Helper()
	select {
	case <-s.done:
	case <-time.After(asynctest.Timeout):
		t.Fatal("the server script did not finish")
	}
}

// client returns a client whose Live connections reach the fake.
func (s *liveServer) client(t *testing.T, options ...gemini.Option) *gemini.Client {
	t.Helper()
	return s.clientAt(t, strings.Replace(s.srv.URL, "http://", "ws://", 1), options...)
}

// httpClient returns a client whose GenerateContent requests reach the fake.
func (s *liveServer) httpClient(t *testing.T, options ...gemini.Option) *gemini.Client {
	t.Helper()
	return s.clientAt(t, s.srv.URL, options...)
}

func (s *liveServer) clientAt(t *testing.T, baseURL string, options ...gemini.Option) *gemini.Client {
	t.Helper()
	gc, err := genai.NewClient(context.Background(), &genai.ClientConfig{
		Backend:     genai.BackendVertexAI,
		Project:     "test-project",
		Location:    "test-location",
		Credentials: auth.NewCredentials(&auth.CredentialsOptions{TokenProvider: staticToken{}}),
		HTTPOptions: genai.HTTPOptions{BaseURL: baseURL + "/", APIVersion: "v1beta1"},
	})
	gt.NoError(t, err).Required()
	options = append([]gemini.Option{gemini.WithModel("gemini-live-test")}, options...)
	c := gemini.NewClientWithOptions(options...)
	gemini.SetGenAIClient(c, gc)
	return c
}

// path returns the value at the keys of a decoded JSON object.
func path(t *testing.T, v any, keys ...string) any {
	t.Helper()
	for _, k := range keys {
		m, ok := v.(map[string]any)
		if !ok {
			t.Errorf("no object at %s", k)
			return nil
		}
		v = m[k]
	}
	return v
}

// declarations returns the function declarations of the setup, by name.
func declarations(t *testing.T, setup map[string]any) map[string]map[string]any {
	t.Helper()
	out := map[string]map[string]any{}
	tools, _ := path(t, setup, "setup", "tools").([]any)
	for _, tool := range tools {
		decls, _ := tool.(map[string]any)["functionDeclarations"].([]any)
		for _, d := range decls {
			m := d.(map[string]any)
			out[m["name"].(string)] = m
		}
	}
	return out
}

// functionResponses returns the function responses of a toolResponse message.
func toolResponses(t *testing.T, msg map[string]any) []map[string]any {
	t.Helper()
	list, ok := path(t, msg, "toolResponse", "functionResponses").([]any)
	if !ok {
		t.Errorf("not a tool response: %v", msg)
		return nil
	}
	out := make([]map[string]any, 0, len(list))
	for _, r := range list {
		out = append(out, r.(map[string]any))
	}
	return out
}

// TestAsyncToolAcceptanceGemini runs the acceptance scenario on the Live API
// wire format, through the genai SDK. The model calls the slow lookup, which
// is NON_BLOCKING, keeps talking, and calls the BLOCKING analysis; the
// analysis result is sent while the lookup is still running; the lookup's
// result arrives later on its original id with WHEN_IDLE scheduling, after
// the model has completed its turn.
func TestAsyncToolAcceptanceGemini(t *testing.T) {
	for _, mode := range []gollem.ResponseMode{gollem.ResponseModeBlocking, gollem.ResponseModeStreaming} {
		t.Run(string(mode), func(t *testing.T) {
			lookup := asynctest.NewBarrierTool("lookup", map[string]any{"price": "42"})
			analyze := asynctest.NewQuickTool("analyze", map[string]any{"trend": "up"})

			srv := newLiveServer(t, func(c *liveConn) {
				setup := c.next()
				decls := declarations(t, setup)
				gt.Equal(t, decls["lookup"]["behavior"], any("NON_BLOCKING"))
				gt.Equal(t, decls["analyze"]["behavior"], any("BLOCKING"))
				gt.Equal(t, path(t, setup, "setup", "generationConfig", "responseModalities"), any([]any{"AUDIO"}))
				gt.True(t, path(t, setup, "setup", "outputAudioTranscription") != nil)
				c.send(`{"setupComplete":{}}`)

				user := c.next()
				gt.Equal(t, path(t, user, "clientContent", "turnComplete"), any(true))

				c.send(`{"toolCall":{"functionCalls":[{"id":"fc_A","name":"lookup","args":{"query":"widget"}}]}}`)
				if mode == gollem.ResponseModeStreaming {
					// The lookup starts while the model is still talking.
					gt.True(t, lookup.WaitStartedOrTimeout())
				}
				c.send(`{"serverContent":{"outputTranscription":{"text":"Checking the price. "}}}`)
				c.send(`{"toolCall":{"functionCalls":[{"id":"fc_B","name":"analyze","args":{"query":"widget"}}]}}`)

				// The BLOCKING result is sent without scheduling while the
				// lookup is still running.
				syncResults := toolResponses(t, c.next())
				gt.A(t, syncResults).Length(1)
				gt.Equal(t, syncResults[0]["id"], any("fc_B"))
				_, hasScheduling := syncResults[0]["scheduling"]
				gt.False(t, hasScheduling)
				gt.Equal(t, path(t, syncResults[0], "response", "trend"), any("up"))
				gt.False(t, lookup.Done())
				lookup.Release()
				c.send(`{"serverContent":{"outputTranscription":{"text":"The trend is up."}}}`)
				c.send(`{"usageMetadata":{"promptTokenCount":30,"responseTokenCount":12}}`)
				c.send(`{"serverContent":{"turnComplete":true}}`)

				// The NON_BLOCKING result arrives after the turn, on its
				// original id, with the configured scheduling.
				late := toolResponses(t, c.next())
				gt.A(t, late).Length(1)
				gt.Equal(t, late[0]["id"], any("fc_A"))
				gt.Equal(t, late[0]["name"], any("lookup"))
				gt.Equal(t, late[0]["scheduling"], any("WHEN_IDLE"))
				gt.Equal(t, path(t, late[0], "response", "price"), any("42"))
				c.send(`{"serverContent":{"outputTranscription":{"text":"The price is 42."}}}`)
				c.send(`{"serverContent":{"turnComplete":true}}`)
				gt.True(t, c.closed())
			})

			ctx, cancel := context.WithCancel(context.Background())
			agent := gollem.New(srv.client(t, gemini.WithLiveAPI(), gemini.WithNativeAsyncTools(true)),
				gollem.WithTools(lookup, analyze),
				gollem.WithAsyncTools("lookup"),
				gollem.WithAsyncToolMode(gollem.AsyncToolModeNative),
				gollem.WithResponseMode(mode),
			)
			resp, err := agent.Execute(ctx, gollem.Text("price and trend of widget"))
			gt.NoError(t, err)
			gt.Equal(t, resp.String(), "The price is 42.")
			gt.Equal(t, lookup.Calls(), 1)
			gt.Equal(t, analyze.Calls(), 1)

			// The connection closes with the context of the session.
			cancel()
			srv.wait(t)
		})
	}
}

func TestAsyncToolGeminiProviderCancellation(t *testing.T) {
	slow := asynctest.NewBarrierTool("slow", map[string]any{"v": "never"})
	srv := newLiveServer(t, func(c *liveConn) {
		c.next()
		c.send(`{"setupComplete":{}}`)
		c.next()
		c.send(`{"toolCall":{"functionCalls":[{"id":"fc_S","name":"slow","args":{}}]}}`)
		c.send(`{"toolCallCancellation":{"ids":["fc_S"]}}`)
		c.send(`{"serverContent":{"outputTranscription":{"text":"Never mind."}}}`)
		c.send(`{"serverContent":{"turnComplete":true}}`)
		// No result is sent for the cancelled call.
		gt.True(t, c.closed())
	})

	ctx, cancel := context.WithCancel(context.Background())
	agent := gollem.New(srv.client(t, gemini.WithLiveAPI(), gemini.WithNativeAsyncTools(true)),
		gollem.WithTools(slow),
		gollem.WithAsyncTools("slow"),
	)
	resp, err := agent.Execute(ctx, gollem.Text("go"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "Never mind.")
	gt.False(t, slow.Done())
	cancel()
	srv.wait(t)
}

func TestLiveSessionSilentScheduling(t *testing.T) {
	srv := newLiveServer(t, func(c *liveConn) {
		c.next()
		c.send(`{"setupComplete":{}}`)
		c.next()
		c.send(`{"toolCall":{"functionCalls":[{"id":"fc_A","name":"lookup","args":{}}]}}`)
		c.send(`{"serverContent":{"outputTranscription":{"text":"Started."}}}`)
		c.send(`{"serverContent":{"turnComplete":true}}`)
		late := toolResponses(t, c.next())
		gt.Equal(t, late[0]["scheduling"], any("SILENT"))
		gt.True(t, c.closed())
	})

	client := srv.client(t,
		gemini.WithLiveAPI(),
		gemini.WithNativeAsyncTools(true),
		gemini.WithFunctionResponseScheduling(genai.FunctionResponseSchedulingSilent),
	)
	s, err := client.NewSession(context.Background(),
		gollem.WithSessionTools(asynctest.NewQuickTool("lookup", nil)),
		gollem.WithSessionAsyncTools("lookup"))
	gt.NoError(t, err).Required()
	live := s.(*gemini.LiveSession)
	t.Cleanup(func() { gt.NoError(t, live.Close()) })

	resp, err := s.Generate(context.Background(), []gollem.Input{gollem.Text("go")})
	gt.NoError(t, err).Required()
	gt.Equal(t, resp.FunctionCalls[0].ID, "fc_A")
	gt.True(t, live.IsAsyncToolCall(resp.FunctionCalls[0]))
	gt.False(t, live.AsyncToolNeedsRunningResult())

	// The model does not respond to a SILENT result, so Generate returns
	// without waiting for a turn.
	resp, err = s.Generate(context.Background(), []gollem.Input{
		gollem.FunctionResponse{ID: "fc_A", Name: "lookup", Data: map[string]any{"price": "42"}},
	})
	gt.NoError(t, err)
	gt.A(t, resp.Texts).Length(0)
	gt.NoError(t, live.Close())
	srv.wait(t)
}

func TestLiveSessionRestoredHistoryAndUnsupported(t *testing.T) {
	srv := newLiveServer(t, func(c *liveConn) {
		c.next()
		c.send(`{"setupComplete":{}}`)
		// The restored history is sent as context without a turn: the
		// SDK omits turnComplete false, which is the wire default.
		restored := c.next()
		gt.True(t, path(t, restored, "clientContent", "turnComplete") != any(true))
		turns := path(t, restored, "clientContent", "turns").([]any)
		gt.A(t, turns).Length(2)
		gt.True(t, c.closed())
	})

	user, err := gollem.NewTextContent("hello")
	gt.NoError(t, err)
	model, err := gollem.NewTextContent("hi")
	gt.NoError(t, err)
	history := &gollem.History{Version: gollem.HistoryVersion, Messages: []gollem.Message{
		{Role: gollem.RoleUser, Contents: []gollem.MessageContent{user}},
		{Role: gollem.RoleAssistant, Contents: []gollem.MessageContent{model}},
	}}

	s, err := srv.client(t, gemini.WithLiveAPI()).NewSession(context.Background(), gollem.WithSessionHistory(history))
	gt.NoError(t, err).Required()
	live := s.(*gemini.LiveSession)

	_, err = s.CountToken(context.Background(), gollem.Text("x"))
	gt.True(t, errors.Is(err, gollem.ErrUnsupportedOperation))
	_, err = s.Generate(context.Background(), []gollem.Input{gollem.Text("x")}, gollem.WithMaxTokens(10))
	gt.True(t, errors.Is(err, gollem.ErrUnsupportedOperation))

	h, err := s.History()
	gt.NoError(t, err)
	gt.A(t, h.Messages).Length(2)

	gt.NoError(t, live.Close())
	srv.wait(t)

	// A Live session does not support JSON output.
	_, err = srv.client(t, gemini.WithLiveAPI()).NewSession(context.Background(), gollem.WithSessionContentType(gollem.ContentTypeJSON))
	gt.True(t, errors.Is(err, gollem.ErrUnsupportedOperation))
}

func TestAsyncToolGeminiGenerateContentHasNoLiveFields(t *testing.T) {
	srv := newLiveServer(t, func(c *liveConn) {
		t.Errorf("a GenerateContent client opened a Live connection")
	})
	client := srv.httpClient(t, gemini.WithNativeAsyncTools(true))

	// Without WithLiveAPI there is no native support, so the agent emulates.
	native, err := client.NativeAsyncTools(context.Background())
	gt.NoError(t, err)
	gt.False(t, native)

	agent := gollem.New(client,
		gollem.WithTools(asynctest.NewQuickTool("lookup", nil)),
		gollem.WithAsyncTools("lookup"),
	)
	resp, err := agent.Execute(context.Background(), gollem.Text("go"))
	gt.NoError(t, err)
	gt.Equal(t, resp.String(), "plain answer")

	srv.mu.Lock()
	defer srv.mu.Unlock()
	gt.A(t, srv.generateContent).Length(1)
	body, err := json.Marshal(srv.generateContent[0])
	gt.NoError(t, err)
	gt.False(t, strings.Contains(string(body), "behavior"))
	gt.False(t, strings.Contains(string(body), "scheduling"))
	gt.False(t, strings.Contains(string(body), "NON_BLOCKING"))
	// The emulated task tools are declared instead.
	gt.True(t, strings.Contains(string(body), "wait_for_tasks"))
}

// TestAsyncToolGeminiRealAPI runs the acceptance scenario against the real
// Live API on Vertex AI. It runs only when TEST_GCP_PROJECT_ID,
// TEST_GCP_LOCATION and TEST_GEMINI_LIVE_MODEL (a Live model with
// asynchronous function calling) are set.
func TestAsyncToolGeminiRealAPI(t *testing.T) {
	projectID, ok := os.LookupEnv("TEST_GCP_PROJECT_ID")
	if !ok {
		t.Skip("TEST_GCP_PROJECT_ID is not set")
	}
	location, ok := os.LookupEnv("TEST_GCP_LOCATION")
	if !ok {
		t.Skip("TEST_GCP_LOCATION is not set")
	}
	model, ok := os.LookupEnv("TEST_GEMINI_LIVE_MODEL")
	if !ok {
		t.Skip("TEST_GEMINI_LIVE_MODEL is not set")
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	client, err := gemini.New(ctx, projectID, location,
		gemini.WithModel(model), gemini.WithLiveAPI(), gemini.WithNativeAsyncTools(true))
	gt.NoError(t, err).Required()
	asynctest.RunRealAPIScenario(t, client)
}
