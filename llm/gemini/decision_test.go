package gemini_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"

	"cloud.google.com/go/auth"
	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/gemini"
	"github.com/m-mizutani/gt"
	"google.golang.org/genai"
)

type decisionRequest struct {
	method string
	path   string
	body   map[string]any
	calls  int
}

// newDecisionServer starts a server that records the request and answers with
// status and respBody.
func newDecisionServer(t *testing.T, status int, respBody string) (*httptest.Server, *decisionRequest) {
	t.Helper()
	got := &decisionRequest{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got.calls++
		got.method = r.Method
		got.path = r.URL.EscapedPath()
		gt.NoError(t, json.NewDecoder(r.Body).Decode(&got.body))
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(respBody))
	}))
	t.Cleanup(srv.Close)
	return srv, got
}

func newDecisionClient(t *testing.T, srv *httptest.Server, options ...gemini.Option) *gemini.Client {
	t.Helper()
	client, err := gemini.NewWithClientConfig(context.Background(), &genai.ClientConfig{
		Project:     "test-project",
		Location:    "us-central1",
		Backend:     genai.BackendVertexAI,
		Credentials: auth.NewCredentials(&auth.CredentialsOptions{TokenProvider: staticTokenProvider{}}),
		HTTPOptions: genai.HTTPOptions{BaseURL: srv.URL},
	}, options...)
	gt.NoError(t, err).Required()
	return client
}

func TestDecide(t *testing.T) {
	const respBody = `{
		"answers": {
			"is_spam": {"type": "noul", "noul": 0.9, "confidence": 0.9},
			"intent": {"type": "choice", "choice": "billing", "confidence": 0.7,
				"probabilities": {"billing": 0.7, "support": 0.3}},
			"quality": {"type": "score", "score": 1.4, "confidence": 0.6,
				"probabilities": {"0": 0.1, "1": 0.4, "2": 0.5},
				"legend": {"0": "bad", "1": "fair", "2": "good"}}
		},
		"usage": {"total_input_tokens": 120, "total_cached_tokens": 20}
	}`

	t.Run("request and answers", func(t *testing.T) {
		srv, got := newDecisionServer(t, http.StatusOK, respBody)
		client := newDecisionClient(t, srv)

		png := []byte{0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0}
		img, err := gollem.NewImage(png)
		gt.NoError(t, err).Required()
		pdf, err := gollem.NewPDF([]byte("%PDF-1.4 test"))
		gt.NoError(t, err).Required()

		res, err := client.Decide(context.Background(),
			[]gollem.Input{gollem.Text("Buy now!"), img, pdf},
			map[string]gollem.DecisionQuestion{
				"is_spam": gollem.NoulQuestion{
					Instructions:    "Is this message spam?",
					TrueDescription: "spam",
				},
				"intent": gollem.ChoiceQuestion{
					Instructions: "What is the intent?",
					Criteria:     map[string]string{"billing": "about payment", "support": ""},
				},
				"quality": gollem.ScoreQuestion{
					Instructions: "Rate the quality.",
					Criteria:     []string{"bad", "fair", "good"},
				},
			})
		gt.NoError(t, err).Required()

		gt.Equal(t, http.MethodPost, got.method)
		gt.Equal(t, "/v1beta1/projects/test-project/locations/us-central1/decisions", got.path)
		gt.Equal(t, gemini.DefaultDecisionModel, got.body["model"])

		input := got.body["input"].([]any)
		gt.A(t, input).Length(3).Required()
		gt.Equal(t, map[string]any{"type": "text", "text": "Buy now!"}, input[0].(map[string]any))
		gt.Equal(t, "image", input[1].(map[string]any)["type"])
		gt.Equal(t, "image/png", input[1].(map[string]any)["mime_type"])
		gt.Equal(t, any(img.Base64()), input[1].(map[string]any)["data"])
		gt.Equal(t, "document", input[2].(map[string]any)["type"])
		gt.Equal(t, "application/pdf", input[2].(map[string]any)["mime_type"])
		gt.Equal(t, any(pdf.Base64()), input[2].(map[string]any)["data"])

		questions := got.body["questions"].(map[string]any)
		gt.Equal(t, map[string]any{
			"type":         "noul",
			"instructions": "Is this message spam?",
			"criteria":     map[string]any{"true_description": "spam"},
		}, questions["is_spam"].(map[string]any))
		gt.Equal(t, map[string]any{
			"type":         "choice",
			"instructions": "What is the intent?",
			"criteria":     map[string]any{"billing": "about payment", "support": ""},
		}, questions["intent"].(map[string]any))
		gt.Equal(t, map[string]any{
			"type":         "score",
			"instructions": "Rate the quality.",
			"criteria":     []any{"bad", "fair", "good"},
		}, questions["quality"].(map[string]any))

		gt.Equal(t, 120, res.InputToken)
		gt.Equal(t, 20, res.CacheReadInputToken)
		gt.Nil(t, res.Refusal)
		gt.Equal(t, 3, len(res.Answers))

		noul, ok := res.Answers["is_spam"].(*gollem.NoulAnswer)
		gt.True(t, ok).Required()
		gt.Equal(t, gollem.NoulAnswer{Noul: 0.9, Confidence: 0.9}, *noul)

		choice, ok := res.Answers["intent"].(*gollem.ChoiceAnswer)
		gt.True(t, ok).Required()
		gt.Equal(t, gollem.ChoiceAnswer{
			Choice:        "billing",
			Probabilities: map[string]float64{"billing": 0.7, "support": 0.3},
			Confidence:    0.7,
		}, *choice)

		score, ok := res.Answers["quality"].(*gollem.ScoreAnswer)
		gt.True(t, ok).Required()
		gt.Equal(t, gollem.ScoreAnswer{
			Score:         1.4,
			Probabilities: map[int]float64{0: 0.1, 1: 0.4, 2: 0.5},
			Legend:        map[int]string{0: "bad", 1: "fair", 2: "good"},
			Confidence:    0.6,
		}, *score)
	})

	t.Run("noul question without descriptions sends no criteria", func(t *testing.T) {
		srv, got := newDecisionServer(t, http.StatusOK, `{"answers":{"q":{"type":"noul","noul":0.2,"confidence":0.8}}}`)
		client := newDecisionClient(t, srv, gemini.WithDecisionModel("custom-decision-model"))

		_, err := client.Decide(context.Background(),
			[]gollem.Input{gollem.Text("hello")},
			map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{Instructions: "Is it a greeting?"}})
		gt.NoError(t, err).Required()
		gt.Equal(t, "custom-decision-model", got.body["model"])
		gt.Equal(t, map[string]any{"type": "noul", "instructions": "Is it a greeting?"},
			got.body["questions"].(map[string]any)["q"].(map[string]any))
	})

	t.Run("blocked input is reported as Refusal", func(t *testing.T) {
		srv, _ := newDecisionServer(t, http.StatusOK,
			`{"prompt_feedback":{"block_reason":"safety","block_reason_message":"blocked by safety"},"usage":{"total_input_tokens":5}}`)
		client := newDecisionClient(t, srv)

		res, err := client.Decide(context.Background(),
			[]gollem.Input{gollem.Text("hello")},
			map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{Instructions: "Is it a greeting?"}})
		gt.NoError(t, err).Required()
		gt.Equal(t, &gollem.Refusal{Reason: "safety", Explanation: "blocked by safety"}, res.Refusal)
		gt.Equal(t, 0, len(res.Answers))
		gt.Equal(t, 5, res.InputToken)
	})

	t.Run("API error is returned without retry", func(t *testing.T) {
		srv, got := newDecisionServer(t, http.StatusServiceUnavailable, `{"error":{"code":503,"message":"unavailable"}}`)
		client := newDecisionClient(t, srv)

		_, err := client.Decide(context.Background(),
			[]gollem.Input{gollem.Text("hello")},
			map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{Instructions: "Is it a greeting?"}})
		gt.Error(t, err)
		gt.Equal(t, 1, got.calls)
	})

	t.Run("invalid level index in a score answer is an error", func(t *testing.T) {
		srv, _ := newDecisionServer(t, http.StatusOK,
			`{"answers":{"q":{"type":"score","score":1,"confidence":1,"probabilities":{"x":1},"legend":{}}}}`)
		client := newDecisionClient(t, srv)

		_, err := client.Decide(context.Background(),
			[]gollem.Input{gollem.Text("hello")},
			map[string]gollem.DecisionQuestion{"q": gollem.ScoreQuestion{Instructions: "Rate it.", Criteria: []string{"a", "b"}}})
		gt.Error(t, err)
	})

	t.Run("unknown answer type is an error", func(t *testing.T) {
		srv, _ := newDecisionServer(t, http.StatusOK, `{"answers":{"q":{"type":"future","value":1}}}`)
		client := newDecisionClient(t, srv)

		_, err := client.Decide(context.Background(),
			[]gollem.Input{gollem.Text("hello")},
			map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{Instructions: "Is it a greeting?"}})
		gt.Error(t, err)
	})
}

func TestDecideInvalidParameter(t *testing.T) {
	type testCase struct {
		input     []gollem.Input
		questions map[string]gollem.DecisionQuestion
	}
	validInput := []gollem.Input{gollem.Text("hello")}
	validQuestions := map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{Instructions: "Is it a greeting?"}}

	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			srv, got := newDecisionServer(t, http.StatusOK, `{}`)
			client := newDecisionClient(t, srv)

			_, err := client.Decide(context.Background(), tc.input, tc.questions)
			gt.True(t, errors.Is(err, gollem.ErrInvalidParameter))
			gt.Equal(t, 0, got.calls)
		}
	}

	t.Run("empty input", runTest(testCase{input: nil, questions: validQuestions}))
	t.Run("unsupported input type", runTest(testCase{
		input:     []gollem.Input{gollem.FunctionResponse{Name: "f"}},
		questions: validQuestions,
	}))
	t.Run("no question", runTest(testCase{input: validInput, questions: nil}))
	t.Run("nil question", runTest(testCase{
		input:     validInput,
		questions: map[string]gollem.DecisionQuestion{"q": nil},
	}))
	t.Run("noul question without instructions", runTest(testCase{
		input:     validInput,
		questions: map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{}},
	}))
	t.Run("choice question without instructions", runTest(testCase{
		input:     validInput,
		questions: map[string]gollem.DecisionQuestion{"q": gollem.ChoiceQuestion{Criteria: map[string]string{"a": "", "b": ""}}},
	}))
	t.Run("score question without instructions", runTest(testCase{
		input:     validInput,
		questions: map[string]gollem.DecisionQuestion{"q": gollem.ScoreQuestion{Criteria: []string{"a", "b"}}},
	}))
}

func TestDecideLive(t *testing.T) {
	projectID, ok := os.LookupEnv("TEST_GCP_PROJECT_ID")
	if !ok {
		t.Skip("TEST_GCP_PROJECT_ID is not set")
	}
	location, ok := os.LookupEnv("TEST_GCP_LOCATION")
	if !ok {
		t.Skip("TEST_GCP_LOCATION is not set")
	}
	ctx := context.Background()
	client, err := gemini.New(ctx, projectID, location)
	gt.NoError(t, err).Required()

	res, err := client.Decide(ctx,
		[]gollem.Input{gollem.Text("My card was charged twice for the same order. Please refund one of them.")},
		map[string]gollem.DecisionQuestion{
			"is_complaint": gollem.NoulQuestion{Instructions: "Is the customer complaining?"},
			"intent": gollem.ChoiceQuestion{
				Instructions: "Which team should handle this message?",
				Criteria:     map[string]string{"billing": "payments and refunds", "shipping": "delivery issues"},
			},
			"urgency": gollem.ScoreQuestion{
				Instructions: "How urgent is this message?",
				Criteria:     []string{"not urgent", "somewhat urgent", "very urgent"},
			},
		})
	gt.NoError(t, err).Required()
	gt.Equal(t, 3, len(res.Answers))
	choice, ok := res.Answers["intent"].(*gollem.ChoiceAnswer)
	gt.True(t, ok).Required()
	gt.Equal(t, "billing", choice.Choice)
	for id, a := range res.Answers {
		t.Logf("answer %s: %#v", id, a)
	}
	t.Logf("usage: input=%d cache_read=%d cache_creation=%d", res.InputToken, res.CacheReadInputToken, res.CacheCreationInputToken)
}
