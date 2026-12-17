package openai_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/openai"
	"github.com/m-mizutani/gt"
)

type decisionRequest struct {
	method string
	path   string
	auth   string
	body   map[string]any
	calls  int
}

// newDecisionClient starts a server that records the request and answers with
// status and respBody, and returns a client pointed at it.
func newDecisionClient(t *testing.T, status int, respBody string, options ...openai.Option) (*openai.Client, *decisionRequest) {
	t.Helper()
	got := &decisionRequest{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got.calls++
		got.method = r.Method
		got.path = r.URL.Path
		got.auth = r.Header.Get("Authorization")
		gt.NoError(t, json.NewDecoder(r.Body).Decode(&got.body))
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write([]byte(respBody))
	}))
	t.Cleanup(srv.Close)

	client, err := openai.New(context.Background(), "test-key", append([]openai.Option{openai.WithBaseURL(srv.URL + "/v1")}, options...)...)
	gt.NoError(t, err).Required()
	return client, got
}

func TestDecide(t *testing.T) {
	const respBody = `{
		"answers": [
			{"type": "choice", "name": "intent", "choice": "billing", "confidence": 0.7,
				"probabilities": [{"value": "billing", "probability": 0.7}, {"value": "support", "probability": 0.3}]},
			{"type": "predicate", "name": "is_spam", "probability": 0.2},
			{"type": "score", "name": "quality", "score": 1.4, "confidence": 0.6,
				"probabilities": [
					{"value": 0, "label": "bad", "probability": 0.1},
					{"value": 1, "label": "fair", "probability": 0.4},
					{"value": 2, "label": "good", "probability": 0.5}]},
			{"type": "refusal", "name": "refused"}
		],
		"model": "gpt-6-luna",
		"usage": {"input_tokens": 1200, "input_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 100},
			"output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 1200}
	}`

	t.Run("request and answers", func(t *testing.T) {
		client, got := newDecisionClient(t, http.StatusOK, respBody)

		png := []byte{0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0}
		img, err := gollem.NewImage(png)
		gt.NoError(t, err).Required()

		res, err := client.Decide(context.Background(),
			[]gollem.Input{gollem.Text("Buy now!"), img},
			map[string]gollem.DecisionQuestion{
				"is_spam": gollem.NoulQuestion{Instructions: "Is this message spam?"},
				"intent": gollem.ChoiceQuestion{
					Instructions: "What is the intent?",
					Criteria:     map[string]string{"support": "", "billing": "about payment"},
				},
				"quality": gollem.ScoreQuestion{
					Instructions: "Rate the quality.",
					Criteria:     []string{"bad", "fair", "good"},
				},
				"refused": gollem.NoulQuestion{Instructions: "Something refused."},
			})
		gt.NoError(t, err).Required()

		gt.Equal(t, http.MethodPost, got.method)
		gt.Equal(t, "/v1/decisions", got.path)
		gt.Equal(t, "Bearer test-key", got.auth)
		gt.Equal(t, any(openai.DefaultDecisionModel), got.body["model"])

		input := got.body["input"].([]any)
		gt.A(t, input).Length(1).Required()
		msg := input[0].(map[string]any)
		gt.Equal(t, any("user"), msg["role"])
		gt.Equal(t, []any{
			map[string]any{"type": "input_text", "text": "Buy now!"},
			map[string]any{"type": "input_image", "image_url": "data:image/png;base64," + img.Base64()},
		}, msg["content"].([]any))

		// Questions are sorted by ID, and choices by value.
		gt.Equal(t, []any{
			map[string]any{
				"type": "choice", "name": "intent", "instructions": "What is the intent?",
				"choices": []any{
					map[string]any{"value": "billing", "description": "about payment"},
					map[string]any{"value": "support"},
				},
			},
			map[string]any{"type": "predicate", "name": "is_spam", "instructions": "Is this message spam?"},
			map[string]any{
				"type": "score", "name": "quality", "instructions": "Rate the quality.",
				"levels": []any{
					map[string]any{"label": "bad"},
					map[string]any{"label": "fair"},
					map[string]any{"label": "good"},
				},
			},
			map[string]any{"type": "predicate", "name": "refused", "instructions": "Something refused."},
		}, got.body["questions"].([]any))

		gt.Equal(t, 1200, res.InputToken)
		gt.Equal(t, 1000, res.CacheReadInputToken)
		gt.Equal(t, 100, res.CacheCreationInputToken)
		gt.Nil(t, res.Refusal)
		gt.Equal(t, 4, len(res.Answers))

		noul, ok := res.Answers["is_spam"].(*gollem.NoulAnswer)
		gt.True(t, ok).Required()
		gt.Equal(t, gollem.NoulAnswer{Noul: 0.2, Confidence: 0.8}, *noul)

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

		_, ok = res.Answers["refused"].(*gollem.RefusalAnswer)
		gt.True(t, ok)
	})

	t.Run("WithDecisionModel changes the model", func(t *testing.T) {
		client, got := newDecisionClient(t, http.StatusOK, `{"answers":[{"type":"predicate","name":"q","probability":0.5}]}`,
			openai.WithDecisionModel("custom-decision-model"))
		_, err := client.Decide(context.Background(),
			[]gollem.Input{gollem.Text("hello")},
			map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{Instructions: "Is it a greeting?"}})
		gt.NoError(t, err).Required()
		gt.Equal(t, any("custom-decision-model"), got.body["model"])
	})

	t.Run("API error is returned without retry", func(t *testing.T) {
		client, got := newDecisionClient(t, http.StatusBadRequest,
			`{"error":{"message":"invalid question","type":"invalid_request_error","code":null}}`)
		_, err := client.Decide(context.Background(),
			[]gollem.Input{gollem.Text("hello")},
			map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{Instructions: "Is it a greeting?"}})
		gt.Error(t, err)
		gt.Equal(t, 1, got.calls)
	})

	t.Run("answer with an unknown name is an error", func(t *testing.T) {
		client, _ := newDecisionClient(t, http.StatusOK, `{"answers":[{"type":"predicate","name":"other","probability":0.5}]}`)
		_, err := client.Decide(context.Background(),
			[]gollem.Input{gollem.Text("hello")},
			map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{Instructions: "Is it a greeting?"}})
		gt.Error(t, err)
	})

	t.Run("unknown answer type is an error", func(t *testing.T) {
		client, _ := newDecisionClient(t, http.StatusOK, `{"answers":[{"type":"future","name":"q"}]}`)
		_, err := client.Decide(context.Background(),
			[]gollem.Input{gollem.Text("hello")},
			map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{Instructions: "Is it a greeting?"}})
		gt.Error(t, err)
	})
}

func TestDecideInvalidInput(t *testing.T) {
	type testCase struct {
		input     []gollem.Input
		questions map[string]gollem.DecisionQuestion
		expected  error
	}
	validInput := []gollem.Input{gollem.Text("hello")}
	validQuestions := map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{Instructions: "Is it a greeting?"}}

	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			client, got := newDecisionClient(t, http.StatusOK, `{}`)
			_, err := client.Decide(context.Background(), tc.input, tc.questions)
			gt.True(t, errors.Is(err, tc.expected))
			gt.Equal(t, 0, got.calls)
		}
	}

	pdf, err := gollem.NewPDF([]byte("%PDF-1.4 test"))
	gt.NoError(t, err).Required()

	t.Run("empty input", runTest(testCase{questions: validQuestions, expected: gollem.ErrInvalidParameter}))
	t.Run("unsupported input type", runTest(testCase{
		input:     []gollem.Input{gollem.FunctionResponse{Name: "f"}},
		questions: validQuestions,
		expected:  gollem.ErrInvalidParameter,
	}))
	t.Run("PDF input", runTest(testCase{
		input:     []gollem.Input{pdf},
		questions: validQuestions,
		expected:  gollem.ErrUnsupportedOperation,
	}))
	t.Run("no question", runTest(testCase{input: validInput, expected: gollem.ErrInvalidParameter}))
	t.Run("nil question", runTest(testCase{
		input:     validInput,
		questions: map[string]gollem.DecisionQuestion{"q": nil},
		expected:  gollem.ErrInvalidParameter,
	}))
	t.Run("question without instructions", runTest(testCase{
		input:     validInput,
		questions: map[string]gollem.DecisionQuestion{"q": gollem.ScoreQuestion{Criteria: []string{"a", "b"}}},
		expected:  gollem.ErrInvalidParameter,
	}))
	t.Run("noul question with a description", runTest(testCase{
		input:     validInput,
		questions: map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{Instructions: "Is it?", TrueDescription: "yes"}},
		expected:  gollem.ErrUnsupportedOperation,
	}))
}

func TestDecideLive(t *testing.T) {
	apiKey, ok := os.LookupEnv("OPENAI_API_KEY")
	if !ok {
		t.Skip("OPENAI_API_KEY is not set")
	}
	ctx := context.Background()
	client, err := openai.New(ctx, apiKey)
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
