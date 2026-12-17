package openai

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"sort"
	"strings"

	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/goerr/v2"
)

// DefaultDecisionModel is the model Decide uses when no WithDecisionModel
// option is given.
//
// Experimental: Decide may change in a breaking way in a future release.
const DefaultDecisionModel = "gpt-6-luna"

// defaultAPIBaseURL is the base URL of the OpenAI API, used by Decide when no
// WithBaseURL option is given.
const defaultAPIBaseURL = "https://api.openai.com/v1"

// maxDecisionResponseSize limits the size of a decision response body read
// into memory.
const maxDecisionResponseSize = 32 * 1024 * 1024

// Decision API request types.
type decisionRequest struct {
	Model     string             `json:"model"`
	Input     []decisionMessage  `json:"input"`
	Questions []decisionQuestion `json:"questions"`
}

type decisionMessage struct {
	Role    string                `json:"role"`
	Content []decisionContentPart `json:"content"`
}

type decisionContentPart struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	ImageURL string `json:"image_url,omitempty"`
}

type decisionQuestion struct {
	Type         string           `json:"type"`
	Name         string           `json:"name"`
	Instructions string           `json:"instructions"`
	Choices      []decisionChoice `json:"choices,omitempty"`
	Levels       []decisionLevel  `json:"levels,omitempty"`
}

type decisionChoice struct {
	Value       string `json:"value"`
	Description string `json:"description,omitempty"`
}

type decisionLevel struct {
	Label string `json:"label"`
}

// Decision API response types.
type decisionResponse struct {
	Answers []decisionAnswer `json:"answers"`
	Usage   struct {
		InputTokens        int `json:"input_tokens"`
		InputTokensDetails struct {
			CachedTokens     int `json:"cached_tokens"`
			CacheWriteTokens int `json:"cache_write_tokens"`
		} `json:"input_tokens_details"`
	} `json:"usage"`
}

type decisionAnswer struct {
	Type          string                `json:"type"`
	Name          string                `json:"name"`
	Probability   float64               `json:"probability"`
	Choice        json.RawMessage       `json:"choice"`
	Score         float64               `json:"score"`
	Confidence    float64               `json:"confidence"`
	Probabilities []decisionProbability `json:"probabilities"`
}

type decisionProbability struct {
	Value       json.RawMessage `json:"value"`
	Label       string          `json:"label"`
	Probability float64         `json:"probability"`
}

type decisionErrorResponse struct {
	Error struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Code    any    `json:"code"`
	} `json:"error"`
}

// Decide evaluates questions against input with the OpenAI Decisions API
// (POST /decisions on the client's base URL, https://api.openai.com/v1 by
// default) and the model set with WithDecisionModel (DefaultDecisionModel by
// default). It sends one request with the client's API key and does not
// retry. go-openai has no Decisions API, so the request is sent with
// net/http.
//
// input is sent as one user message. It accepts gollem.Text (input_text) and
// gollem.Image (input_image with a base64 data URL). gollem.PDF returns
// gollem.ErrUnsupportedOperation, because the API accepts no files. Another
// input type, an empty input, no question, a nil question or a question with
// empty Instructions returns gollem.ErrInvalidParameter before sending.
//
// Questions are sent in the order of their IDs, each with the ID as name:
// gollem.NoulQuestion as predicate, gollem.ChoiceQuestion as choice (the
// option IDs as values, sorted) and gollem.ScoreQuestion as score (each
// criterion as the label of a level). TrueDescription and FalseDescription
// of gollem.NoulQuestion return gollem.ErrUnsupportedOperation, because the
// predicate question has no field for them. An answer of type refusal
// becomes *gollem.RefusalAnswer. DecisionResult.Refusal is never set.
//
// The client's generation parameters and system prompt are not used, because
// the Decisions API accepts none of them.
//
// Experimental: Decide may change in a breaking way in a future release.
func (c *Client) Decide(ctx context.Context, input []gollem.Input, questions map[string]gollem.DecisionQuestion) (*gollem.DecisionResult, error) {
	baseURL := c.baseURL
	if baseURL == "" {
		baseURL = defaultAPIBaseURL
	}
	return decide(ctx, http.DefaultClient, baseURL, c.apiKey, c.decisionModel, input, questions)
}

// decide is the body of Client.Decide.
func decide(ctx context.Context, httpClient *http.Client, baseURL, apiKey, model string, input []gollem.Input, questions map[string]gollem.DecisionQuestion) (*gollem.DecisionResult, error) {
	req, err := buildDecisionRequest(model, input, questions)
	if err != nil {
		return nil, err
	}
	body, err := json.Marshal(req)
	if err != nil {
		return nil, goerr.Wrap(err, "failed to marshal decision request")
	}

	endpoint := strings.TrimRight(baseURL, "/") + "/decisions"
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, goerr.Wrap(err, "failed to create decision request", goerr.V("endpoint", endpoint))
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "application/json")
	if apiKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+apiKey)
	}

	resp, err := httpClient.Do(httpReq)
	if err != nil {
		return nil, goerr.Wrap(err, "failed to call decision", goerr.V("endpoint", endpoint))
	}
	defer func() {
		// The body has been read or the error has been returned; a close
		// error cannot change the result.
		_ = resp.Body.Close()
	}()

	respBody, err := io.ReadAll(io.LimitReader(resp.Body, maxDecisionResponseSize))
	if err != nil {
		return nil, goerr.Wrap(err, "failed to read decision response", goerr.V("status", resp.StatusCode))
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		opts := []goerr.Option{goerr.V("status", resp.StatusCode), goerr.V("model", model)}
		var errResp decisionErrorResponse
		if jsonErr := json.Unmarshal(respBody, &errResp); jsonErr == nil && errResp.Error.Message != "" {
			opts = append(opts,
				goerr.V("message", errResp.Error.Message),
				goerr.V("type", errResp.Error.Type),
				goerr.V("code", errResp.Error.Code))
		} else {
			opts = append(opts, goerr.V("body", string(respBody)))
		}
		return nil, goerr.New("decision request failed", opts...)
	}

	var decoded decisionResponse
	if err := json.Unmarshal(respBody, &decoded); err != nil {
		return nil, goerr.Wrap(err, "failed to decode decision response", goerr.V("status", resp.StatusCode))
	}
	return toDecisionResult(&decoded, questions)
}

// buildDecisionRequest converts gollem inputs and questions to a decision
// request.
func buildDecisionRequest(model string, input []gollem.Input, questions map[string]gollem.DecisionQuestion) (*decisionRequest, error) {
	if len(input) == 0 {
		return nil, goerr.Wrap(gollem.ErrInvalidParameter, "decision input is empty")
	}
	parts := make([]decisionContentPart, 0, len(input))
	for i, in := range input {
		switch v := in.(type) {
		case gollem.Text:
			parts = append(parts, decisionContentPart{Type: "input_text", Text: string(v)})
		case gollem.Image:
			parts = append(parts, decisionContentPart{
				Type:     "input_image",
				ImageURL: "data:" + v.MimeType() + ";base64," + v.Base64(),
			})
		case gollem.PDF:
			return nil, goerr.Wrap(gollem.ErrUnsupportedOperation, "OpenAI Decisions API does not accept PDF input", goerr.V("index", i))
		default:
			return nil, goerr.Wrap(gollem.ErrInvalidParameter, "unsupported decision input type",
				goerr.V("index", i), goerr.V("type", in.String()))
		}
	}

	if len(questions) == 0 {
		return nil, goerr.Wrap(gollem.ErrInvalidParameter, "decision questions are empty")
	}
	ids := make([]string, 0, len(questions))
	for id := range questions {
		ids = append(ids, id)
	}
	sort.Strings(ids)

	qs := make([]decisionQuestion, 0, len(ids))
	for _, id := range ids {
		q, err := toDecisionQuestion(id, questions[id])
		if err != nil {
			return nil, err
		}
		qs = append(qs, q)
	}

	return &decisionRequest{
		Model:     model,
		Input:     []decisionMessage{{Role: "user", Content: parts}},
		Questions: qs,
	}, nil
}

// toDecisionQuestion converts one gollem question.
func toDecisionQuestion(id string, q gollem.DecisionQuestion) (decisionQuestion, error) {
	switch v := q.(type) {
	case gollem.NoulQuestion:
		if v.Instructions == "" {
			return decisionQuestion{}, goerr.Wrap(gollem.ErrInvalidParameter, "decision question has no instructions", goerr.V("id", id))
		}
		if v.TrueDescription != "" || v.FalseDescription != "" {
			return decisionQuestion{}, goerr.Wrap(gollem.ErrUnsupportedOperation,
				"OpenAI predicate question has no true or false description", goerr.V("id", id))
		}
		return decisionQuestion{Type: "predicate", Name: id, Instructions: v.Instructions}, nil

	case gollem.ChoiceQuestion:
		if v.Instructions == "" {
			return decisionQuestion{}, goerr.Wrap(gollem.ErrInvalidParameter, "decision question has no instructions", goerr.V("id", id))
		}
		values := make([]string, 0, len(v.Criteria))
		for value := range v.Criteria {
			values = append(values, value)
		}
		sort.Strings(values)
		choices := make([]decisionChoice, 0, len(values))
		for _, value := range values {
			choices = append(choices, decisionChoice{Value: value, Description: v.Criteria[value]})
		}
		return decisionQuestion{Type: "choice", Name: id, Instructions: v.Instructions, Choices: choices}, nil

	case gollem.ScoreQuestion:
		if v.Instructions == "" {
			return decisionQuestion{}, goerr.Wrap(gollem.ErrInvalidParameter, "decision question has no instructions", goerr.V("id", id))
		}
		levels := make([]decisionLevel, 0, len(v.Criteria))
		for _, label := range v.Criteria {
			levels = append(levels, decisionLevel{Label: label})
		}
		return decisionQuestion{Type: "score", Name: id, Instructions: v.Instructions, Levels: levels}, nil

	default:
		return decisionQuestion{}, goerr.Wrap(gollem.ErrInvalidParameter, "unsupported decision question type", goerr.V("id", id))
	}
}

// toDecisionResult converts a decision response to a gollem result.
func toDecisionResult(resp *decisionResponse, questions map[string]gollem.DecisionQuestion) (*gollem.DecisionResult, error) {
	result := &gollem.DecisionResult{
		InputToken:              resp.Usage.InputTokens,
		CacheCreationInputToken: resp.Usage.InputTokensDetails.CacheWriteTokens,
		CacheReadInputToken:     resp.Usage.InputTokensDetails.CachedTokens,
	}
	if len(resp.Answers) > 0 {
		result.Answers = make(map[string]gollem.DecisionAnswer, len(resp.Answers))
	}
	for _, a := range resp.Answers {
		if _, ok := questions[a.Name]; !ok {
			return nil, goerr.New("decision answer has an unknown name", goerr.V("name", a.Name))
		}
		answer, err := toDecisionAnswer(a)
		if err != nil {
			return nil, goerr.Wrap(err, "failed to convert decision answer", goerr.V("name", a.Name))
		}
		result.Answers[a.Name] = answer
	}
	return result, nil
}

// toDecisionAnswer converts one answer of a decision response.
func toDecisionAnswer(a decisionAnswer) (gollem.DecisionAnswer, error) {
	switch a.Type {
	case "predicate":
		return &gollem.NoulAnswer{
			Noul:       a.Probability,
			Confidence: max(a.Probability, 1-a.Probability),
		}, nil

	case "choice":
		var choice string
		if err := json.Unmarshal(a.Choice, &choice); err != nil {
			return nil, goerr.Wrap(err, "choice is not a string", goerr.V("choice", string(a.Choice)))
		}
		probs := make(map[string]float64, len(a.Probabilities))
		for _, p := range a.Probabilities {
			var value string
			if err := json.Unmarshal(p.Value, &value); err != nil {
				return nil, goerr.Wrap(err, "choice probability value is not a string", goerr.V("value", string(p.Value)))
			}
			probs[value] = p.Probability
		}
		return &gollem.ChoiceAnswer{
			Choice:        choice,
			Probabilities: probs,
			Confidence:    a.Confidence,
		}, nil

	case "score":
		probs := make(map[int]float64, len(a.Probabilities))
		legend := make(map[int]string, len(a.Probabilities))
		for _, p := range a.Probabilities {
			var level int
			if err := json.Unmarshal(p.Value, &level); err != nil {
				return nil, goerr.Wrap(err, "score probability value is not an integer", goerr.V("value", string(p.Value)))
			}
			probs[level] = p.Probability
			legend[level] = p.Label
		}
		return &gollem.ScoreAnswer{
			Score:         a.Score,
			Probabilities: probs,
			Legend:        legend,
			Confidence:    a.Confidence,
		}, nil

	case "refusal":
		return &gollem.RefusalAnswer{}, nil

	default:
		return nil, goerr.New("unknown decision answer type", goerr.V("type", a.Type))
	}
}
