package gemini

import (
	"context"
	"maps"
	"slices"
	"strconv"

	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/goerr/v2"
	"google.golang.org/genai/interactions/models/decisions"
	"google.golang.org/genai/interactions/models/interactions"
	"google.golang.org/genai/interactions/models/operations"
	"google.golang.org/genai/interactions/retry"
)

// DefaultDecisionModel is the model Decide uses when no WithDecisionModel
// option is given.
//
// Experimental: Decide may change in a breaking way in a future release.
const DefaultDecisionModel = "gemini-decision-2"

// decisionAPI is the Decisions service of the genai client, replaceable for
// tests.
type decisionAPI interface {
	Create(ctx context.Context, request operations.CreateDecisionRequest, opts ...operations.Option) (*operations.CreateDecisionResponse, error)
}

// Decide evaluates questions against input with the Gemini Decisions API
// (POST .../decisions) and the model set with WithDecisionModel
// (DefaultDecisionModel by default). It sends one request; the SDK's retries
// are turned off.
//
// input accepts gollem.Text, gollem.Image and gollem.PDF. Another input
// type, an empty input, no question, a nil question, a question with empty
// Instructions, or a question type other than gollem.NoulQuestion,
// gollem.ChoiceQuestion and gollem.ScoreQuestion returns
// gollem.ErrInvalidParameter before sending. The limits of the API (for
// example the number of options) are checked by the API, not by gollem.
//
// The client's generation config, system prompt and labels are not used,
// because the Decisions API accepts none of them.
//
// Experimental: Decide may change in a breaking way in a future release. The
// Gemini Decisions API is in Preview.
func (c *Client) Decide(ctx context.Context, input []gollem.Input, questions map[string]gollem.DecisionQuestion) (*gollem.DecisionResult, error) {
	return decide(ctx, c.client.Decisions, c.decisionModel, input, questions)
}

// decide is the body of Client.Decide, with the API replaceable for tests.
func decide(ctx context.Context, api decisionAPI, model string, input []gollem.Input, questions map[string]gollem.DecisionQuestion) (*gollem.DecisionResult, error) {
	contents, err := toDecisionInput(input)
	if err != nil {
		return nil, err
	}
	qs, err := toDecisionQuestions(questions)
	if err != nil {
		return nil, err
	}

	req := operations.CreateDecisionRequest{
		Body: decisions.CreateDecisionRequest{
			Input:     decisions.NewInput(contents),
			Model:     model,
			Questions: qs,
		},
	}
	resp, err := api.Create(ctx, req, operations.WithRetries(retry.Config{Strategy: "none"}))
	if err != nil {
		return nil, goerr.Wrap(err, "failed to call decision", goerr.V("model", model))
	}
	if resp == nil || resp.CreateDecisionResponse == nil {
		return nil, goerr.New("decision response has no body", goerr.V("model", model))
	}
	return toDecisionResult(resp.CreateDecisionResponse)
}

// toDecisionInput converts gollem inputs to the input contents of a decision
// request.
func toDecisionInput(input []gollem.Input) ([]decisions.DecisionInputContent, error) {
	if len(input) == 0 {
		return nil, goerr.Wrap(gollem.ErrInvalidParameter, "decision input is empty")
	}
	contents := make([]decisions.DecisionInputContent, 0, len(input))
	for i, in := range input {
		switch v := in.(type) {
		case gollem.Text:
			contents = append(contents, decisions.NewDecisionInputContent(interactions.TextContent{Text: string(v)}))
		case gollem.Image:
			data := v.Base64()
			mimeType := interactions.ImageContentMimeType(v.MimeType())
			contents = append(contents, decisions.NewDecisionInputContent(interactions.ImageContent{Data: &data, MimeType: &mimeType}))
		case gollem.PDF:
			data := v.Base64()
			mimeType := interactions.DocumentContentMimeTypeApplicationPdf
			contents = append(contents, decisions.NewDecisionInputContent(interactions.DocumentContent{Data: &data, MimeType: &mimeType}))
		default:
			return nil, goerr.Wrap(gollem.ErrInvalidParameter, "unsupported decision input type",
				goerr.V("index", i), goerr.V("type", in.String()))
		}
	}
	return contents, nil
}

// toDecisionQuestions converts gollem questions to the questions of a
// decision request.
func toDecisionQuestions(questions map[string]gollem.DecisionQuestion) (map[string]decisions.Question, error) {
	if len(questions) == 0 {
		return nil, goerr.Wrap(gollem.ErrInvalidParameter, "decision questions are empty")
	}
	out := make(map[string]decisions.Question, len(questions))
	for id, q := range questions {
		switch v := q.(type) {
		case gollem.NoulQuestion:
			if v.Instructions == "" {
				return nil, goerr.Wrap(gollem.ErrInvalidParameter, "decision question has no instructions", goerr.V("id", id))
			}
			nq := decisions.NoulQuestion{Instructions: decisions.NewNoulQuestionInstructions(v.Instructions)}
			if v.TrueDescription != "" || v.FalseDescription != "" {
				criteria := &decisions.NoulCriteria{}
				if v.TrueDescription != "" {
					criteria.TrueDescription = &v.TrueDescription
				}
				if v.FalseDescription != "" {
					criteria.FalseDescription = &v.FalseDescription
				}
				nq.Criteria = criteria
			}
			out[id] = decisions.NewQuestion(nq)
		case gollem.ChoiceQuestion:
			if v.Instructions == "" {
				return nil, goerr.Wrap(gollem.ErrInvalidParameter, "decision question has no instructions", goerr.V("id", id))
			}
			out[id] = decisions.NewQuestion(decisions.ChoiceQuestion{
				Criteria:     maps.Clone(v.Criteria),
				Instructions: decisions.NewChoiceQuestionInstructions(v.Instructions),
			})
		case gollem.ScoreQuestion:
			if v.Instructions == "" {
				return nil, goerr.Wrap(gollem.ErrInvalidParameter, "decision question has no instructions", goerr.V("id", id))
			}
			out[id] = decisions.NewQuestion(decisions.ScoreQuestion{
				Criteria:     slices.Clone(v.Criteria),
				Instructions: decisions.NewScoreQuestionInstructions(v.Instructions),
			})
		default:
			return nil, goerr.Wrap(gollem.ErrInvalidParameter, "unsupported decision question type", goerr.V("id", id))
		}
	}
	return out, nil
}

// toDecisionResult converts a decision response to a gollem result.
func toDecisionResult(resp *decisions.CreateDecisionResponse) (*gollem.DecisionResult, error) {
	result := &gollem.DecisionResult{}

	if fb := resp.PromptFeedback; fb != nil && fb.BlockReason != nil {
		refusal := &gollem.Refusal{Reason: string(*fb.BlockReason)}
		if fb.BlockReasonMessage != nil {
			refusal.Explanation = *fb.BlockReasonMessage
		}
		result.Refusal = refusal
	}

	if u := resp.Usage; u != nil {
		if u.TotalInputTokens != nil {
			result.InputToken = *u.TotalInputTokens
		}
		if u.TotalCachedTokens != nil {
			result.CacheReadInputToken = *u.TotalCachedTokens
		}
	}

	if len(resp.Answers) > 0 {
		result.Answers = make(map[string]gollem.DecisionAnswer, len(resp.Answers))
	}
	for id, a := range resp.Answers {
		answer, err := toDecisionAnswer(a)
		if err != nil {
			return nil, goerr.Wrap(err, "failed to convert decision answer", goerr.V("id", id))
		}
		result.Answers[id] = answer
	}
	return result, nil
}

// toDecisionAnswer converts one answer of a decision response.
func toDecisionAnswer(a decisions.Answer) (gollem.DecisionAnswer, error) {
	switch {
	case a.NoulAnswer != nil:
		return &gollem.NoulAnswer{
			Noul:       a.NoulAnswer.Noul,
			Confidence: a.NoulAnswer.Confidence,
		}, nil

	case a.ChoiceAnswer != nil:
		return &gollem.ChoiceAnswer{
			Choice:        a.ChoiceAnswer.Choice,
			Probabilities: maps.Clone(a.ChoiceAnswer.Probabilities),
			Confidence:    a.ChoiceAnswer.Confidence,
		}, nil

	case a.ScoreAnswer != nil:
		probs := make(map[int]float64, len(a.ScoreAnswer.Probabilities))
		for k, p := range a.ScoreAnswer.Probabilities {
			level, err := strconv.Atoi(k)
			if err != nil {
				return nil, goerr.Wrap(err, "invalid level index in score probabilities", goerr.V("key", k))
			}
			probs[level] = p
		}
		legend := make(map[int]string, len(a.ScoreAnswer.Legend))
		for k, desc := range a.ScoreAnswer.Legend {
			level, err := strconv.Atoi(k)
			if err != nil {
				return nil, goerr.Wrap(err, "invalid level index in score legend", goerr.V("key", k))
			}
			legend[level] = desc
		}
		return &gollem.ScoreAnswer{
			Score:         a.ScoreAnswer.Score,
			Probabilities: probs,
			Legend:        legend,
			Confidence:    a.ScoreAnswer.Confidence,
		}, nil

	default:
		return nil, goerr.New("unknown decision answer type", goerr.V("type", string(a.Type)), goerr.V("raw", string(a.UnknownRaw)))
	}
}
