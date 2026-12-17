package gollem

// This file defines the types of LLMClient.Decide.
//
// Experimental: Decide and every type in this file may change in a breaking
// way in a future release, without a major version bump. The APIs behind it
// are the Gemini Decisions API (in Preview) and the OpenAI Decisions API.

// DecisionQuestion is one question of LLMClient.Decide. It is implemented by
// NoulQuestion, ChoiceQuestion and ScoreQuestion only.
//
// Experimental: this type may change in a breaking way in a future release.
type DecisionQuestion interface {
	isDecisionQuestion() restrictedValue
}

// NoulQuestion is a binary (true / false) question. Its answer is a
// *NoulAnswer.
//
// Experimental: this type may change in a breaking way in a future release.
type NoulQuestion struct {
	// Instructions is the decision guidelines, rubric or criteria evaluated
	// against the input. Required.
	Instructions string
	// TrueDescription is the criteria or description of the true outcome.
	// Optional. The OpenAI Decisions API has no field for it, so the OpenAI
	// client returns ErrUnsupportedOperation when it is set.
	TrueDescription string
	// FalseDescription is the criteria or description of the false outcome.
	// Optional. The OpenAI Decisions API has no field for it, so the OpenAI
	// client returns ErrUnsupportedOperation when it is set.
	FalseDescription string
}

func (NoulQuestion) isDecisionQuestion() restrictedValue { return restrictedValue{} }

// ChoiceQuestion is a single-select question over mutually exclusive options.
// Its answer is a *ChoiceAnswer.
//
// Experimental: this type may change in a breaking way in a future release.
type ChoiceQuestion struct {
	// Instructions is the decision guidelines, rubric or criteria evaluated
	// against the input. Required.
	Instructions string
	// Criteria maps each option ID to its description or rubric criteria. A
	// description may be empty. The Gemini and OpenAI Decisions APIs require
	// between 2 and 255 options. The OpenAI client sends the options as
	// choices, sorted by option ID, with the option ID as value.
	Criteria map[string]string
}

func (ChoiceQuestion) isDecisionQuestion() restrictedValue { return restrictedValue{} }

// ScoreQuestion is a rubric scoring question over discrete numeric levels.
// Its answer is a *ScoreAnswer.
//
// Experimental: this type may change in a breaking way in a future release.
type ScoreQuestion struct {
	// Instructions is the decision guidelines, rubric or criteria evaluated
	// against the input. Required.
	Instructions string
	// Criteria is the rubric description of each level. The 0-based index i
	// is the numeric level i. The Gemini Decisions API requires between 2 and
	// 255 non-empty levels. The OpenAI client sends each element as the label
	// of a level, ordered from the lowest; the OpenAI Decisions API requires
	// between 2 and 10 levels.
	Criteria []string
}

func (ScoreQuestion) isDecisionQuestion() restrictedValue { return restrictedValue{} }

// DecisionAnswer is the answer to one DecisionQuestion. It is one of
// *NoulAnswer, *ChoiceAnswer and *ScoreAnswer, matching the type of the
// question, or *RefusalAnswer when the provider refused to answer the
// question; retrieve it with a type switch.
//
// Experimental: this type may change in a breaking way in a future release.
type DecisionAnswer interface {
	isDecisionAnswer() restrictedValue
}

// NoulAnswer is the answer to a NoulQuestion.
//
// Experimental: this type may change in a breaking way in a future release.
type NoulAnswer struct {
	// Noul is the calibrated probability of true, in [0, 1].
	Noul float64
	// Confidence is max(Noul, 1 - Noul). The OpenAI Decisions API does not
	// return it, so the OpenAI client calculates it.
	Confidence float64
}

func (*NoulAnswer) isDecisionAnswer() restrictedValue { return restrictedValue{} }

// ChoiceAnswer is the answer to a ChoiceQuestion.
//
// Experimental: this type may change in a breaking way in a future release.
type ChoiceAnswer struct {
	// Choice is the option ID with the highest probability.
	Choice string
	// Probabilities is the normalized probability in [0, 1] of each option
	// ID.
	Probabilities map[string]float64
	// Confidence is the probability of Choice.
	Confidence float64
}

func (*ChoiceAnswer) isDecisionAnswer() restrictedValue { return restrictedValue{} }

// ScoreAnswer is the answer to a ScoreQuestion.
//
// Experimental: this type may change in a breaking way in a future release.
type ScoreAnswer struct {
	// Score is the probability-weighted expected level (sum of k *
	// Probabilities[k]).
	Score float64
	// Probabilities is the normalized probability in [0, 1] of each level,
	// keyed by the 0-based level index.
	Probabilities map[int]float64
	// Legend is the rubric description of each non-empty level, keyed by the
	// 0-based level index. For OpenAI it is the label of each level.
	Legend map[int]string
	// Confidence is, depending on the model, either how tightly the
	// predictions cluster around Score, or the highest probability in
	// Probabilities.
	Confidence float64
}

func (*ScoreAnswer) isDecisionAnswer() restrictedValue { return restrictedValue{} }

// RefusalAnswer is returned in place of the answer to a question that the
// provider refused to answer. Only the OpenAI Decisions API returns it, as an
// answer of type "refusal".
//
// Experimental: this type may change in a breaking way in a future release.
type RefusalAnswer struct{}

func (*RefusalAnswer) isDecisionAnswer() restrictedValue { return restrictedValue{} }

// DecisionResult is the result of LLMClient.Decide.
//
// Experimental: this type may change in a breaking way in a future release.
type DecisionResult struct {
	// Answers is the answer to each question, keyed by the question ID given
	// to Decide. Empty when Refusal is set.
	Answers map[string]DecisionAnswer
	// Refusal is set when the provider blocked the input; no answers are
	// returned then. For Gemini, Reason is prompt_feedback.block_reason (e.g.
	// "safety", "prohibited_content") and Explanation is
	// prompt_feedback.block_reason_message. nil when the input was not
	// blocked.
	Refusal *Refusal

	// InputToken is the number of input tokens, including the tokens read
	// from and written to the cache. A decision generates no output tokens.
	InputToken int
	// CacheCreationInputToken is the number of input tokens written to the
	// cache. Reported by OpenAI; 0 for Gemini.
	CacheCreationInputToken int
	// CacheReadInputToken is the number of input tokens read from the cache.
	CacheReadInputToken int
}
