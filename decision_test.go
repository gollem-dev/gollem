package gollem_test

import (
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/m-mizutani/gt"
)

func TestDecisionTypes(t *testing.T) {
	questions := map[string]gollem.DecisionQuestion{
		"noul":   gollem.NoulQuestion{Instructions: "Is it spam?"},
		"choice": gollem.ChoiceQuestion{Instructions: "Which intent?", Criteria: map[string]string{"a": "", "b": ""}},
		"score":  gollem.ScoreQuestion{Instructions: "Rate it.", Criteria: []string{"bad", "good"}},
	}
	gt.Equal(t, 3, len(questions))

	answers := []gollem.DecisionAnswer{
		&gollem.NoulAnswer{Noul: 0.8, Confidence: 0.8},
		&gollem.ChoiceAnswer{Choice: "a", Confidence: 0.6},
		&gollem.ScoreAnswer{Score: 0.5, Confidence: 0.5},
		&gollem.RefusalAnswer{},
	}
	var kinds []string
	for _, a := range answers {
		switch a.(type) {
		case *gollem.NoulAnswer:
			kinds = append(kinds, "noul")
		case *gollem.ChoiceAnswer:
			kinds = append(kinds, "choice")
		case *gollem.ScoreAnswer:
			kinds = append(kinds, "score")
		case *gollem.RefusalAnswer:
			kinds = append(kinds, "refusal")
		}
	}
	gt.Equal(t, []string{"noul", "choice", "score", "refusal"}, kinds)
}
