package ollama_test

import (
	"context"
	"errors"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/ollama"
	"github.com/m-mizutani/gt"
)

func TestDecideUnsupported(t *testing.T) {
	client, err := ollama.New(context.Background(), "test-model")
	gt.NoError(t, err).Required()
	_, err = client.Decide(context.Background(),
		[]gollem.Input{gollem.Text("hello")},
		map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{Instructions: "Is it a greeting?"}})
	gt.True(t, errors.Is(err, gollem.ErrUnsupportedOperation))
}
