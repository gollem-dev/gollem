package claude_test

import (
	"context"
	"errors"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/claude"
	"github.com/m-mizutani/gt"
)

func TestDecideUnsupported(t *testing.T) {
	input := []gollem.Input{gollem.Text("hello")}
	questions := map[string]gollem.DecisionQuestion{"q": gollem.NoulQuestion{Instructions: "Is it a greeting?"}}

	t.Run("Client", func(t *testing.T) {
		client, err := claude.New(context.Background(), "test-key")
		gt.NoError(t, err).Required()
		_, err = client.Decide(context.Background(), input, questions)
		gt.True(t, errors.Is(err, gollem.ErrUnsupportedOperation))
	})

	t.Run("VertexClient", func(t *testing.T) {
		client := claude.NewVertexClientWithOptions()
		_, err := client.Decide(context.Background(), input, questions)
		gt.True(t, errors.Is(err, gollem.ErrUnsupportedOperation))
	})
}
