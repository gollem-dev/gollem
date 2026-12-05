package ollama_test

import (
	"context"
	"errors"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/ollama"
	"github.com/m-mizutani/gt"
)

func TestWebSearchUnsupported(t *testing.T) {
	ctx := context.Background()
	client, err := ollama.New(ctx, "test-model")
	gt.NoError(t, err).Required()
	res, err := client.WebSearch(ctx, "q")
	gt.Nil(t, res)
	gt.True(t, errors.Is(err, gollem.ErrUnsupportedOperation))
}
