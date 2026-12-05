package gemini_test

import (
	"context"
	"errors"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/gemini"
	"github.com/m-mizutani/gt"
)

func TestWebSearchUnsupported(t *testing.T) {
	client := gemini.NewClientWithOptions()
	res, err := client.WebSearch(context.Background(), "q")
	gt.Nil(t, res)
	gt.True(t, errors.Is(err, gollem.ErrUnsupportedOperation))
}
