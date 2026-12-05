package gemini_test

import (
	"context"
	"errors"
	"os"
	"testing"

	"github.com/gollem-dev/gollem"
	"github.com/gollem-dev/gollem/llm/gemini"
	"github.com/m-mizutani/gt"
	"google.golang.org/genai"
)

// groundedResponse is a response that ran two queries and grounded on two
// pages.
func groundedResponse() *genai.GenerateContentResponse {
	return &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{{
			Content:      &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "Go 1.99 is out."}}},
			FinishReason: genai.FinishReasonStop,
			GroundingMetadata: &genai.GroundingMetadata{
				WebSearchQueries: []string{"go latest release", "go 1.99 release notes"},
				GroundingChunks: []*genai.GroundingChunk{
					{Web: &genai.GroundingChunkWeb{URI: "https://example.com/redirect/1", Title: "example.com"}},
					{Web: &genai.GroundingChunkWeb{URI: "https://example.com/redirect/2", Title: "example.org"}},
				},
			},
		}},
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:        100,
			CandidatesTokenCount:    40,
			ThoughtsTokenCount:      10,
			CachedContentTokenCount: 20,
		},
	}
}

func TestWebSearchRequest(t *testing.T) {
	type testCase struct {
		opts            []gollem.WebSearchOption
		expectedExclude []string
	}

	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			temperature := float32(0.2)
			var gotModel string
			var gotContents []*genai.Content
			var gotConfig *genai.GenerateContentConfig
			api := &apiClientMock{
				GenerateContentFunc: func(ctx context.Context, model string, contents []*genai.Content, config *genai.GenerateContentConfig) (*genai.GenerateContentResponse, error) {
					gotModel, gotContents, gotConfig = model, contents, config
					return groundedResponse(), nil
				},
			}
			base := &genai.GenerateContentConfig{Temperature: &temperature, ResponseMIMEType: "application/json"}
			_, err := gemini.WebSearchWithAPIClient(context.Background(), api, "gemini-test", base, "go latest release", tc.opts...)
			gt.NoError(t, err).Required()

			gt.Equal(t, "gemini-test", gotModel)
			gt.A(t, gotContents).Length(1).Required()
			gt.Equal(t, "go latest release", gotContents[0].Parts[0].Text)
			// The client's generation config is kept, without a response format.
			gt.Equal(t, &temperature, gotConfig.Temperature)
			gt.Equal(t, "", gotConfig.ResponseMIMEType)
			gt.A(t, gotConfig.Tools).Length(1).Required()
			gt.NotNil(t, gotConfig.Tools[0].GoogleSearch)
			gt.Equal(t, tc.expectedExclude, gotConfig.Tools[0].GoogleSearch.ExcludeDomains)
			// The client's config is not modified.
			gt.Equal(t, "application/json", base.ResponseMIMEType)
		}
	}

	t.Run("no domains", runTest(testCase{}))
	t.Run("blocked domains", runTest(testCase{
		opts:            []gollem.WebSearchOption{gollem.WithWebSearchBlockedDomains("example.org")},
		expectedExclude: []string{"example.org"},
	}))
}

func TestWebSearchInvalidDomains(t *testing.T) {
	type testCase struct {
		opts     []gollem.WebSearchOption
		expected error
	}

	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			api := &apiClientMock{}
			_, err := gemini.WebSearchWithAPIClient(context.Background(), api, "gemini-test", nil, "q", tc.opts...)
			gt.True(t, errors.Is(err, tc.expected))
			gt.A(t, api.GenerateContentCalls()).Length(0)
		}
	}

	t.Run("allowed and blocked domains", runTest(testCase{
		opts: []gollem.WebSearchOption{
			gollem.WithWebSearchAllowedDomains("example.com"), gollem.WithWebSearchBlockedDomains("example.org"),
		},
		expected: gollem.ErrInvalidParameter,
	}))
	t.Run("allowed domains are not supported", runTest(testCase{
		opts:     []gollem.WebSearchOption{gollem.WithWebSearchAllowedDomains("example.com")},
		expected: gollem.ErrUnsupportedOperation,
	}))
}

func TestWebSearchResponse(t *testing.T) {
	api := &apiClientMock{
		GenerateContentFunc: func(ctx context.Context, model string, contents []*genai.Content, config *genai.GenerateContentConfig) (*genai.GenerateContentResponse, error) {
			return groundedResponse(), nil
		},
	}
	res, err := gemini.WebSearchWithAPIClient(context.Background(), api, "gemini-test", nil, "latest go")
	gt.NoError(t, err).Required()
	gt.Equal(t, &gollem.WebSearchResult{
		Query: "go latest release",
		Results: []gollem.SearchResult{
			{URL: "https://example.com/redirect/1", Title: "example.com"},
			{URL: "https://example.com/redirect/2", Title: "example.org"},
		},
		InputToken:          100,
		OutputToken:         50,
		CacheReadInputToken: 20,
		WebSearchRequests:   2,
	}, res)
}

func TestWebSearchNotSearched(t *testing.T) {
	api := &apiClientMock{
		GenerateContentFunc: func(ctx context.Context, model string, contents []*genai.Content, config *genai.GenerateContentConfig) (*genai.GenerateContentResponse, error) {
			return &genai.GenerateContentResponse{Candidates: []*genai.Candidate{{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "I know."}}},
			}}}, nil
		},
	}
	res, err := gemini.WebSearchWithAPIClient(context.Background(), api, "gemini-test", nil, "q")
	gt.Nil(t, res)
	gt.True(t, errors.Is(err, gollem.ErrNoWebSearch))
}

func TestWebSearchLive(t *testing.T) {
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
	res, err := client.WebSearch(ctx, "latest stable release of the Go programming language")
	gt.NoError(t, err).Required()
	gt.NotEqual(t, "", res.Query)
	gt.A(t, res.Results).Longer(0)
	t.Logf("result: %+v", res)
}
