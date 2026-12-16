package vertexlabel_test

import (
	"testing"

	"github.com/gollem-dev/gollem/internal/vertexlabel"
	"github.com/m-mizutani/gt"
)

func TestMerge(t *testing.T) {
	t.Run("later map wins for an equal key", func(t *testing.T) {
		got := vertexlabel.Merge(
			map[string]string{"env": "prod", "team": "search"},
			map[string]string{"env": "staging"},
		)
		gt.Equal(t, map[string]string{"env": "staging", "team": "search"}, got)
	})

	t.Run("empty result is nil", func(t *testing.T) {
		gt.Nil(t, vertexlabel.Merge(nil))
		gt.Nil(t, vertexlabel.Merge(map[string]string{}, nil, map[string]string{}))
	})

	t.Run("result does not alias the inputs", func(t *testing.T) {
		base := map[string]string{"a": "1"}
		got := vertexlabel.Merge(base)
		base["a"] = "changed"
		gt.Equal(t, "1", got["a"])
	})
}

func TestMergeHeaderLabels(t *testing.T) {
	got := vertexlabel.MergeHeaderLabels(
		map[string]string{"Tenant": "default", "App": "bot"},
		map[string]string{"TENANT": "t-42"},
	)
	gt.Equal(t, map[string]string{"tenant": "t-42", "app": "bot"}, got)
	gt.Nil(t, vertexlabel.MergeHeaderLabels(nil, nil))
}

func TestValidateHeaderLabels(t *testing.T) {
	type testCase struct {
		labels  map[string]string
		wantErr bool
	}
	runTest := func(tc testCase) func(t *testing.T) {
		return func(t *testing.T) {
			err := vertexlabel.ValidateHeaderLabels(tc.labels)
			if tc.wantErr {
				gt.Error(t, err)
			} else {
				gt.NoError(t, err)
			}
		}
	}

	t.Run("valid", runTest(testCase{labels: map[string]string{"app": "bot", "team_1.x-y": "a b"}}))
	t.Run("nil", runTest(testCase{labels: nil}))
	t.Run("empty key", runTest(testCase{labels: map[string]string{"": "v"}, wantErr: true}))
	t.Run("space in key", runTest(testCase{labels: map[string]string{"a b": "v"}, wantErr: true}))
	t.Run("newline in key", runTest(testCase{labels: map[string]string{"a\nb": "v"}, wantErr: true}))
	t.Run("colon in key", runTest(testCase{labels: map[string]string{"a:b": "v"}, wantErr: true}))
	t.Run("CRLF in value", runTest(testCase{labels: map[string]string{"a": "x\r\ny"}, wantErr: true}))
	t.Run("NUL in value", runTest(testCase{labels: map[string]string{"a": "x\x00"}, wantErr: true}))
	t.Run("control character in value", runTest(testCase{labels: map[string]string{"a": "x\x01"}, wantErr: true}))
	t.Run("DEL in value", runTest(testCase{labels: map[string]string{"a": "x\x7f"}, wantErr: true}))
	t.Run("tab in value", runTest(testCase{labels: map[string]string{"a": "x\ty"}}))
}

func TestHeader(t *testing.T) {
	gt.Nil(t, vertexlabel.Header(nil))
	h := vertexlabel.Header(map[string]string{"app": "bot"})
	gt.Equal(t, "bot", h.Get("x-goog-agent-platform-observability-label-app"))
	gt.Equal(t, 1, len(h))
}
