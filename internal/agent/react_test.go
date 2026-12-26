package agent

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"reflect"
	"testing"

	"github.com/sashabaranov/go-openai"

	"github.com/hassan123789/go-ai-agent/internal/llm"
	"github.com/hassan123789/go-ai-agent/internal/tools"
)

// Capture the messages sent by the real client without contacting a provider.
type reactTransport struct {
	replies  []openai.ChatCompletionMessage
	requests [][]openai.ChatCompletionMessage
}

func (tr *reactTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	defer func() { _ = req.Body.Close() }()
	var request openai.ChatCompletionRequest
	if err := json.NewDecoder(req.Body).Decode(&request); err != nil {
		return nil, err
	}
	if len(tr.replies) == 0 {
		return nil, errors.New("unexpected chat completion")
	}
	tr.requests = append(tr.requests, request.Messages)
	body, err := json.Marshal(openai.ChatCompletionResponse{
		Choices: []openai.ChatCompletionChoice{{Message: tr.replies[0]}},
	})
	if err != nil {
		return nil, err
	}
	tr.replies = tr.replies[1:]
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"application/json"}},
		Body:       io.NopCloser(bytes.NewReader(body)),
	}, nil
}

func TestReActAgent_ToolCallHistory(t *testing.T) {
	call := func(id, args string) openai.ToolCall {
		return openai.ToolCall{
			ID: id, Type: openai.ToolTypeFunction,
			Function: openai.FunctionCall{Name: "calculator", Arguments: args},
		}
	}
	first := openai.ChatCompletionMessage{Role: "assistant", Content: "Checking both.", ToolCalls: []openai.ToolCall{
		call("sum", `{"expression":"2+3"}`),
		call("product", `{"expression":"4*5"}`),
	}}
	second := openai.ChatCompletionMessage{Role: "assistant", ToolCalls: []openai.ToolCall{
		call("difference", `{"expression":"20-5"}`),
	}}
	tr := &reactTransport{replies: []openai.ChatCompletionMessage{first, second, {Role: "assistant", Content: "15"}}}
	original := http.DefaultTransport
	http.DefaultTransport = tr
	t.Cleanup(func() { http.DefaultTransport = original })

	client, err := llm.NewOpenAIClient(llm.OpenAIConfig{APIKey: "test"})
	if err != nil {
		t.Fatal(err)
	}
	registry := tools.NewRegistry()
	registry.MustRegister(tools.NewCalculator())
	a := NewReActAgent(client, registry, Config{SystemPrompt: "Calculate."})
	history := []Message{
		{Role: "user", Content: "2+3 and 4*5"},
		{Role: "assistant", Content: "What should I calculate?"},
	}
	resp, err := a.RunWithHistory(t.Context(), history, "Find the difference.")
	if err != nil {
		t.Fatal(err)
	}
	if resp.Output != "15" || len(resp.Steps) != 6 || len(tr.requests) != 3 {
		t.Fatalf("got %q, %d steps, %d requests", resp.Output, len(resp.Steps), len(tr.requests))
	}

	want := []openai.ChatCompletionMessage{
		{Role: "system", Content: "Calculate."},
		{Role: "user", Content: "2+3 and 4*5"},
		{Role: "assistant", Content: "What should I calculate?"},
		{Role: "user", Content: "Find the difference."},
		first,
		{Role: "tool", ToolCallID: "sum", Content: "5"},
		{Role: "tool", ToolCallID: "product", Content: "20"},
		second,
		{Role: "tool", ToolCallID: "difference", Content: "15"},
	}
	for i, n := range []int{4, 7, 9} {
		if !reflect.DeepEqual(tr.requests[i], want[:n]) {
			gotJSON, _ := json.Marshal(tr.requests[i])
			wantJSON, _ := json.Marshal(want[:n])
			t.Errorf("request %d: got %s, want %s", i+1, gotJSON, wantJSON)
		}
	}
}
