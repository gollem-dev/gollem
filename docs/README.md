# gollem Documentation

gollem is a Go framework for building applications with Large Language Models (LLMs). This documentation provides comprehensive guides and examples to help you get started and make the most of gollem.

## Documentation Index

### Getting Started
- [Getting Started](getting-started.md) - Quick start guide and basic usage
- [LLM Provider Configuration](llm.md) - Detailed configuration for Gemini, Claude, and OpenAI

### Core Features
- [Tools](tools.md) - Creating and using custom tools
- [MCP Server Integration](mcp.md) - Integrating with Model Context Protocol servers
- [Structured Output with JSON Schema](schema.md) - Define response formats and extract structured data
- [History](history.md) - Managing conversation history and context

### Advanced Features
- [Middleware System](middleware.md) - Monitor, log, and control agent behavior
- [Strategy Pattern](strategy.md) - Customize agent execution (ReAct, Plan & Execute)
- [Tracing](tracing.md) - Agent execution tracing and observability (in-memory, OpenTelemetry)
- [Prompt Caching](prompt-cache.md) - Observe cache usage and enable Claude prompt caching
- [Asynchronous Tool Calls](async-tools.md) - Run slow tools in the background on Claude, OpenAI and Gemini

### Reference
- [Debugging](debugging.md) - LLM request/response logging and troubleshooting
- [Examples](examples.md) - Practical examples and use cases
- [Compatibility Policy](compatibility.md) - What v1 guarantees and how interface changes are released
- [API Reference](https://pkg.go.dev/github.com/gollem-dev/gollem)

## Support and Community

- **GitHub**: [github.com/gollem-dev/gollem](https://github.com/gollem-dev/gollem)
- **Issues**: Report bugs and request features on GitHub
