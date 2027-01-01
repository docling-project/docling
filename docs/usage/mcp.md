New AI trends focus on Agentic AI, an artificial intelligence system that can accomplish a specific goal with limited supervision.
Agents can act autonomously to understand, plan, and execute a specific task.

To address the integration problem, the [Model Context Protocol](https://modelcontextprotocol.io) (MCP) emerges as a popular standard for connecting AI applications to external tools.

## Docling MCP

Docling supports the development of AI agents by providing an MCP Server. It allows you to experiment with document processing in different MCP Clients. To add [Docling MCP](https://github.com/docling-project/docling-mcp) in its default remote mode, use the following configuration. Replace the example URL with your Docling Serve URL:

```json
{
  "mcpServers": {
    "docling": {
      "command": "uvx",
      "args": [
        "--from=docling-mcp",
        "docling-mcp-server"
      ],
      "env": {
        "DOCLING_MCP_SERVICE_URL": "https://your-docling-service.example.com"
      }
    }
  }
}
```

When using [Claude on your desktop](https://claude.ai/download), just edit the config file `claude_desktop_config.json` with the snippet above or the example provided [here](https://github.com/docling-project/docling-mcp/blob/main/docs/integrations/claude_desktop_config.json).

In **[LM Studio](https://lmstudio.ai/)**, edit the `mcp.json` file with the appropriate section or simply click on the button below for a direct install.

[![Add MCP Server docling to LM Studio](https://files.lmstudio.ai/deeplink/mcp-install-light.svg)](https://lmstudio.ai/install-mcp?name=docling&config=eyJjb21tYW5kIjoidXZ4IiwiYXJncyI6WyItLWZyb209ZG9jbGluZy1tY3AiLCJkb2NsaW5nLW1jcC1zZXJ2ZXIiXSwiZW52Ijp7IkRPQ0xJTkdfTUNQX1NFUlZJQ0VfVVJMIjoiaHR0cHM6Ly95b3VyLWRvY2xpbmctc2VydmljZS5leGFtcGxlLmNvbSJ9fQ==)


After a direct install, replace the example service URL in the server settings.

## Using a remote Docling Serve API

By default the MCP server delegates conversion to a running [API server](api_server/index.md) — a self-hosted docling-serve instance or a [managed service](api_server/managed.md). Configure the service connection with these environment variables:

```sh
export DOCLING_MCP_SERVICE_URL=https://your-docling-service.example.com
export DOCLING_MCP_SERVICE_API_KEY=your-api-key   # if the service requires one
export DOCLING_MCP_CONVERSION_MODE=remote
```

To fall back to local processing when the remote service is unavailable, also set `DOCLING_MCP_FALLBACK_TO_LOCAL=true` (requires `pip install "docling-mcp[local]"`). With the `uvx` configuration above, use `--from=docling-mcp[local]` to install the local extra in the server environment. See the [docling-mcp installation options](https://github.com/docling-project/docling-mcp#installation-options).

Docling MCP also provides tools specific for some applications and frameworks. See the [Docling MCP](https://github.com/docling-project/docling-mcp) Server repository for more details. You will find examples of building agents powered by Docling capabilities and leveraging frameworks like [LlamaIndex](https://www.llamaindex.ai/), [Llama Stack](https://github.com/llamastack/llama-stack), [Pydantic AI](https://ai.pydantic.dev/), or [smolagents](https://github.com/huggingface/smolagents).
