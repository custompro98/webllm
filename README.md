# WebLLM + MCP Browser Chat

This repo is a small, client-side chat app that runs a WebLLM model in the
browser and optionally connects to an MCP server to call tools. It is built
with Astro, but the UI is plain HTML/CSS/TS and runs entirely in the browser.

## How it works

- The UI lives in `src/pages/index.astro` and boots `src/lib/app.ts`.
- `ChatEngine` (`src/lib/chat-engine.ts`) loads a Qwen3 WebLLM model in a Web
  Worker (`src/workers/llm.worker.ts`) and streams responses.
- When an MCP server is connected, `ChatEngine` adds tool definitions to the
  system prompt and parses `<tool_call>` blocks from the model output.
- Tool calls are executed via `McpClient` (`src/lib/mcp-client.ts`) over the
  MCP Streamable HTTP transport and results are fed back as `<tool_response>`
  messages.
- OAuth 2.0 PKCE is supported for MCP servers that require auth via the
  `/oauth/callback` page (`src/pages/oauth/callback.astro`).

## Model choice

This app uses `Qwen3-8B-q4f16_1-MLC` via WebLLM. Compared to the earlier Hermes
2.1 Pro setup (which was configured to always use tools), Qwen3 gives a better
baseline chat experience and only emits tool calls when it is actually helpful.
That reduces unnecessary tool traffic, avoids tool-only responses, and keeps
plain conversational replies fast and lightweight.

## Key tools and dependencies

- `astro` for the dev server, build, and routing.
- `@mlc-ai/web-llm` to run the Qwen3 model in the browser with WebGPU.
- WebLLM docs: https://webllm.mlc.ai/
- `@modelcontextprotocol/sdk` (protocol types/utilities; MCP client is custom).
- `typescript` for type checking and authoring.

## Project layout

```text
/
├── public/
├── src/
│   ├── lib/
│   │   ├── app.ts
│   │   ├── chat-engine.ts
│   │   └── mcp-client.ts
│   ├── pages/
│   │   ├── index.astro
│   │   └── oauth/callback.astro
│   └── workers/
│       └── llm.worker.ts
└── package.json
```

## Commands

| Command           | Action                                      |
| :---------------- | :------------------------------------------ |
| `npm install`     | Install dependencies                        |
| `npm run dev`     | Start dev server at `localhost:4321`        |
| `npm run build`   | Typecheck and build to `./dist/`            |
| `npm run preview` | Preview the production build locally        |
