import {
  CreateWebWorkerMLCEngine,
  type MLCEngineInterface,
  type ChatCompletionMessageParam,
} from "@mlc-ai/web-llm";
import { McpClient, type McpTool, type McpToolCallResult } from "./mcp-client";

// ---------------------------------------------------------------------------
// Types for the UI callback
// ---------------------------------------------------------------------------

export type MessageRole = "system" | "user" | "assistant" | "tool";

export interface ChatMessage {
  role: MessageRole;
  content: string;
  toolCalls?: Array<{
    id: string;
    name: string;
    arguments: string;
  }>;
  toolCallId?: string;
  name?: string;
  isError?: boolean;
}

export interface InitProgress {
  text: string;
  progress: number; // 0-1
}

export interface ChatEngineCallbacks {
  onInitProgress: (p: InitProgress) => void;
  onMessageUpdate: (messages: ChatMessage[]) => void;
  onGenerating: (isGenerating: boolean) => void;
  onError: (error: string) => void;
  onMcpStatus: (status: string) => void;
  onToolCall: (name: string, args: Record<string, unknown>) => void;
  onToolResult: (name: string, result: string, isError: boolean) => void;
}

// ---------------------------------------------------------------------------
// Qwen3 tool-call parsing helpers
// ---------------------------------------------------------------------------

interface ParsedToolCall {
  name: string;
  arguments: Record<string, unknown>;
}

/** Extract all <tool_call>...</tool_call> blocks from model output. */
function parseToolCalls(text: string): ParsedToolCall[] {
  const results: ParsedToolCall[] = [];
  const regex = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/g;
  let match: RegExpExecArray | null;

  while ((match = regex.exec(text)) !== null) {
    try {
      const parsed = JSON.parse(match[1]);
      if (parsed.name && typeof parsed.name === "string") {
        results.push({
          name: parsed.name,
          arguments: parsed.arguments ?? {},
        });
      }
    } catch {
      // Malformed JSON inside tool_call — skip
    }
  }

  return results;
}

/** Strip <think>...</think> blocks from model output. */
function stripThinking(text: string): string {
  return text.replace(/<think>[\s\S]*?<\/think>/g, "").trim();
}

/** Strip <tool_call>...</tool_call> blocks from model output to get the "text-only" part. */
function stripToolCalls(text: string): string {
  return text.replace(/<tool_call>[\s\S]*?<\/tool_call>/g, "").trim();
}

/**
 * Build the Qwen3-format system prompt section that describes available tools.
 * This follows Qwen3's native chat template exactly.
 */
function buildToolSystemPrompt(tools: McpTool[]): string {
  if (tools.length === 0) {
    return "You are a helpful assistant. Be concise and helpful.";
  }

  const toolDefs = tools.map((t) =>
    JSON.stringify({
      type: "function",
      function: {
        name: t.name,
        description: t.description ?? "",
        parameters: t.inputSchema ?? { type: "object", properties: {} },
      },
    })
  );

  return `You are a helpful assistant. Be concise and helpful.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
${toolDefs.join("\n")}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>`;
}

// ---------------------------------------------------------------------------
// ChatEngine
// ---------------------------------------------------------------------------

const MODEL_ID = "Qwen3-8B-q4f16_1-MLC";

export class ChatEngine {
  private engine: MLCEngineInterface | null = null;
  private mcpClient: McpClient | null = null;
  private mcpTools: McpTool[] = [];
  private messages: ChatMessage[] = [];
  private cb: ChatEngineCallbacks;
  private generating = false;

  constructor(callbacks: ChatEngineCallbacks) {
    this.cb = callbacks;
  }

  // -- Initialization -------------------------------------------------------

  async init(): Promise<void> {
    this.cb.onInitProgress({ text: "Loading model...", progress: 0 });

    const worker = new Worker(
      new URL("../workers/llm.worker.ts", import.meta.url),
      { type: "module" }
    );

    this.engine = await CreateWebWorkerMLCEngine(
      worker,
      MODEL_ID,
      {
        initProgressCallback: (report) => {
          this.cb.onInitProgress({
            text: report.text,
            progress: report.progress,
          });
        },
      },
      {
        // Qwen3-8B supports 32768 natively. Use 16384 to keep memory usage
        // reasonable while still leaving plenty of room for multi-turn + tools.
        context_window_size: 16384,
      },
    );

    this.cb.onInitProgress({ text: "Model ready!", progress: 1 });
  }

  // -- MCP connection -------------------------------------------------------

  async connectMcp(serverUrl: string): Promise<void> {
    this.cb.onMcpStatus("Connecting...");
    try {
      this.mcpClient = new McpClient(serverUrl);
      this.mcpClient.onStatus = (status) => this.cb.onMcpStatus(status);
      await this.mcpClient.connect();

      this.mcpTools = await this.mcpClient.listTools();
      this.cb.onMcpStatus(
        `Connected (${this.mcpTools.length} tool${this.mcpTools.length === 1 ? "" : "s"})`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.cb.onMcpStatus(`Error: ${msg}`);
      this.mcpClient = null;
      this.mcpTools = [];
      throw err;
    }
  }

  async disconnectMcp(): Promise<void> {
    await this.mcpClient?.disconnect();
    this.mcpClient = null;
    this.mcpTools = [];
    this.cb.onMcpStatus("Disconnected");
  }

  // -- Chat -----------------------------------------------------------------

  async send(userMessage: string): Promise<void> {
    if (!this.engine) {
      this.cb.onError("Model not loaded yet.");
      return;
    }
    if (this.generating) return;

    this.generating = true;
    this.cb.onGenerating(true);

    // Add user message. Append /no_think to suppress Qwen3's thinking mode
    // for faster, more predictable responses.
    this.messages.push({ role: "user", content: userMessage });
    this.cb.onMessageUpdate([...this.messages]);

    try {
      await this.runCompletionLoop();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.cb.onError(msg);
    } finally {
      this.generating = false;
      this.cb.onGenerating(false);
    }
  }

  /**
   * Run the completion loop. The model may output <tool_call> blocks which we
   * parse, execute via MCP, and feed back as <tool_response> in the next
   * turn. We loop until the model produces a plain text response (no tool
   * calls) or we hit MAX_ROUNDS.
   */
  private async runCompletionLoop(): Promise<void> {
    const MAX_ROUNDS = 10;

    for (let round = 0; round < MAX_ROUNDS; round++) {
      const apiMessages = this.buildApiMessages();

      // Add placeholder for assistant response
      this.messages.push({ role: "assistant", content: "" });
      const assistantIdx = this.messages.length - 1;
      this.cb.onMessageUpdate([...this.messages]);

      // Stream completion — NO tools parameter, just plain text generation
      const chunks = await this.engine!.chat.completions.create({
        messages: apiMessages,
        temperature: 0.7,
        stream: true,
        stream_options: { include_usage: true },
      });

      let rawContent = "";

      for await (const chunk of chunks) {
        const delta = chunk.choices[0]?.delta;
        if (!delta) continue;

        if (delta.content) {
          rawContent += delta.content;
          // Show content to user, stripping <think> blocks in real-time
          const displayContent = stripThinking(rawContent);
          this.messages[assistantIdx].content = displayContent;
          this.cb.onMessageUpdate([...this.messages]);
        }
      }

      // Final processing of the complete output
      const cleaned = stripThinking(rawContent);
      const toolCalls = parseToolCalls(cleaned);
      const textContent = stripToolCalls(cleaned);

      // Update assistant message with final content
      this.messages[assistantIdx].content = textContent;

      if (toolCalls.length > 0) {
        // Store parsed tool calls for display
        this.messages[assistantIdx].toolCalls = toolCalls.map((tc, i) => ({
          id: `call_${round}_${i}`,
          name: tc.name,
          arguments: JSON.stringify(tc.arguments),
        }));
      }
      this.cb.onMessageUpdate([...this.messages]);

      // If no tool calls, we're done — model gave a plain text answer
      if (toolCalls.length === 0) return;

      // Execute tool calls via MCP
      if (!this.mcpClient) {
        this.messages.push({
          role: "assistant",
          content: "(Tool calls requested but no MCP server is connected.)",
        });
        this.cb.onMessageUpdate([...this.messages]);
        return;
      }

      for (const tc of toolCalls) {
        this.cb.onMcpStatus(`Calling tool: ${tc.name}...`);
        this.cb.onToolCall(tc.name, tc.arguments);

        let result: McpToolCallResult;
        try {
          result = await this.mcpClient.callTool(tc.name, tc.arguments);
        } catch (err) {
          result = {
            content: [{ type: "text", text: `Error calling tool: ${err}` }],
            isError: true,
          };
        }

        const resultText = result.content
          .map((c) => c.text ?? "[non-text content]")
          .join("\n");

        this.cb.onToolResult(tc.name, resultText, result.isError ?? false);

        // Store as a "tool" message for UI display
        this.messages.push({
          role: "tool",
          content: resultText,
          toolCallId: `call_${round}_${toolCalls.indexOf(tc)}`,
          name: tc.name,
          isError: result.isError ?? false,
        });
        this.cb.onMessageUpdate([...this.messages]);
      }

      this.cb.onMcpStatus(
        `Connected (${this.mcpTools.length} tool${this.mcpTools.length === 1 ? "" : "s"})`
      );

      // Loop continues — next iteration builds messages with tool results
      // formatted as <tool_response> blocks that Qwen3 expects.
    }
  }

  /**
   * Build the message array for the WebLLM API call. We use a custom system
   * prompt with Qwen3's native tool format, and convert our internal tool
   * result messages into the <tool_response> format Qwen3 expects (wrapped
   * in a user message after the assistant's tool call).
   */
  private buildApiMessages(): ChatCompletionMessageParam[] {
    const msgs: ChatCompletionMessageParam[] = [];

    // System prompt always included — contains tool definitions when available
    msgs.push({
      role: "system",
      content: buildToolSystemPrompt(this.mcpTools),
    });

    for (let i = 0; i < this.messages.length; i++) {
      const m = this.messages[i];

      if (m.role === "user") {
        msgs.push({ role: "user", content: m.content + "\n/no_think" });
      } else if (m.role === "assistant") {
        // Reconstruct the assistant message with <tool_call> blocks so the
        // model sees its own output format consistently in conversation history.
        let assistantContent = m.content;
        if (m.toolCalls && m.toolCalls.length > 0) {
          for (const tc of m.toolCalls) {
            let args: Record<string, unknown> = {};
            try {
              args = JSON.parse(tc.arguments);
            } catch {
              args = {};
            }
            assistantContent += `\n<tool_call>\n${JSON.stringify({ name: tc.name, arguments: args })}\n</tool_call>`;
          }
        }
        msgs.push({ role: "assistant", content: assistantContent });
      } else if (m.role === "tool") {
        // Qwen3 expects tool results as user messages with <tool_response> tags.
        // Group consecutive tool messages into one user message.
        // Check if the previous API message was already a tool_response user msg
        const toolResponseContent = `<tool_response>\n${m.content}\n</tool_response>`;

        // Look at the previous message in the API array
        const lastMsg = msgs[msgs.length - 1];
        if (lastMsg && lastMsg.role === "user" && typeof lastMsg.content === "string" && lastMsg.content.startsWith("<tool_response>")) {
          // Append to existing tool response user message
          lastMsg.content += `\n${toolResponseContent}`;
        } else {
          msgs.push({ role: "user", content: toolResponseContent });
        }
      }
    }

    return msgs;
  }

  // -- Cleanup --------------------------------------------------------------

  reset(): void {
    this.messages = [];
    this.cb.onMessageUpdate([]);
  }
}
