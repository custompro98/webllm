/**
 * Lightweight MCP client for the browser using Streamable HTTP transport.
 *
 * Includes OAuth 2.0 PKCE support for servers that require authentication
 * (e.g. Cloudflare MCP servers). The flow:
 *   1. POST initialize -> if 401, start OAuth
 *   2. Discover OAuth metadata at /.well-known/oauth-authorization-server
 *   3. Dynamically register client at registration_endpoint
 *   4. Open popup for authorization_endpoint with PKCE
 *   5. Handle callback, exchange code for tokens
 *   6. Retry with Bearer token
 */

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface McpTool {
  name: string;
  description?: string;
  inputSchema?: Record<string, unknown>;
}

export interface McpToolCallResult {
  content: Array<{ type: string; text?: string; data?: string; mimeType?: string }>;
  isError?: boolean;
}

interface JsonRpcRequest {
  jsonrpc: "2.0";
  id: number;
  method: string;
  params?: Record<string, unknown>;
}

interface JsonRpcNotification {
  jsonrpc: "2.0";
  method: string;
  params?: Record<string, unknown>;
}

interface JsonRpcResponse {
  jsonrpc: "2.0";
  id: number;
  result?: unknown;
  error?: { code: number; message: string; data?: unknown };
}

interface OAuthMetadata {
  issuer: string;
  authorization_endpoint: string;
  token_endpoint: string;
  registration_endpoint?: string;
  code_challenge_methods_supported?: string[];
  response_types_supported?: string[];
}

interface OAuthTokens {
  access_token: string;
  token_type: string;
  expires_in?: number;
  refresh_token?: string;
  scope?: string;
}

interface OAuthClientRegistration {
  client_id: string;
  client_secret?: string;
  redirect_uris: string[];
}

// ---------------------------------------------------------------------------
// PKCE helpers
// ---------------------------------------------------------------------------

function generateRandomString(length: number): string {
  const array = new Uint8Array(length);
  crypto.getRandomValues(array);
  return Array.from(array, (b) => b.toString(16).padStart(2, "0")).join("").slice(0, length);
}

async function generateCodeChallenge(verifier: string): Promise<string> {
  const encoder = new TextEncoder();
  const data = encoder.encode(verifier);
  const digest = await crypto.subtle.digest("SHA-256", data.buffer as ArrayBuffer);
  return btoa(String.fromCharCode(...new Uint8Array(digest)))
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");
}

// ---------------------------------------------------------------------------
// McpClient
// ---------------------------------------------------------------------------

export class McpClient {
  private url: string;
  private sessionId: string | undefined;
  private nextId = 1;
  private accessToken: string | undefined;

  /** Callback for status updates during OAuth flow */
  onStatus?: (status: string) => void;

  constructor(url: string) {
    this.url = url;
  }

  // -- Low-level JSON-RPC helpers -------------------------------------------

  private async post(
    body: JsonRpcRequest | JsonRpcNotification,
  ): Promise<{ response: JsonRpcResponse | null; httpStatus: number }> {
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      Accept: "application/json, text/event-stream",
    };
    if (this.sessionId) {
      headers["mcp-session-id"] = this.sessionId;
    }
    if (this.accessToken) {
      headers["Authorization"] = `Bearer ${this.accessToken}`;
    }

    const res = await fetch(this.url, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
    });

    // Capture session id
    const sid = res.headers.get("mcp-session-id");
    if (sid) this.sessionId = sid;

    if (res.status === 401) {
      return { response: null, httpStatus: 401 };
    }

    if (res.status === 202) {
      return { response: null, httpStatus: 202 };
    }

    if (!res.ok) {
      const text = await res.text().catch(() => "");
      throw new Error(`MCP request failed (${res.status}): ${text}`);
    }

    const contentType = res.headers.get("content-type") ?? "";

    if (contentType.includes("application/json")) {
      return { response: (await res.json()) as JsonRpcResponse, httpStatus: res.status };
    }

    if (contentType.includes("text/event-stream")) {
      return { response: await this.readSseResponse(res), httpStatus: res.status };
    }

    throw new Error(`Unexpected content-type from MCP server: ${contentType}`);
  }

  private async readSseResponse(res: Response): Promise<JsonRpcResponse> {
    const reader = res.body!.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let result: JsonRpcResponse | null = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";

      let dataBuffer = "";
      for (const line of lines) {
        if (line.startsWith("data: ")) {
          dataBuffer += line.slice(6);
        } else if (line === "" && dataBuffer) {
          try {
            const parsed = JSON.parse(dataBuffer) as JsonRpcResponse;
            if ("id" in parsed) {
              result = parsed;
            }
          } catch {
            // Ignore non-JSON events
          }
          dataBuffer = "";
        }
      }
    }

    if (!result) {
      throw new Error("No JSON-RPC response received in SSE stream");
    }
    return result;
  }

  private request(method: string, params?: Record<string, unknown>): JsonRpcRequest {
    return { jsonrpc: "2.0", id: this.nextId++, method, params };
  }

  private notification(method: string, params?: Record<string, unknown>): JsonRpcNotification {
    return { jsonrpc: "2.0", method, params };
  }

  // -- OAuth ----------------------------------------------------------------

  private async discoverOAuthMetadata(): Promise<OAuthMetadata> {
    const serverUrl = new URL(this.url);
    const metadataUrl = `${serverUrl.origin}/.well-known/oauth-authorization-server`;

    const res = await fetch(metadataUrl);
    if (!res.ok) {
      throw new Error(`Failed to discover OAuth metadata at ${metadataUrl} (${res.status})`);
    }
    return (await res.json()) as OAuthMetadata;
  }

  private async registerClient(metadata: OAuthMetadata): Promise<OAuthClientRegistration> {
    if (!metadata.registration_endpoint) {
      throw new Error("MCP server does not support dynamic client registration");
    }

    const callbackUrl = `${window.location.origin}/oauth/callback`;

    const res = await fetch(metadata.registration_endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        client_name: "WebLLM Chat",
        redirect_uris: [callbackUrl],
        grant_types: ["authorization_code", "refresh_token"],
        response_types: ["code"],
        token_endpoint_auth_method: "none",
      }),
    });

    if (!res.ok) {
      const text = await res.text().catch(() => "");
      throw new Error(`Dynamic client registration failed (${res.status}): ${text}`);
    }

    return (await res.json()) as OAuthClientRegistration;
  }

  private async performOAuthFlow(): Promise<void> {
    this.onStatus?.("Discovering OAuth server...");
    const metadata = await this.discoverOAuthMetadata();

    this.onStatus?.("Registering client...");
    const client = await this.registerClient(metadata);

    // Generate PKCE values
    const codeVerifier = generateRandomString(64);
    const supportsS256 = metadata.code_challenge_methods_supported?.includes("S256") ?? true;
    const codeChallenge = supportsS256
      ? await generateCodeChallenge(codeVerifier)
      : codeVerifier;
    const codeChallengeMethod = supportsS256 ? "S256" : "plain";

    const state = generateRandomString(32);
    const callbackUrl = `${window.location.origin}/oauth/callback`;

    // Build authorization URL
    const authUrl = new URL(metadata.authorization_endpoint);
    authUrl.searchParams.set("response_type", "code");
    authUrl.searchParams.set("client_id", client.client_id);
    authUrl.searchParams.set("redirect_uri", callbackUrl);
    authUrl.searchParams.set("state", state);
    authUrl.searchParams.set("code_challenge", codeChallenge);
    authUrl.searchParams.set("code_challenge_method", codeChallengeMethod);

    // Open popup and wait for the authorization code
    this.onStatus?.("Waiting for authorization...");
    const code = await this.openAuthPopup(authUrl.toString(), state);

    // Exchange code for tokens
    this.onStatus?.("Exchanging code for token...");
    const tokens = await this.exchangeCodeForTokens(
      metadata.token_endpoint,
      code,
      client.client_id,
      callbackUrl,
      codeVerifier,
    );

    this.accessToken = tokens.access_token;
  }

  private openAuthPopup(authUrl: string, expectedState: string): Promise<string> {
    return new Promise((resolve, reject) => {
      const width = 600;
      const height = 700;
      const left = window.screenX + (window.outerWidth - width) / 2;
      const top = window.screenY + (window.outerHeight - height) / 2;

      const popup = window.open(
        authUrl,
        "mcp-oauth",
        `width=${width},height=${height},left=${left},top=${top},popup=1`,
      );

      if (!popup) {
        reject(new Error("Popup blocked. Please allow popups for this site."));
        return;
      }

      // Listen for the callback message from the popup
      const onMessage = (event: MessageEvent) => {
        if (event.origin !== window.location.origin) return;
        if (event.data?.type !== "oauth-callback") return;

        window.removeEventListener("message", onMessage);
        clearInterval(pollTimer);

        const { code, state, error } = event.data;

        if (error) {
          reject(new Error(`OAuth error: ${error}`));
          return;
        }

        if (state !== expectedState) {
          reject(new Error("OAuth state mismatch - possible CSRF attack"));
          return;
        }

        if (!code) {
          reject(new Error("No authorization code received"));
          return;
        }

        resolve(code);
      };

      window.addEventListener("message", onMessage);

      // Poll to detect if user closed the popup
      const pollTimer = setInterval(() => {
        if (popup.closed) {
          clearInterval(pollTimer);
          window.removeEventListener("message", onMessage);
          reject(new Error("Authorization cancelled - popup was closed"));
        }
      }, 500);
    });
  }

  private async exchangeCodeForTokens(
    tokenEndpoint: string,
    code: string,
    clientId: string,
    redirectUri: string,
    codeVerifier: string,
  ): Promise<OAuthTokens> {
    const body = new URLSearchParams({
      grant_type: "authorization_code",
      code,
      client_id: clientId,
      redirect_uri: redirectUri,
      code_verifier: codeVerifier,
    });

    const res = await fetch(tokenEndpoint, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body,
    });

    if (!res.ok) {
      const text = await res.text().catch(() => "");
      throw new Error(`Token exchange failed (${res.status}): ${text}`);
    }

    return (await res.json()) as OAuthTokens;
  }

  // -- MCP lifecycle --------------------------------------------------------

  async connect(): Promise<void> {
    const initReq = this.request("initialize", {
      protocolVersion: "2025-03-26",
      capabilities: {},
      clientInfo: { name: "webllm-chat", version: "0.1.0" },
    });

    // First attempt - may get 401
    const first = await this.post(initReq);

    if (first.httpStatus === 401) {
      // Need OAuth
      await this.performOAuthFlow();

      // Retry with token - need a fresh request id
      const retryReq = this.request("initialize", {
        protocolVersion: "2025-03-26",
        capabilities: {},
        clientInfo: { name: "webllm-chat", version: "0.1.0" },
      });
      const second = await this.post(retryReq);
      if (second.httpStatus === 401) {
        throw new Error("Authentication failed - still getting 401 after OAuth flow");
      }
      if (second.response?.error) {
        throw new Error(`MCP initialize error: ${second.response.error.message}`);
      }
    } else if (first.response?.error) {
      throw new Error(`MCP initialize error: ${first.response.error.message}`);
    }

    // Send initialized notification
    await this.post(this.notification("notifications/initialized"));
  }

  async disconnect(): Promise<void> {
    if (!this.sessionId) return;
    try {
      const headers: Record<string, string> = {};
      if (this.sessionId) {
        headers["mcp-session-id"] = this.sessionId;
      }
      if (this.accessToken) {
        headers["Authorization"] = `Bearer ${this.accessToken}`;
      }
      await fetch(this.url, { method: "DELETE", headers });
    } catch {
      // Best effort
    }
    this.sessionId = undefined;
    this.accessToken = undefined;
  }

  // -- Tool operations ------------------------------------------------------

  async listTools(): Promise<McpTool[]> {
    const { response } = await this.post(this.request("tools/list"));
    if (response?.error) {
      throw new Error(`MCP tools/list error: ${response.error.message}`);
    }
    const result = response?.result as { tools: McpTool[] } | undefined;
    return result?.tools ?? [];
  }

  async callTool(name: string, args: Record<string, unknown> = {}): Promise<McpToolCallResult> {
    const { response } = await this.post(
      this.request("tools/call", { name, arguments: args }),
    );
    if (response?.error) {
      return {
        content: [{ type: "text", text: `Error: ${response.error.message}` }],
        isError: true,
      };
    }
    return (response?.result as McpToolCallResult) ?? {
      content: [{ type: "text", text: "No result" }],
    };
  }
}
