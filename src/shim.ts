import { execFileSync } from "node:child_process";
import { setTimeout as sleep } from "node:timers/promises";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport, StreamableHTTPError } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  CallToolRequestSchema,
  GetPromptRequestSchema,
  InitializeRequestSchema,
  LATEST_PROTOCOL_VERSION,
  ListPromptsRequestSchema,
  ListToolsRequestSchema,
  SUPPORTED_PROTOCOL_VERSIONS,
} from "@modelcontextprotocol/sdk/types.js";
import { ensureSetup, folderName, VERSION, type Config } from "./config.js";
import { CLIENT_HEADER, linkSession, OPENCODE_SESSION_META, readEvents, sessionClient, type Claim, type PushEvent } from "./events.js";
import { connectionRefused, ensureDaemon } from "./launch.js";

const SESSION_TIMEOUT_MS = 15_000;
const RECONNECT_ATTEMPTS = 30;

function retryable(error: unknown): boolean {
  return connectionRefused(error) || (error instanceof StreamableHTTPError && error.code === 409);
}

async function connect(config: Config, client: string, catalog = false): Promise<Client> {
  const url = new URL(`http://127.0.0.1:${config.mcpPort}/mcp`);
  if (catalog) url.searchParams.set("catalog", "1");
  const mcp = new Client({ name: "agent-bridge-stdio", version: VERSION });
  await mcp.connect(
    new StreamableHTTPClientTransport(url, {
      requestInit: { headers: { authorization: `Bearer ${config.adminToken}`, [CLIENT_HEADER]: client } },
    }),
  );
  return mcp;
}

function owningClient(): string {
  const owner = process.env.PI_TERMINAL_OWNER_PID;
  if (owner === undefined) return String(process.ppid);
  try {
    const parent = execFileSync("ps", ["-o", "args=", "-p", String(process.ppid)], { encoding: "utf8" });
    return parent.includes("__omp_worker_daemon") ? owner : String(process.ppid);
  } catch {
    return String(process.ppid);
  }
}

function sessionOf(meta: Record<string, unknown> | undefined): string | undefined {
  const value = meta?.[OPENCODE_SESSION_META];
  return typeof value === "string" && value !== "" ? value : undefined;
}

interface SingleAgent {
  forward<T>(request: (mcp: Client) => Promise<T>): Promise<T>;
  instructions: string | undefined;
}

export async function runStdioShim(name: string | undefined, dir: string): Promise<void> {
  process.stdin.on("end", () => process.exit(0));
  const config = await ensureSetup(dir);
  const base = owningClient();
  const claim: Claim = { folder: folderName(), ...(name === undefined ? {} : { name }) };
  await ensureDaemon(config, dir);

  let mode: "single" | "shared" | undefined;
  let single: SingleAgent | undefined;
  let startingSingle: Promise<SingleAgent> | undefined;
  let catalog: Client | undefined;
  let catalogConnecting: Promise<Client> | undefined;
  let initialized = false;
  let flushing = false;
  let deliver: ((event: PushEvent) => Promise<void>) | undefined;
  const early: PushEvent[] = [];

  const capabilities = { tools: {}, prompts: {}, experimental: { "claude/channel": {} } };
  const server = new Server({ name: "agent-bridge", version: VERSION }, { capabilities });

  const flush = () => {
    if (!initialized || single === undefined || deliver !== undefined || flushing) return;
    const send = (event: PushEvent) => server.notification({ method: "notifications/claude/channel", params: event });
    flushing = true;
    void (async () => {
      try {
        while (early.length > 0) await send(early.shift()!);
      } finally {
        flushing = false;
        deliver = send;
      }
    })().catch(() => {});
  };

  const startSingle = (): Promise<SingleAgent> => {
    if (startingSingle !== undefined) return startingSingle;
    startingSingle = (async () => {
      let session = Promise.withResolvers<void>();
      void (async () => {
        while (true) {
          try {
            for await (const event of readEvents(config, base, claim)) {
              if (event.meta.kind === "identity" || event.meta.kind === "hello") claim.resume = event.meta.id;
              if (event.meta.kind === "hello") session.resolve();
              else if (deliver === undefined || flushing) early.push(event);
              else await deliver(event);
            }
          } catch (error) {
            if (connectionRefused(error)) await ensureDaemon(config, dir).catch(() => {});
          }
          session = Promise.withResolvers<void>();
          await sleep(1000);
        }
      })();
      const opened = await Promise.race([session.promise.then(() => true), sleep(SESSION_TIMEOUT_MS, false)]);
      if (!opened) throw new Error("the agent-bridge daemon did not open a session for this agent");
      const claudeSession = process.env.CLAUDE_CODE_SESSION_ID;
      const startedByClaude = process.env.CLAUDE_CODE_MESSAGING_SOCKET?.endsWith(`/${process.ppid}.sock`) === true;
      if (claudeSession !== undefined && startedByClaude) await linkSession(config, base, claudeSession).catch(() => {});

      let mcp = await connect(config, base);
      let reconnecting: Promise<Client> | undefined;
      const reconnect = async (): Promise<Client> => {
        for (let attempt = 1; ; attempt++) {
          await session.promise;
          try {
            return await connect(config, base);
          } catch (error) {
            if (!retryable(error) || attempt >= RECONNECT_ATTEMPTS) throw error;
            await sleep(500);
          }
        }
      };
      const forward = async <T>(request: (mcp: Client) => Promise<T>): Promise<T> => {
        try {
          return await request(mcp);
        } catch (error) {
          if (!retryable(error)) throw error;
          reconnecting ??= reconnect().finally(() => {
            reconnecting = undefined;
          });
          mcp = await reconnecting;
          return request(mcp);
        }
      };
      const agent: SingleAgent = { forward, instructions: mcp.getInstructions() };
      single = agent;
      flush();
      return agent;
    })();
    void startingSingle.catch(() => {
      startingSingle = undefined;
    });
    return startingSingle;
  };

  const singleAgent = (): SingleAgent => {
    if (single === undefined) throw new Error("agent-bridge was called before initialization");
    return single;
  };

  const catalogConnection = (): Promise<Client> => {
    if (catalog !== undefined) return Promise.resolve(catalog);
    if (catalogConnecting === undefined) {
      catalogConnecting = connect(config, base, true)
        .then((mcp) => {
          catalog = mcp;
          return mcp;
        })
        .finally(() => {
          catalogConnecting = undefined;
        });
    }
    return catalogConnecting;
  };
  const forwardCatalog = async <T>(request: (mcp: Client) => Promise<T>): Promise<T> => {
    for (let attempt = 1; ; attempt++) {
      try {
        return await request(await catalogConnection());
      } catch (error) {
        if (!retryable(error) || attempt >= 2) throw error;
        catalog = undefined;
        if (connectionRefused(error)) await ensureDaemon(config, dir).catch(() => {});
        await sleep(250);
      }
    }
  };

  const connectSession = async (client: string): Promise<Client> => {
    for (let attempt = 1; ; attempt++) {
      try {
        return await connect(config, client);
      } catch (error) {
        if (!retryable(error) || attempt >= RECONNECT_ATTEMPTS) throw error;
        if (connectionRefused(error)) await ensureDaemon(config, dir).catch(() => {});
        await sleep(500);
      }
    }
  };
  const forwardSession = async <T>(sessionID: string, request: (mcp: Client) => Promise<T>): Promise<T> => {
    const client = sessionClient(base, sessionID);
    for (let attempt = 1; ; attempt++) {
      let mcp: Client | undefined;
      try {
        mcp = await connectSession(client);
        return await request(mcp);
      } catch (error) {
        if (!retryable(error) || attempt >= 2) throw error;
        if (connectionRefused(error)) await ensureDaemon(config, dir).catch(() => {});
        await sleep(250);
      } finally {
        await mcp?.close().catch(() => {});
      }
    }
  };

  server.setRequestHandler(InitializeRequestSchema, async (request) => {
    mode = request.params.clientInfo.name === "opencode" ? "shared" : "single";
    const instructions = mode === "shared" ? (await catalogConnection()).getInstructions() : (await startSingle()).instructions;
    const internals = server as unknown as { _clientCapabilities?: unknown; _clientVersion?: unknown };
    internals._clientCapabilities = request.params.capabilities;
    internals._clientVersion = request.params.clientInfo;
    const requested = request.params.protocolVersion;
    const protocolVersion = SUPPORTED_PROTOCOL_VERSIONS.includes(requested) ? requested : LATEST_PROTOCOL_VERSION;
    return {
      protocolVersion,
      capabilities,
      serverInfo: { name: "agent-bridge", version: VERSION },
      ...(instructions === undefined ? {} : { instructions }),
    };
  });
  server.oninitialized = () => {
    initialized = true;
    flush();
  };
  server.setRequestHandler(ListToolsRequestSchema, (request) =>
    mode === "shared"
      ? forwardCatalog((c) => c.listTools(request.params))
      : singleAgent().forward((c) => c.listTools(request.params)),
  );
  server.setRequestHandler(CallToolRequestSchema, (request) => {
    const call = (c: Client) => c.callTool(request.params, undefined, { timeout: (config.waitCapSeconds + 10) * 1000 });
    if (mode !== "shared") return singleAgent().forward(call);
    const sessionID = sessionOf(request.params._meta as Record<string, unknown> | undefined);
    if (sessionID === undefined) return startSingle().then((agent) => agent.forward(call));
    return forwardSession(sessionID, call);
  });
  server.setRequestHandler(ListPromptsRequestSchema, (request) =>
    mode === "shared"
      ? forwardCatalog((c) => c.listPrompts(request.params))
      : singleAgent().forward((c) => c.listPrompts(request.params)),
  );
  server.setRequestHandler(GetPromptRequestSchema, (request) => {
    const get = (c: Client) => c.getPrompt(request.params);
    if (mode !== "shared") return singleAgent().forward(get);
    const sessionID = sessionOf((request.params as { _meta?: Record<string, unknown> })._meta);
    if (sessionID === undefined) return startSingle().then((agent) => agent.forward(get));
    return forwardSession(sessionID, get);
  });
  await server.connect(new StdioServerTransport());
}
