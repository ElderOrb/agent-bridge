import { execFileSync } from "node:child_process";
import { setTimeout as sleep } from "node:timers/promises";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport, StreamableHTTPError } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  CallToolRequestSchema,
  GetPromptRequestSchema,
  ListPromptsRequestSchema,
  ListToolsRequestSchema,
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

function sharedService(): boolean {
  // Claude Code and omp launch one harness process per session (or mark it via
  // the env below). OpenCode instead runs one service process with one shared
  // MCP shim for many sessions and tags each tool call with ai.opencode/sessionID.
  return (
    process.env.CLAUDE_CODE_SESSION_ID === undefined &&
    process.env.CLAUDE_CODE_MESSAGING_SOCKET === undefined &&
    process.env.PI_TERMINAL_OWNER_PID === undefined
  );
}

function sessionOf(meta: Record<string, unknown> | undefined): string | undefined {
  const value = meta?.[OPENCODE_SESSION_META];
  return typeof value === "string" && value !== "" ? value : undefined;
}

async function runSingleAgent(config: Config, dir: string, client: string, claim: Claim): Promise<void> {
  let session = Promise.withResolvers<void>();
  let deliver: ((event: PushEvent) => Promise<void>) | undefined;
  const early: PushEvent[] = [];

  void (async () => {
    while (true) {
      try {
        for await (const event of readEvents(config, client, claim)) {
          if (event.meta.kind === "identity" || event.meta.kind === "hello") claim.resume = event.meta.id;
          if (event.meta.kind === "hello") session.resolve();
          else if (deliver === undefined) early.push(event);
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
  if (claudeSession !== undefined && startedByClaude) await linkSession(config, client, claudeSession).catch(() => {});

  let mcp = await connect(config, client);
  let reconnecting: Promise<Client> | undefined;
  const reconnect = async (): Promise<Client> => {
    for (let attempt = 1; ; attempt++) {
      await session.promise;
      try {
        return await connect(config, client);
      } catch (error) {
        if (!retryable(error) || attempt === RECONNECT_ATTEMPTS) throw error;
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

  const server = new Server(
    { name: "agent-bridge", version: VERSION },
    {
      capabilities: { tools: {}, prompts: {}, experimental: { "claude/channel": {} } },
      instructions: mcp.getInstructions(),
    },
  );
  server.setRequestHandler(ListToolsRequestSchema, (request) => forward((c) => c.listTools(request.params)));
  server.setRequestHandler(CallToolRequestSchema, (request) =>
    forward((c) => c.callTool(request.params, undefined, { timeout: (config.waitCapSeconds + 10) * 1000 })),
  );
  server.setRequestHandler(ListPromptsRequestSchema, (request) => forward((c) => c.listPrompts(request.params)));
  server.setRequestHandler(GetPromptRequestSchema, (request) => forward((c) => c.getPrompt(request.params)));
  await server.connect(new StdioServerTransport());

  deliver = (event) => server.notification({ method: "notifications/claude/channel", params: event });
  for (const event of early.splice(0)) await deliver(event);
}

async function runSharedService(config: Config, dir: string, base: string): Promise<void> {
  let catalog = await connect(config, base, true);
  let catalogReconnect: Promise<Client> | undefined;
  const forwardCatalog = async <T>(request: (mcp: Client) => Promise<T>): Promise<T> => {
    try {
      return await request(catalog);
    } catch (error) {
      if (!retryable(error)) throw error;
      if (connectionRefused(error)) await ensureDaemon(config, dir).catch(() => {});
      catalogReconnect ??= connect(config, base, true).finally(() => {
        catalogReconnect = undefined;
      });
      catalog = await catalogReconnect;
      return request(catalog);
    }
  };

  const sessions = new Map<string, Promise<Client>>();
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
  const connection = (sessionID: string): Promise<Client> => {
    const client = sessionClient(base, sessionID);
    let pending = sessions.get(client);
    if (pending === undefined) {
      pending = connectSession(client);
      sessions.set(client, pending);
      void pending.catch(() => {
        if (sessions.get(client) === pending) sessions.delete(client);
      });
    }
    return pending;
  };
  const forwardSession = async <T>(sessionID: string, request: (mcp: Client) => Promise<T>): Promise<T> => {
    const client = sessionClient(base, sessionID);
    for (let attempt = 1; ; attempt++) {
      try {
        return await request(await connection(sessionID));
      } catch (error) {
        const pending = sessions.get(client);
        if (pending !== undefined) {
          sessions.delete(client);
          void pending.then((mcp) => mcp.close()).catch(() => {});
        }
        if (!retryable(error) || attempt >= 2) throw error;
        if (connectionRefused(error)) await ensureDaemon(config, dir).catch(() => {});
        await sleep(250);
      }
    }
  };

  const server = new Server(
    { name: "agent-bridge", version: VERSION },
    {
      capabilities: { tools: {}, prompts: {} },
      instructions: catalog.getInstructions(),
    },
  );
  server.setRequestHandler(ListToolsRequestSchema, (request) => forwardCatalog((c) => c.listTools(request.params)));
  server.setRequestHandler(CallToolRequestSchema, (request) => {
    const sessionID = sessionOf(request.params._meta as Record<string, unknown> | undefined);
    if (sessionID === undefined) throw new Error("agent-bridge needs the session id in ai.opencode/sessionID");
    return forwardSession(sessionID, (c) => c.callTool(request.params, undefined, { timeout: (config.waitCapSeconds + 10) * 1000 }));
  });
  server.setRequestHandler(ListPromptsRequestSchema, (request) => forwardCatalog((c) => c.listPrompts(request.params)));
  server.setRequestHandler(GetPromptRequestSchema, (request) => {
    const sessionID = sessionOf((request.params as { _meta?: Record<string, unknown> })._meta);
    return sessionID === undefined
      ? forwardCatalog((c) => c.getPrompt(request.params))
      : forwardSession(sessionID, (c) => c.getPrompt(request.params));
  });
  await server.connect(new StdioServerTransport());
}

export async function runStdioShim(name: string | undefined, dir: string): Promise<void> {
  process.stdin.on("end", () => process.exit(0));
  const config = await ensureSetup(dir);
  const client = owningClient();
  const claim: Claim = { folder: folderName(), ...(name === undefined ? {} : { name }) };

  await ensureDaemon(config, dir);
  if (sharedService()) await runSharedService(config, dir, client);
  else await runSingleAgent(config, dir, client, claim);
}
