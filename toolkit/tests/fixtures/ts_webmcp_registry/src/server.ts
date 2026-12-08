// The registry only counts because an MCP tools/list handler serves it
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import { TOOL_REGISTRY } from "./tools";

const server = new Server({ name: "registry", version: "1.0.0" }, { capabilities: { tools: {} } });

server.setRequestHandler(ListToolsRequestSchema, async () => ({ tools: TOOL_REGISTRY }));
