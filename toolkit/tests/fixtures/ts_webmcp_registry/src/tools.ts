// A plain-object MCP tool registry assembled from per-category arrays
export const CACHE_TOOLS = [
  { name: "cache_get", description: "Read a cache key", inputSchema: { type: "object" } },
];
export const RPC_TOOLS = [
  { name: "rpc_call", description: "Call an RPC method", inputSchema: { type: "object" } },
];
export const TOOL_REGISTRY = [...CACHE_TOOLS, ...RPC_TOOLS];
