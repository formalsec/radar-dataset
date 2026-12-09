// Tools the scanner cannot list statically. A list it cannot resolve keeps
// the binding but is recorded as `...name`, not as a tool; a single
// unresolved element is still a tool, named after its variable.
import { Agent } from "@mastra/core/agent";
import { createTool } from "@mastra/core/tools";
import { openai } from "@ai-sdk/openai";
import { loadMcpTools, makeSearchTool } from "./registry";

const clockTool = createTool({ id: "clock", description: "Current time", execute: async () => new Date() });
const searchTool = makeSearchTool();

// the list is a parameter: one binding, no tool names
export function buildAgent(tools) {
  return new Agent({ name: "param", instructions: "x", model: openai("gpt-4o"), tools });
}

// a list built at runtime, spread into a literal next to a known tool
export async function buildMcpAgent() {
  const mcpTools = await loadMcpTools();
  return new Agent({ name: "mcp", instructions: "x", model: openai("gpt-4o"),
                     tools: { ...mcpTools, clockTool } });
}

// an element whose value is unknown is still one tool
export const searchAgent = new Agent({ name: "search", instructions: "x", model: openai("gpt-4o"),
                                       tools: { searchTool } });
