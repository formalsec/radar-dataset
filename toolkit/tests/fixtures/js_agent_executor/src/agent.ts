import { AgentExecutor, createOpenAIToolsAgent } from "langchain/agents";
import { ChatOpenAI } from "@langchain/openai";
import { DynamicTool } from "@langchain/core/tools";

const clock = new DynamicTool({
  name: "clock",
  description: "Current time",
  func: async () => new Date().toISOString(),
});

const llm = new ChatOpenAI({ model: "gpt-4o" });
const agent = await createOpenAIToolsAgent({ llm, tools: [clock], prompt: undefined as any });

// One agent: the executor only runs the agent created above.
export const executor = new AgentExecutor({ agent, tools: [clock] });

// A second, unrelated executor whose agent option is not a known agent.
export function wrap(other: unknown) {
  return new AgentExecutor({ agent: other as any, tools: [] });
}
