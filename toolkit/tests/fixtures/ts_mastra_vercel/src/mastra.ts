import { Agent } from "@mastra/core/agent";
import { createTool } from "@mastra/core/tools";
import { openai } from "@ai-sdk/openai";
import { z } from "zod";

export const weatherTool = createTool({
  id: "get-weather",
  description: "Get the weather",
  inputSchema: z.object({ city: z.string() }),
  execute: async ({ context }) => ({ forecast: `sunny in ${context.city}` }),
});

export const weatherAgent = new Agent({
  name: "Weather Agent",
  instructions: "Answer weather questions.",
  model: openai("gpt-4o"),
  tools: { weatherTool },
});
