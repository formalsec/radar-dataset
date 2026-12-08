// Jest test directory: never scanned.
import { Agent } from "@mastra/core/agent";
import { createTool } from "@mastra/core/tools";
import { openai } from "@ai-sdk/openai";

const fakeTool = createTool({ id: "fake", description: "x", execute: async () => 1 });
export const testAgent = new Agent({ name: "test", instructions: "x", model: openai("gpt-4o"), tools: { fakeTool } });
