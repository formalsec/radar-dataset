import { generateText, tool } from "ai";
import { openai } from "@ai-sdk/openai";
import { z } from "zod";

const calculator = tool({
  description: "Add two numbers",
  parameters: z.object({ a: z.number(), b: z.number() }),
  execute: async ({ a, b }) => a + b,
});

export async function answer(prompt: string): Promise<string> {
  const { text } = await generateText({
    model: openai("gpt-4o"),
    tools: { calculator },
    maxSteps: 3,
    prompt,
  });
  return text;
}
