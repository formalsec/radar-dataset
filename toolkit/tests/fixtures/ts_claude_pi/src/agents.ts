// Claude Agent SDK and Pi agents are plain function calls, so they only
// count when the name is imported from their packages.
import { query } from "@anthropic-ai/claude-agent-sdk";
import * as pi from "@mariozechner/pi-coding-agent";
import { query as dbQuery } from "./db";

export async function review(prompt: string) {
  for await (const message of query({ prompt, options: { maxTurns: 3 } })) {
    console.log(message);
  }
}

export async function code() {
  const session = await pi.createAgentSession({ cwd: "." });
  return session;
}

// same name, different package: not an agent
export const rows = dbQuery("select 1");
