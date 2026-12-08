import { tool } from "@langchain/core/tools";
import { ChatOpenAI } from "@langchain/openai";
import { createReactAgent } from "@langchain/langgraph/prebuilt";
import { z } from "zod";
import { vectorStore } from "./store.js";

const retriever = vectorStore.asRetriever(4);

const searchDocs = tool(
  async ({ query }) => {
    const docs = await retriever.invoke(query);
    return docs.map((d) => d.pageContent).join("\n");
  },
  { name: "search_docs", description: "Search docs", schema: z.object({ query: z.string() }) },
);

const similar = tool(
  async ({ query }) => JSON.stringify(await vectorStore.similaritySearch(query, 2)),
  { name: "similar", description: "Similarity search", schema: z.object({ query: z.string() }) },
);

const llm = new ChatOpenAI({ model: "gpt-4o" });
const modelWithTools = llm.bindTools([searchDocs, similar]);

export const agent = createReactAgent({ llm, tools: [searchDocs, similar] });

export async function main() {
  await searchDocs.invoke({ query: "hello" });
  await agent.invoke({ messages: [{ role: "user", content: "hi" }] });
  return modelWithTools;
}
