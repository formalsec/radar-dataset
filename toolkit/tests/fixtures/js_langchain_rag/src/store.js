import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { SupabaseVectorStore } from "@langchain/community/vectorstores/supabase";
import { OpenAIEmbeddings } from "@langchain/openai";
import { createClient } from "@supabase/supabase-js";

const embeddings = new OpenAIEmbeddings();
const supabase = createClient(process.env.SUPABASE_URL, process.env.SUPABASE_KEY);

export const vectorStore = new SupabaseVectorStore(embeddings, {
  client: supabase,
  tableName: "documents",
});

export const scratch = new MemoryVectorStore(embeddings);

export async function ingest(docs) {
  await vectorStore.addDocuments(docs);
}
