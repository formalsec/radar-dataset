// Request bodies written straight to a vector store are flagged; the
// zod-parsed one is not (zod's `.parse(` counts because zod is imported,
// rag.toml [javascript.validator_imports]). JSON.parse is not validation.
import express from "express";
import { z } from "zod";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { OpenAIEmbeddings } from "@langchain/openai";

const store = new MemoryVectorStore(new OpenAIEmbeddings());
const Doc = z.object({ pageContent: z.string(), metadata: z.record(z.string()) });
const app = express();

app.post("/ingest", async (req, res) => {
  await store.addDocuments(req.body.docs);
  res.sendStatus(204);
});

app.post("/ingest-parsed", async (req, res) => {
  const docs = Doc.array().parse(req.body.docs);
  await store.addDocuments(docs);
  res.sendStatus(204);
});

app.post("/ingest-json", async (req, res) => {
  const docs = JSON.parse(req.body.raw);
  /* validated upstream (a comment, so it does not count) */
  await store.addDocuments(docs);
  res.sendStatus(204);
});

app.get("/search", async (req, res) => {
  res.json(await store.similaritySearch(String(req.query.q), 3));
});
