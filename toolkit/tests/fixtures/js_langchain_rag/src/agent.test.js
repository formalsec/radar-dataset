// Colocated test files are excluded from the scan entirely.
import { createReactAgent } from "@langchain/langgraph/prebuilt";

const fake = createReactAgent({ llm: null, tools: [] });
