// `.compile()` on a LangGraph graph: one agent per graph.
import { StateGraph, MessagesAnnotation } from "@langchain/langgraph";

export function build(builder: any) {
  // a builder handed in: `.addNode(` makes it a graph
  builder.addNode("tools", (s: any) => s);
  return builder.compile();
}

const template = Handlebars.compile("{{x}}"); // not an agent
