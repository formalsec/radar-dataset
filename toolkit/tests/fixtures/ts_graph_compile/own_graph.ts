// A project's own StateGraph runtime: still an agent graph.
import { StateGraph } from "./StateGraph.js";

export function create(config: any) {
  const graph = new StateGraph<any>({ name: config.name });
  graph.addNode("agent", {});
  return graph.compile();
}
