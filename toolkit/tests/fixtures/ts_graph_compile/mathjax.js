// Third-party code with its own addNode/compile and no graph import: no agents.
function build(t) {
  t.configuration.addNode("node", 1);
  t.addNode("x", 2);
  return t.compile();
}
