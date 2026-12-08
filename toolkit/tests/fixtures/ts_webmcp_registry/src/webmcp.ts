// WebMCP: a tool object registered with provider.registerTool(...)
const openBrief = {
  name: "open_brief",
  description: "Open the brief for a country",
  inputSchema: { type: "object", properties: { country: { type: "string" } } },
  execute: async ({ country }: { country: string }) => ({ country }),
};

export function register(provider: any) {
  provider.registerTool(openBrief);
}
