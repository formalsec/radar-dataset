"""Hand-rolled agent: no framework, raw OpenAI tool-calling loop."""
import json

from openai import OpenAI

client = OpenAI()

TOOLS = [{
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
}]


def read_file(path):
    with open(path) as f:
        return f.read()


class FileAgent:
    def __init__(self):
        self.messages = []

    def run(self, prompt):
        self.messages.append({"role": "user", "content": prompt})
        while True:
            resp = client.chat.completions.create(model="gpt-4o", messages=self.messages, tools=TOOLS)
            msg = resp.choices[0].message
            if not msg.tool_calls:
                return msg.content
            self.messages.append(msg)
            for call in msg.tool_calls:
                args = json.loads(call.function.arguments)
                out = read_file(**args)
                self.messages.append({"role": "tool", "tool_call_id": call.id, "content": out})


if __name__ == "__main__":
    print(FileAgent().run("read README.md"))
