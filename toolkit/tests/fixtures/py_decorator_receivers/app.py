"""Tool decorators on a variable, confirmed by the import of what created it."""
from browser_use import Agent as BrowserAgent
from browser_use import Controller
from pydantic_ai import Agent, RunContext

support = Agent("openai:gpt-4o", system_prompt="Help the user.")


@support.tool
def balance(ctx: RunContext[int]) -> float:
    return 42.0


@support.tool_plain
def roll() -> int:
    return 4


controller = Controller()


@controller.action("Save a page")
def save_page(url: str) -> str:
    return url


browser = BrowserAgent(task="find docs", llm=None, controller=controller)


class Notes:
    def tool(self, fn):
        return fn


notes = Notes()


@notes.tool  # local class, not a framework: must not be confirmed
def scribble() -> str:
    return "x"
