"""AutoGen 0.4+ API: autogen_agentchat / autogen_core / autogen_ext packages."""
import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core.tools import FunctionTool
from autogen_ext.models.openai import OpenAIChatCompletionClient


async def get_weather(city: str) -> str:
    return f"sunny in {city}"


weather_tool = FunctionTool(get_weather, description="Weather lookup")
model = OpenAIChatCompletionClient(model="gpt-4o")

planner = AssistantAgent("planner", model_client=model)
helper = AssistantAgent("helper", model_client=model, tools=[weather_tool])
team = RoundRobinGroupChat([planner, helper])

if __name__ == "__main__":
    asyncio.run(team.run(task="weather in Lisbon?"))
