import autogen
from autogen import AssistantAgent, UserProxyAgent


class SolidAssistantAgent(autogen.AssistantAgent):
    """Subclass of a framework agent: instantiations should still count."""


def get_weather(city: str) -> str:
    return f"sunny in {city}"


config = {"config_list": [{"model": "gpt-4o"}]}
assistant = AssistantAgent("assistant", llm_config=config)
custom = SolidAssistantAgent("solid", llm_config=config)
user = UserProxyAgent("user", code_execution_config=False)

autogen.register_function(get_weather, caller=assistant, executor=user, description="weather")


@user.register_for_execution()
@assistant.register_for_llm(description="Current time")
def get_time() -> str:
    return "12:00"

if __name__ == "__main__":
    user.initiate_chat(assistant, message="weather in Lisbon?")
