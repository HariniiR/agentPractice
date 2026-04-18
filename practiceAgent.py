from langchain.agents import create_agent
from dotenv import load_dotenv
from langchain.tools import tool

load_dotenv()

#defining the tool
@tool
def get_weather(city:str) -> str:
    """Get the current weather for a given city."""
    return f"It's always sunny in {city}!"

agent = create_agent(
    model = "groq:llama-3.3-70b-versatile",
    tools = [get_weather],
    system_prompt ="You are a helpful assistant. Use the provided tools to answer weather-related queries",
)

response = agent.invoke(
    {
        "messages":[
            {
                "role":"user",
                "content":"What is the weather in new york"
            }
        ]
    }
)
print(response)