from dotenv import load_dotenv
from pydantic import BaseModel

# from langchain_openai import ChatOpenAI
# from langchain_anthropic import ChatAnthropic

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents import create_tool_calling_agent


from tools import search_tool, wiki_tool, save_txt_to_file
load_dotenv()

class ResearchResponse(BaseModel):
    topic : str
    summary : str
    answer : str
    sources : list[str]
    tools_used : list[str]



llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0,
    streaming=False)
#output template
parser = PydanticOutputParser(pydantic_object = ResearchResponse)

#prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system", 
            """
            You are a research assistant that will help generate a research paper.
            But you can also answer out-of-topic questions with the right knowledge
            if the query is not relevant to research papers.
            Answer the user query and use necessary tools.
            Wrap the output in this format and provide no other text\n
            Follow these rules strictly:
            1. Call save_txt_to_file EXACTLY ONCE at the end.
            2. Once save_txt_to_file is called, stop all tool calls immediately.
            3. Return the final formatted response after saving."""
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{input}\n\n{format_instructions}"),
        ("placeholder", "{agent_scratchpad}"),
        
    ]
).partial(format_instructions = parser.get_format_instructions())

"""
        {input} is a standard in create_tool_calling_agent, hence it wont be
        substituted by partial(). Other vars needs to be double braced.
"""


"""
partial() is used when there are parts of the input to the function that will be
available early compared to others. Example: for a prompt,
we need the format instructions that  contains the output template and
the actual query from the user. The query will be presented by the user whereas
the format instructions template is constant and readily available. Hence,
while constructing the prompt template, the format instructions can be
constructed in advance and hence, there is only input that needs to be filled
during invoke - {query}
The core principle: don't wait until the last moment to fill in what you already know.
"""
tools = [search_tool, wiki_tool, save_txt_to_file]

agent = create_tool_calling_agent(
    llm = llm,
    prompt = prompt,
    tools = tools
)

agent_executor = AgentExecutor(agent = agent, tools = tools, max_iterations = 5, verbose = True)
"""
There are two levels of substituion. When partial. converts the prompt template 
into formal instructions, it takes {query} as the formatted value.
When invoking, this is considered a formatted string, where query is
substituted with the user query. Without double curly braces,.partial() sees 
{query} → treats it as a template variable
It's not in the .partial() call, so it either errors out or gets consumed
the query will be considered template variable by partial. itself. Hence 
invoke() wont have a query template to substitute in. Hence double curly braces
"""
query = input("What can I help you research?")

raw_response = agent_executor.invoke({"input": query})


structured_response = parser.parse(raw_response.get("output"))
"""
parser contains the class defined as the output template
hence parsing using the parser, will convert the response into an object
of the class.
hence members of the object can be called by general OOP calling

"""

print(structured_response)
#print(structured_response.topic)