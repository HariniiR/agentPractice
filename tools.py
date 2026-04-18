from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import Tool, tool
from datetime import datetime

search = DuckDuckGoSearchRun()
search_tool = Tool(
    name = "search",
    func = search.run,
    description = "Search the web for information."
)

api_wrapper = WikipediaAPIWrapper(top_k_results = 1, doc_content_chars_max = 100)
wiki_tool = WikipediaQueryRun(api_wrapper = api_wrapper, name = "wikipedia", description= "Search wikipedia for information")


@tool("save_tool")
def save_txt_to_file(data : str) -> str:
    """Save the structured final response to a file"""
    timestamp= datetime.now().strftime("%d-%m%y %H:%M:%S")
    formatted_text = f"Research Output /n Timestamp : {timestamp} \n\n {data} \n"
    filename = "research_output.txt"
    with open(filename, "a", encoding = 'utf-8') as f:
        f.write(formatted_text)
    return f"Data successfully saved to {filename}"