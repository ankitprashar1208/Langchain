from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

from typing import List

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field
from tavily import TavilyClient


class Source(BaseModel):
    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    answer: str = Field(description="The answer of the agent")
    sources: List[Source] = Field(
        description="A list of sources used to generate the response"
    )


def main():
    print("Hello from langchain!")
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Search for 3 openings for a java engineer with 9 years of experience."
                )
            ]
        }
    )
    print(result)


# tavily = TavilyClient()

# @tool
# def Search(query: str) -> str:
#     """
#     Search for 3 openings for a java engineer with 9 years of experience.

#     Args: query (str): The search query.

#     Returns: str: The search results as a string.

#     """

#     results = tavily.search(query)
#     return results

#     #return f"Search results for '{query}': [Mocked search result]"

llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.0, max_tokens=500)
tools = [TavilySearch(max_results=3)]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

if __name__ == "__main__":
    main()
