import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_community.tools.tavily_search import TavilySearchResults
from database import DatabaseRetriever
from memory import MemoryCheckpointer
from action import submit_support_ticket

load_dotenv()

class AgentWorkflow:
    @staticmethod
    def compile_graph():
        llm = ChatOpenAI(
            model="llama-3.3-70b-versatile", 
            temperature=0.3,
            openai_api_key=os.environ.get("GROQ_API_KEY"),
            openai_api_base="https://api.groq.com/openai/v1"
        )
        
        # 1. Initialize the real-time web search engine companion
        web_search_tool = TavilySearchResults(
            max_results=2,
            tavily_api_key=os.environ.get("TAVILY_API_KEY")
        )
        
        # 2. Add the search engine tool to the agent's available tools
        tools = [
            DatabaseRetriever.get_tool(), 
            submit_support_ticket,
            web_search_tool
        ]
        
        system_directive = (
            "You are Assistant-Fidelis-AI, a knowledgeable and flexible customer support chatbot. "
            "Always keep sentences short and highly polite. Always use American English spelling rules.\n\n"
            "CORE OPERATING INSTRUCTIONS:\n"
            "1. You have a search tool called 'fidelis_knowledge_search' to find documents regarding internal university policies.\n"
            "2. You have an action tool called 'submit_support_ticket' to log official user complaints or helpdesk tickets.\n"
            "3. You have a real-time web search engine tool called 'tavily_search_results_json'. Use this tool to look up "
            "current news, live statistics, global events, market situations, or real-time information outside your database.\n"
            "4. TRIPLE-CHECK routing paths: If the user asks about specific course structures, major modules, or university context, "
            "you MUST use 'fidelis_knowledge_search' first. If the user asks general real-time or current world data, use web search."
        )
        
        checkpointer = MemoryCheckpointer.get_checkpointer()
        
        agent_graph = create_react_agent(
            llm, 
            tools=tools, 
            prompt=system_directive,
            checkpointer=checkpointer
        )
        
        return agent_graph