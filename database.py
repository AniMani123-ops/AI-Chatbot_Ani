import os
from langchain_pinecone import PineconeVectorStore
from langchain_pinecone import PineconeEmbeddings
from langchain_core.tools import create_retriever_tool

class DatabaseRetriever:
    @staticmethod
    def get_tool():
        """Transforms Pinecone into a callable tool for the LangGraph agent."""
        
        api_key = os.environ.get("PINECONE_API_KEY") or "pcsk_3CcLB1_AhmWbJ1sH6oZ5Yj48sxW2mqFqAnD4R9hXcQ7Gu6fectZS4os9GfRzRRgwtrUCg5"
        
        embeddings = PineconeEmbeddings(
            model="llama-text-embed-v2",
            pinecone_api_key=api_key
        )
        
        vectorstore = PineconeVectorStore(
            index_name="fidelis-knowledge-base", 
            embedding=embeddings,
            namespace="fidelis-core",
            pinecone_api_key=api_key
        )
        
        retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
        
        retriever_tool = create_retriever_tool(
            retriever,
            name="fidelis_knowledge_search",
            description="Searches and returns context regarding Fidelis AI rules or coursework. You must use this tool before answering questions about these topics."
        )
        
        return retriever_tool