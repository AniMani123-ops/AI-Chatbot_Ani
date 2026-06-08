import os
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_pinecone import PineconeEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

def run_ingestion(directory_path="./knowledge_data"):
    """
    Scans a local directory, splits raw documents into manageable chunks, 
    and vectorizes them into Pinecone utilizing LangChain abstractions.
    """
    load_dotenv()
    
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        print(f"⚠️ Created an empty source folder at '{directory_path}'.")
        print("👉 Drop your reference text files (.txt) inside it, then rerun this script.")
        return

    api_key = os.environ.get("PINECONE_API_KEY") or "pcsk_3CcLB1_AhmWbJ1sH6oZ5Yj48sxW2mqFqAnD4R9hXcQ7Gu6fectZS4os9GfRzRRgwtrUCg5"
    INDEX_NAME = "fidelis-knowledge-base"
    
    pc = Pinecone(api_key=api_key)
    
    
    if INDEX_NAME not in pc.list_indexes().names():
        print(f"Index not found. Creating serverless index: '{INDEX_NAME}'...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=1024, 
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
    
    
    print(f"Scanning target directory '{directory_path}' for context material...")
    loader = DirectoryLoader(directory_path, glob="**/*.txt", loader_cls=TextLoader)
    raw_documents = loader.load()
    
    if not raw_documents:
        print("❌ Ingestion halted: No plain text (.txt) files found inside the folder.")
        return

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,       
        chunk_overlap=60      
    )
    processed_chunks = text_splitter.split_documents(raw_documents)
    
    embeddings = PineconeEmbeddings(
        model="llama-text-embed-v2",
        pinecone_api_key=api_key
    )
    
    print(f"Successfully processed files into {len(processed_chunks)} chunks.")
    print("Uploading vector representations into Pinecone storage space...")
    
    
    PineconeVectorStore.from_documents(
        documents=processed_chunks,
        embedding=embeddings,
        index_name=INDEX_NAME,
        namespace="fidelis-core"
    )
    print("🚀 Knowledge base ingestion cycle executed completely!")

if __name__ == "__main__":
    run_ingestion()