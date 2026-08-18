import os

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

load_dotenv()  # Load environment variables from .env file


loader = UnstructuredLoader(
    file_path="/Users/Ankit.Prashar/vscode/Langchain_tutorial/src/langchain_tutorial/RAG/Elden_Ring.txt",  # Path to the file to be ingested
    chunking_strategy="basic",  # Strategy for loading the file
    max_characters = 1000000,
    encoding = "utf-8" ) # Encoding of the file

document = loader.load()  # Load the document from the file

text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)  # Split the document into chunks

texts = text_splitter.split_documents(document)  # Split the document into chunks

embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))  # Create embeddings for the chunks

PineconeVectorStore.from_documents(texts, embeddings, index_name=os.getenv("PINECONE_INDEX_NAME"))  # Store the embeddings in Pinecone

print("finishing the file...")

if __name__ == "__main__":
    print("Hello from ingestion!")
