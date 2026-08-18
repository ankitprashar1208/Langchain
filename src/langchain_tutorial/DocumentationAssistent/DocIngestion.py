import asyncio
from Logger import get_logger
import os
import ssl
from typing import Any
import certifi
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap
load_dotenv ()



# Configure SSL context to use certifi certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os. environ ["SSL_CERT_FILE"] = certifi.where()
os. environ ["REQUESTS_CA_BUNDLE"] = certifi.where()

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    show_progress_bar=True,
    chunk_size=50,
    retry_min_seconds=10
)

vector_store = PineconeVectorStore(
    index_name=os.environ.get("PINECONE_INDEX_NAME"),
    embedding=embeddings   
)

tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=3, max_pages=1000, max_breadth=20)
tavily_crawl = TavilyCrawl()

async def main():
    logger = get_logger(__name__)
    logger.info("Starting the ingestion process...")

    # Example URL to crawl and ingest
    url = "https://python.langchain.com/"
    response = tavily_crawl.invoke(url, {"max_depth": 5, "extract_depth": "advanced"})
    all_docs = [Document(page_content=result['raw_content'], metadata={"source": result['url']}) for result in response['results']]
    logger.info(f"Total documents extracted: {len(all_docs)}")
                                   



if __name__ == "__main__":
    logger = get_logger(__name__)
    asyncio.run(main())
    logger.info("Ingestion process completed.")