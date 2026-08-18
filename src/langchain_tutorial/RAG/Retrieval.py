import os
from operator import itemgetter

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()  # Load environment variables from .env file


embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))  # Create embeddings for the chunks

llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.0, max_tokens=500)  # Initialize the language model

vector_store = PineconeVectorStore.from_existing_index(
    embedding=embeddings, index_name=os.getenv("PINECONE_INDEX_NAME")
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})  # Create a retriever from the vector store

prompt_template = ChatPromptTemplate.from_template(
    "Answer the question based on the context below. If the question can't be answered based on the context, say 'I don't know.'"
    "\n\n{context}\n\nQuestion: {question}\nAnswer:"
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def create_retrieval_chain():
    retrieval_chain = (
        RunnablePassthrough.assign( # it means keep everything it recieved and add anything if computed then pass it to next
            context = itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain



# This is what the chain does internally, written as plain Java-like steps:
#same thing as above but in a more step-by-step manner
def answer_question(question):
    # Step 1: Search Pinecone for relevant documents
    docs = retriever.invoke(question)  # returns List[Document]
    
    # Step 2: Convert documents to a single string
    context = format_docs(docs)  # "doc1 text\n\ndoc2 text\n\ndoc3 text"
    
    # Step 3: Fill in the prompt template
    filled_prompt = prompt_template.format(context=context, question=question)
    # "Answer the question based on the context below...
    #  doc1 text
    #  doc2 text
    #  ...
    #  Question: What is Elden Ring?
    #  Answer:"
    
    # Step 4: Send to ChatGPT
    llm_response = llm.invoke(filled_prompt)  # AIMessage object
    
    # Step 5: Extract just the text
    answer = llm_response.content  # plain string
    
    return answer

if __name__ == "__main__":
    print("Hello from Retrieval!")
    chain = create_retrieval_chain()
    answer = chain.invoke({"question": "What is Elden Ring?"})
    without_chain_answer = answer_question("What is Elden Ring?")
    print("Answer from chain:", answer)
    print("Answer from step-by-step function:", without_chain_answer)