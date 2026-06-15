from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

## Base LLM model for chatting
chat_model = ChatOpenAI(
    model = "gpt-4o-mini",
    api_key= os.getenv("api")
    )

## Embedding Model for Vector Search
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key = os.getenv("api")
)

## RAG model
model = ChatOpenAI(model = "gpt-4o-mini", api_key= os.getenv("api"))

## Reranker model
model_reranker = ChatOpenAI(model = "gpt-4.1-mini", api_key= os.getenv("api"))