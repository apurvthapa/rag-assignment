from pydantic import BaseModel, Field
from models.model import model, model_reranker
from typing import Literal

class query_expander_schema(BaseModel):
    expander_query: str

class reranker_indices(BaseModel):
    index :list[int] = Field(description="Document indices ranked from most relevant to least relevant")

class final_answer_schema(BaseModel):
    answer: str = Field(description = "Answer based on user  query")
    industry: list[str] = Field(description = "")
    url: list[str]

class rag_or_chat(BaseModel):
    rag_or_chat: Literal["rag","chat"] = Field(description="Return either rag or chat")

class str_ans(BaseModel):
    answer: str

structured_model_2 = model_reranker.with_structured_output(reranker_indices)
structured_model = model.with_structured_output(query_expander_schema)
final_answer_structure = model.with_structured_output(final_answer_schema)
rag_or_chat_model = model.with_structured_output(rag_or_chat)
str_answer_model = model.with_structured_output(str_ans)