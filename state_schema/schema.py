from typing import TypedDict, Annotated, Literal
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
import operator

class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]
    user_query: str
    guardrail_layer: Literal[True, False]
    guardrail_error: Literal["empty_string","word_count","character_limit","prompt_injection_pattern","unsupported_language","none"]
    guardrail_error_message: str
    query_expander: Annotated[list[str], operator.add]
    final_queries: list[str]
    context: list[str]
    useful_context : list[str]
    industry: list[str]
    url: list[str]
    answer: str



