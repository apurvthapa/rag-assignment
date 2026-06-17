from state_schema.schema import ChatState
from langgraph.graph import StateGraph, START, END
from workflows.rag_node import guardrail_layer,keywords_query,technical_query,synonym_query,decompose_query,set_of_queries, simple_state,vector_search,reranker,final_llm_answer_node, guardrail_router, chat_or_rag, chat_tool
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()

graph = StateGraph(ChatState)

graph.add_node("guardrail_layer", guardrail_layer)
graph.add_node("chat_or_rag", chat_or_rag )
graph.add_node("chat_tool", chat_tool)

graph.add_node("keywords_query", keywords_query)
graph.add_node("technical_query", technical_query)
graph.add_node("synonym_query", synonym_query)
graph.add_node("decompose_query", decompose_query)
graph.add_node("set_of_queries", set_of_queries)


graph.add_node("simple_state", simple_state)
graph.add_node("vector_search", vector_search)
graph.add_node("reranker", reranker)

graph.add_node("final_llm_answer", final_llm_answer_node)

graph.add_edge(START, "chat_or_rag")
graph.add_conditional_edges("chat_or_rag",
                         lambda state: state["rag_or_chat"],
                          {"chat": "chat_tool","rag": "guardrail_layer"})
graph.add_edge("chat_tool" , END)
graph.add_conditional_edges(
    "guardrail_layer",      # source node
   guardrail_router,     # router function — decides where to go
    {              # path map — translates return values to node names
        "end": END,
        "simple_state": "simple_state",
    }
)

graph.add_edge("simple_state","keywords_query")
graph.add_edge("simple_state","technical_query")
graph.add_edge("simple_state","synonym_query")
graph.add_edge("simple_state","decompose_query")

graph.add_edge("keywords_query","set_of_queries")
graph.add_edge("technical_query", "set_of_queries")
graph.add_edge("synonym_query", "set_of_queries")
graph.add_edge("decompose_query", "set_of_queries")

graph.add_edge("set_of_queries", "vector_search")
graph.add_edge("vector_search", "reranker")
graph.add_edge("reranker","final_llm_answer")
graph.add_edge("final_llm_answer", END)

rag = graph.compile(checkpointer= checkpointer)