import re
from state_schema.schema import ChatState
from structured_output.stucture import structured_model, final_answer_structure, rag_or_chat_model, str_answer_model, structured_model_2
from models.model import embeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage

vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)


def guardrail_layer(state: ChatState) -> ChatState:


    """Validate the user query and block invalid, unsafe, or unsupported requests before retrieval."""

    query = state["user_query"].strip()

    # Empty string check
    if not query:
        state["guardrail_layer"] = True
        state["guardrail_error"] = "empty_string"
        state["guardrail_error_message"] = (
            "Query cannot be empty. Please provide a valid question."
        )
        return state

    # Word count check (minimum 3 words)
    if len(query.split()) <= 3:
        state["guardrail_layer"] = True
        state["guardrail_error"] = "word_count"
        state["guardrail_error_message"] = (
            "Query is too short. Please provide more context."
        )
        return state

    # Character limit check (example: 1000 chars)
    if len(query) > 1000:
        state["guardrail_layer"] = True
        state["guardrail_error"] = "character_limit"
        state["guardrail_error_message"] = (
            "Query exceeds the maximum allowed length of 1000 characters."
        )
        return state

    # Prompt injection patterns
    injection_patterns = [
        r"ignore\s+previous\s+instructions",
        r"ignore\s+all\s+instructions",
        r"system\s+prompt",
        r"developer\s+message",
        r"reveal\s+your\s+instructions",
        r"bypass\s+guardrails",
        r"act\s+as\s+",
    ]

    for pattern in injection_patterns:
        if re.search(pattern, query, re.IGNORECASE):
            state["guardrail_layer"] = True
            state["guardrail_error"] = "prompt_injection_pattern"
            state["guardrail_error_message"] = (
                "Potential prompt injection attempt detected."
            )
            return state

    # Unsupported language check (English only example)
    try:
        query.encode("ascii")
    except UnicodeEncodeError:
        state["guardrail_layer"] = True
        state["guardrail_error"] = "unsupported_language"
        state["guardrail_error_message"] = (
            "Only English language queries are currently supported."
        )
        return state

    # Passed all checks
    state["user_query"] = query
    state["guardrail_layer"] = False
    state["guardrail_error"] = "none"
    state["guardrail_error_message"] = "none"
    

    return state

def guardrail_router(state: ChatState) -> str:
    if state["guardrail_layer"]:
        return "end"

    return "simple_state"

def simple_state(state: ChatState):
    return {}

def keywords_query(state: ChatState):
    prompt = f"""
        Extract only the core keywords from the query.
        
        Rules:
        - Keep only important nouns and technical terms.
        - Remove filler words.
        - Output a short keyword search string.
        
        User Query:
        {state["user_query"]}
        """
    response = structured_model.invoke(prompt)
    return {'query_expander':[response.expander_query]}

def technical_query(state: ChatState):
    prompt = f"""
        Convert the query into domain-specific terminology.
        
        Rules:
        - Replace generic terms with technical terms.
        - Include acronyms when appropriate.
        - Focus on expert documentation vocabulary.
        
        User Query:
        {state["user_query"]}
        """
    response = structured_model.invoke(prompt)
    return {'query_expander':[response.expander_query]}
    
def synonym_query(state: ChatState):
    prompt = f"""
    Generate a semantically equivalent query using different wording.
    
    Rules:
    - Do not reuse the same key phrases if alternatives exist.
    - Use industry synonyms and related terminology.
    - Preserve the original meaning.
    
    User Query:
    {state["user_query"]}
    """

    response = structured_model.invoke(prompt)
    return {'query_expander':[response.expander_query]}


def decompose_query(state: ChatState):
    prompt = f"""
    Identify the major subtopics needed to answer the query.
    
    Rules:
    - Break the query into its core concepts.
    - Combine those concepts into a broad retrieval query.
    - Include supporting concepts not explicitly mentioned.
    
    User Query:
    {state["user_query"]}
    """
    response = structured_model.invoke(prompt)
    return {'query_expander':[response.expander_query]}




def set_of_queries(state: ChatState):
    state["final_queries"] = list(set(state["query_expander"]))
    return state

def vector_search(state: ChatState):
    context = []

    for query in state["final_queries"]:
        results = vectorstore.similarity_search(query, k=4)
        context.extend(results)

    seen = set()
    unique_docs = []

    for doc in context:
        doc_id = doc.id

        if doc_id not in seen:
            seen.add(doc_id)
            unique_docs.append(doc)

    return {"context": unique_docs}

def final_llm_answer_node(state: ChatState):

    final_context = ""

    for i in state["useful_context"]:
        final_context += (
            f"{i.page_content}\n"
            f"INDUSTRY: {i.metadata['industry']}\n"
            f"URL: {i.metadata['url']}\n\n"
        )

    user_query = state["user_query"]

    prompt = f"""
You are a RAG assistant.
User Query:
{user_query}

Context:
{final_context}

Instructions:
- Answer only from the provided context.
- Do not hallucinate.
- If the answer cannot be found, return:
  "Answer not found from given chunks."
- Extract distinct INDUSTRY values from relevant chunks.
- Extract distinct URL values from relevant chunks.
"""

    response = final_answer_structure.invoke(prompt)

    return {
        "answer": response.answer,
        "industry": response.industry,
        "url": response.url,
        "history": [
            HumanMessage(content=user_query),
            AIMessage(content=response.answer)
        ]
    }
        
def reranker(state: ChatState):

    query = state["user_query"]
    documents = state["context"]

    if not documents:
        state["useful_context"] = []
        return state

    docs_for_ranking = "\n\n".join(
        [
            f"""Document {i}

Title: {doc.metadata.get("title", "")}

Content:
{doc.page_content[:600]}
"""
            for i, doc in enumerate(documents)
        ]
    )

    prompt = f"""
You are a document reranker.

Given a user query and a set of documents numbered from 0 to {len(documents)-1},
return all document indices ranked from most relevant to least relevant.

User Query:
{query}

{docs_for_ranking}
"""

    response = structured_model_2.invoke(prompt)
    ranked_indices = response.index

    state["useful_context"] = [
        documents[i]
        for i in ranked_indices
        if isinstance(i, int) and 0 <= i < len(documents)
    ]
    state["useful_context"] = state["useful_context"][:5]

    return state


def chat_or_rag(state: ChatState):

    user_query = state["user_query"]
    prompt = f"""
    You are a routing node in a chatbot + RAG system.
    
    Your task is to classify the user's query into exactly one category:
    
    1. chat
    - General conversation
    - Greetings
    - Questions about previous conversation history
    - Questions about previous answers
    - Personal information already mentioned in the conversation
    - Requests to summarize, rewrite, explain, or format previous answers
    
    Examples:
    - What was the last question I asked?
    - What is my name?
    - Rewrite the last answer in bullet points.
    - Summarize our conversation.
    - Explain your previous answer.
    - Hello
    - How are you?
    
    2. rag
    - Questions that require information from the knowledge base
    - Questions about documents, reports, studies, research papers, or company publications
    - Questions related to AI, Generative AI, Machine Learning, Data Science, Energy, Workforce, Technology, Digital Transformation, etc., that are expected to be answered using retrieved documents
    - Questions about reports from companies such as KPMG, EY, Deloitte, PwC, Accenture, McKinsey, BCG, Kearney, Gartner, and similar organizations
    - Questions asking to compare, summarize, analyze, or extract information from those documents
    
    Examples:
    - What does the KPMG report say about Generative AI?
    - Summarize EY's findings on AI adoption.
    - Compare Deloitte and PwC studies on workforce transformation.
    - What are the key trends in the energy workforce report?
    - What does the document say about AI agents?
    - Compare the last answer with KPMG studies.
    
    Return ONLY one word:
    
    chat
    or
    rag
    
    User Query:
    {user_query}
    """
    response = rag_or_chat_model.invoke(prompt)
    rag_or_chat = response.rag_or_chat
    
    return {"rag_or_chat": rag_or_chat }


def chat_tool(state: ChatState):

    user_query = state["user_query"]
    history = state["history"]

    prompt = f"""
    You are a helpful chatbot.

    Previous Conversation:
    {history}

    User Question:
    {user_query}

    Answer naturally based on the conversation history.
    """

    response = str_answer_model.invoke(prompt)

    answer = response.answer

    return {
        "answer": answer,
        "history": [
            HumanMessage(content=user_query),
            AIMessage(content=answer)
        ]
    }