# Deloitte RAG Chatbot

## Project Overview

This project is a domain-specific Retrieval-Augmented Generation (RAG) chatbot developed using LangGraph, LangChain, OpenAI models, FAISS vector search, and Streamlit.

The chatbot enables users to interact with a curated knowledge base consisting of reports, research papers, and industry publications related to Generative AI across multiple sectors, including:

* Retail
* Energy & Utilities
* Financial Services
* Insurance
* Healthcare & Life Sciences
* Telecommunications
* Government & Public Services

The application supports multi-turn conversations through LangGraph state management, allowing the chatbot to maintain context throughout a user session. Responses are generated using retrieved information from the knowledge base, improving factual grounding and reducing hallucinations.

---

# Methodology

The solution follows a Retrieval-Augmented Generation (RAG) workflow consisting of the following stages:

## 1. Query Validation (Guardrail Layer)

Incoming user queries are validated before retrieval.

Checks include:

* Empty query detection
* Character limit validation
* Word count validation
* Prompt injection detection
* Unsupported language detection

Invalid queries are blocked before entering the retrieval pipeline.

---

## 2. Query Expansion

To improve retrieval quality, the original user query is expanded into multiple search variations:

### Keyword Query

Extracts important keywords from the user question.

### Technical Query

Generates domain-specific terminology.

### Synonym Query

Creates semantically similar search variations.

### Decompose Query

Breaks complex questions into smaller sub-queries.

These queries run in parallel and improve retrieval recall.

---

## 3. Retrieval

All generated queries are combined and executed against a FAISS vector database built using OpenAI embeddings.

The retrieval process returns the most relevant document chunks for the user query.

---

## 4. Reranking

Retrieved chunks are reranked using an LLM-based relevance evaluation process.

The reranker:

* Removes noisy chunks
* Prioritizes highly relevant context
* Improves answer quality

---

## 5. Answer Generation

The final LLM receives:

* User query
* Retrieved context
* Industry metadata
* Source URLs

and generates a grounded response.

---

## 6. Conversation Memory

LangGraph state management and checkpointing preserve conversation history within a session, enabling contextual follow-up questions.

---

# RAG Architecture

```text
                    ┌─────────────┐
                    │ User Query  │
                    └──────┬──────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Guardrail Layer │
                  └──────┬──────────┘
                         │
               Invalid ──┴──► END

                         │
                         ▼
                  ┌─────────────┐
                  │ Simple State│
                  └──────┬──────┘
                         │
        ┌────────────────┼────────────────┐
        │                │                │
        ▼                ▼                ▼
┌─────────────┐ ┌─────────────┐ ┌─────────────┐
│ Keywords    │ │ Synonym     │ │ Technical   │
│ Query       │ │ Query       │ │ Query       │
└──────┬──────┘ └──────┬──────┘ └──────┬──────┘
       │               │               │
       └──────┬────────┴───────┬───────┘
              │                │
              ▼                ▼
       ┌──────────────┐  ┌──────────────┐
       │ Decompose    │  │ Set of       │
       │ Query        │  │ Queries      │
       └──────┬───────┘  └──────┬───────┘
              │                 │
              └────────┬────────┘
                       ▼
              ┌────────────────┐
              │ Vector Search  │
              └──────┬─────────┘
                     ▼
              ┌──────────────┐
              │  Reranker    │
              └──────┬───────┘
                     ▼
              ┌──────────────┐
              │ Final LLM    │
              │ Answer       │
              └──────┬───────┘
                     ▼
                    END
```

---

# Why This RAG Approach

The selected architecture was chosen to improve retrieval quality and answer accuracy.

## Query Expansion

Users often phrase questions differently from how information appears in documents.

Generating multiple query formulations:

* Improves recall
* Improves semantic matching
* Reduces retrieval misses

## Vector Search

FAISS provides:

* Fast similarity search
* Scalable retrieval
* Low-latency performance

## Reranking

Initial retrieval may return partially relevant chunks.

The reranking layer:

* Removes noisy chunks
* Prioritizes highly relevant chunks
* Improves answer quality

## LangGraph

LangGraph enables:

* Structured workflows
* Parallel query generation
* State persistence
* Conversation memory

making it suitable for production-grade RAG systems.

---

# Hallucination Mitigation

Several techniques are implemented to reduce hallucinations.

## Grounded Generation

Responses are generated only after retrieving supporting context from the document corpus.

## Context Filtering

The reranking stage removes low-relevance chunks before answer generation.

## Domain Restriction

The chatbot only answers questions using information available within the indexed documents.

## Query Validation

Prompt injection attempts and malformed queries are blocked through the guardrail layer.

## Source Attribution

Each response includes:

* Industry classification
* Source URLs

allowing users to verify information.

## Structured Outputs

Pydantic schemas are used throughout the workflow to enforce output consistency and reduce generation errors.

---

# Docker Setup

## Build Docker Image

```bash
docker build -t deloitte-rag .
```

## Run Docker Container

```bash
docker run -p 8501:8501 --env-file .env deloitte-rag
```

## Access Application

Open:

```text
http://localhost:8501
```

---

# Local Setup

## Create Virtual Environment

### Windows

```bash
python -m venv myvenv
myvenv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv myvenv
source myvenv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Create Environment File

Create a `.env` file:

```env
api=YOUR_OPENAI_API_KEY
```

## Run Application

```bash
streamlit run frontend.py
```

---

# Project Structure

```text
Deloitte-project/
│
├── faiss_index/
├── helper_functions/
├── models/
│   └── model.py
│
├── state_schema/
├── structured_output/
├── workflows/
│   ├── rag_node.py
│   └── rag_workflow.py
│
├── frontend.py
├── requirements.txt
├── Dockerfile
├── README.md
├── .env.example
├── .gitignore
└── .dockerignore
```

---

# Assumptions & Limitations

## Assumptions

* Users ask questions related to the indexed document corpus.
* OpenAI API access is available.
* FAISS index has been generated before application startup.
* Document metadata contains valid source URLs and industry labels.

## Limitations

* Answers are limited to information available in the indexed documents.
* Conversation memory persists only within a session.
* Memory is not persisted across application restarts because InMemorySaver is used.
* Retrieval quality directly affects answer quality.
* New documents require re-indexing before becoming searchable.
* The current implementation is designed primarily for English-language retrieval and generation.

---

# Technologies Used

* LangGraph
* LangChain
* OpenAI GPT Models
* OpenAI Embeddings
* FAISS
* Streamlit
* Python
* Docker
* Pydantic

---

# Author

Apurv Thapa
