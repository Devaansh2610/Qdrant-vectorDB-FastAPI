# 📚 Vector API – Document Embedding and Retrieval with FastAPI

A production-ready, Dockerized API built with **FastAPI** for document ingestion, vector storage, and semantic querying.

---

## 🔧 Features

- 📥 Ingest documents from **MinIO** (hosted locally via Docker) PDF or CSV (utf-8 encoded only)
- 🧠 Generate embeddings using **SentenceTransformers**
- 🗃️ Store and retrieve vectors in **Qdrant** (localy hosted via Docker)
- 🔎 Query relevant content using **Ollama** (locally hosted LLM)
- 🧼 Reset vector database when needed
- 🐳 Fully Dockerized for consistent deployment
- 🧪 Testable via auto-generated **Swagger UI**

---

## ⚙️ Endpoints

I implemented the following **FastAPI endpoints**:

- `/ingest`: Triggers the ingestion pipeline — reads documents from MinIO, chunks them, creates embeddings, and stores vectors in Qdrant.
- `/query`: Accepts user queries, fetches the most relevant embedded chunks from Qdrant, and uses Ollama to generate contextual responses.
- `/clear`: Clears all stored vectors from Qdrant, allowing for easy knowledge base resets or rebuilds.

Once the Docker container is running, these endpoints are exposed and can be tested via:  
👉 `http://localhost:8000/docs` (Swagger UI)

---

#######
