import os
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from qdrant_client import QdrantClient

load_dotenv()


qdrant_url = os.getenv("QDRANT_URL_LOCALHOST")
qdrant_api_key = os.getenv("QDRANT_API_KEY")
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

print(" Loaded Qdrant URL:", qdrant_url)


embedding = HuggingFaceEmbeddings(model_name=EMBED_MODEL_ID)
llm = ChatGroq(model="llama3-8b-8192", temperature=0)
prompt = ChatPromptTemplate.from_template("""Answer the question based only on the following context:

{context}

Question: {question}
""")

def format_docs(docs):
    return "\n\n".join([d.page_content for d in docs])


vectorstore = None
retriever = None
runnable_chain = None


def initialize_chain():
    global vectorstore, retriever, runnable_chain

    try:
        client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        collections = client.get_collections().collections

        if any(col.name == "minio_rag" for col in collections):
            print(" Found 'minio_rag'. Initializing RAG chain...")
            vectorstore = QdrantVectorStore.from_existing_collection(
                embedding=embedding,
                collection_name="minio_rag",
                api_key=qdrant_api_key,
                url=qdrant_url
            )
            retriever = vectorstore.as_retriever()
            runnable_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )
        else:
            print("⚠️ 'minio_rag' not found in Qdrant yet.")
    except Exception as e:
        print(" Failed to initialize RAG chain:", e)


def run_query(user_query: str) -> dict:
    global runnable_chain

    if runnable_chain is None:
        initialize_chain()

    if runnable_chain is None:
        return {
            "status": "error",
            "message": "RAG chain not initialized. Run ingestion or check Qdrant connection."
        }

    try:
        response = runnable_chain.invoke(user_query)
        return {"query": user_query, "answer": response}
    except Exception as e:
        return {"status": "error", "message": str(e)}






