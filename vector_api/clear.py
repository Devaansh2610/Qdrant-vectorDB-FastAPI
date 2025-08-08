# app/clear.py

import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

load_dotenv()

QDRANT_HOST = os.getenv("QDRANT_URL_LOCALHOST", "http://localhost")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
DEFAULT_COLLECTION = "minio_rag"

def clear_collection(collection_name: str = DEFAULT_COLLECTION):
    try:
        client = QdrantClient(
            url=QDRANT_HOST,
            api_key=QDRANT_API_KEY,
        )
        client.delete_collection(collection_name=collection_name)

        return {
            "status": "success",
            "message": f"Collection '{collection_name}' deleted successfully."
        }
    except UnexpectedResponse as e:
        return {
            "status": "fail",
            "message": f"Qdrant API error: {e}"
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }
