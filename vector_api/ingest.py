import os
from typing import Iterator
from langchain.text_splitter import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.document_loaders import DirectoryLoader, CSVLoader
from langchain_core.documents import Document as LCDocument
from langchain_docling.loader import DoclingLoader
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from langchain_docling.loader import ExportType
from dotenv import load_dotenv
from minio import Minio

load_dotenv()


qdrant_url = os.getenv("QDRANT_URL_LOCALHOST")
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EXPORT_TYPE = ExportType.DOC_CHUNKS
FILE_PATH = "./Data/"
qdrant_api_key = os.getenv("QDRANT_API_KEY")
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
MINIO_BUCKET = os.getenv("MINIO_BUCKET")

def download_all_files_from_minio():
    client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=False
    )

    os.makedirs(FILE_PATH, exist_ok=True)
    downloaded_files = []

    try:
        objects = client.list_objects(MINIO_BUCKET, recursive=True)
        for obj in objects:
            local_file_path = os.path.join(FILE_PATH, os.path.basename(obj.object_name))
            client.fget_object(MINIO_BUCKET, obj.object_name, local_file_path)
            print(f"Downloaded {obj.object_name} → {local_file_path}")
            downloaded_files.append(local_file_path)
        return downloaded_files
    except Exception as e:
        print(f"Error downloading from MinIO: {e}")
        raise

def run_ingestion():
    """
    FastAPI-compatible wrapper for ingestion
    """
    try:
        local_file_paths = download_all_files_from_minio()

        if not local_file_paths:
            return {"status": "fail", "message": "No files found in MinIO."}

        docling_documents = []
        other_documents = []

        for file_path in local_file_paths:
            ext = os.path.splitext(file_path)[1].lower()
            if ext == '.pdf':
                loader = DoclingLoader(
                    file_path=file_path,
                    export_type=EXPORT_TYPE,
                    chunker=HybridChunker(tokenizer=EMBED_MODEL_ID),
                )
                docling_documents.extend(loader.load())
            elif ext == '.csv':
                loader = CSVLoader(file_path=file_path, encoding='utf-8')
                other_documents.extend(loader.load())
            else:
                print(f"Skipping unsupported file: {file_path}")

        all_splits = []

        if EXPORT_TYPE == ExportType.DOC_CHUNKS:
            all_splits.extend(docling_documents)
        elif EXPORT_TYPE == ExportType.MARKDOWN:
            splitter = MarkdownHeaderTextSplitter(
                headers_to_split_on=[
                    ("#", "Header_1"),
                    ("##", "Header_2"),
                    ("###", "Header_3"),
                ],
            )
            all_splits.extend([
                split for doc in docling_documents
                for split in splitter.split_text(doc.page_content)
            ])

        # Handle other (non-docling) docs
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        other_splits = text_splitter.split_documents(other_documents)
        all_splits.extend(other_splits)

        if not all_splits:
            return {"status": "fail", "message": "No chunks created."}

        # Optional output for debugging
#        with open('data/output_docling.md', 'w', encoding='utf-8') as f:
#            for doc in all_splits:
#                f.write(doc.page_content + '\n\n')

        embedding = HuggingFaceEmbeddings(model_name=EMBED_MODEL_ID)
        QdrantVectorStore.from_documents(
            documents=all_splits,
            embedding=embedding,
            url=qdrant_url,
            api_key=qdrant_api_key,
            collection_name="minio_rag",
        )

        return {"status": "success", "message": "Vector DB created successfully."}

    except Exception as e:
        return {"status": "error", "message": str(e)}
