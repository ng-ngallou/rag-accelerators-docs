from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import os
from langchain_chroma import Chroma
import shutil


BASE = os.path.dirname(os.path.abspath(__file__))
db_path = os.path.join(BASE, "chroma_db")
if os.path.exists(db_path):
    shutil.rmtree(db_path)

loader = PyPDFDirectoryLoader(os.path.join(BASE, "../docs"))
documents = loader.load()
print(f"Loaded {len(documents)} pages")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=300,
)
chunks = splitter.split_documents(documents)
print(f"Split into {len(chunks)} chunks")

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_db_bge-small-en-v1.5")
print("Vector store built and persisted.")
