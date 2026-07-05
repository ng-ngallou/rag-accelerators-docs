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
    chunk_size=1000,
    chunk_overlap=200,
)
chunks = splitter.split_documents(documents)
print(f"Split into {len(chunks)} chunks")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_db")
print("Vector store built and persisted.")
