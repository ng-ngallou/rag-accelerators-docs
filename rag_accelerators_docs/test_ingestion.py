import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

BASE = os.path.dirname(os.path.abspath(__file__))

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(
    persist_directory=os.path.join(BASE, "chroma_db"),
    embedding_function=embeddings,
)
print("Collection count:", vectorstore._collection.count())
question = "CERN accelerator complex?"
results = vectorstore.similarity_search(question, k=4)

for i, doc in enumerate(results):
    print(f"\n--- chunk {i+1} (source: {doc.metadata.get('source', '?')}) ---")
    print(doc.page_content[:400])
