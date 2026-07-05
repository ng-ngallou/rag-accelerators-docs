import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

BASE = os.path.dirname(os.path.abspath(__file__))

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(
    persist_directory=os.path.join(BASE, "chroma_db"),
    embedding_function=embeddings,
)

question = "What do you know about the RF system?"

llm = OllamaLLM(model="llama3.2")
retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

prompt = ChatPromptTemplate.from_template(
    "Answer the question using only the context below. "
    "If the context doesn't contain the answer, say so.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


print("=== ANSWER ===")
print(rag_chain.invoke(question))

print("\n=== SOURCES ===")
for i, doc in enumerate(retriever.invoke(question)):
    src = doc.metadata.get("source", "?")
    page = doc.metadata.get("page", "?")
    print(f"[{i + 1}] {src} p.{page}")
