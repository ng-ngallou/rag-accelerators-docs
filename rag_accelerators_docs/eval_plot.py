import matplotlib.pyplot as plt
import os

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

BASE = os.path.dirname(os.path.abspath(__file__))

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",)
vectorstore = Chroma(
    persist_directory=os.path.join(BASE, "chroma_db_bge-small-en-v1.5"),
    embedding_function=embeddings,
)

eval_set = [
    {
        "question": "What is the betatron tune?",
        "answer_contains": "transverse oscillation",
    },
    {
        "question": "What is a synchrotron?",
        "answer_contains": "ring, particle accelerator",
    },
    {"question": "What is the chromaticity?", "answer_contains": "aberration"},
    {
        "question": "What does the FODO lattice consist of?",
        "answer_contains": "quadrupoles, focusing, defocusing",
    },
    {
        "question": "How do we diagnose the beam profile?",
        "answer_contains": "wire scanner",
    },
    {
        "question": "What are the names of CERN's accelerators?",
        "answer_contains": "LINAC4, LEIR, LINAC3, PSB, PS, SPS, LHC",
    },
    {
        "question": "What are the cavity coupling mechanisms?",
        "answer_contains": "inductive coupling, capacitive coupling",
    },
    {
        "question": "What is the RF system?",
        "answer_contains": "acceleration, cavities, amplifiers, LLRF",
    },
    {
        "question": "What are the main components of a synchrotron?",
        "answer_contains": "dipoles, quadrupoles, sextupoles, RF cavities",
    },
    {
        "question": "What is an interlock?",
        "answer_contains": "stop beam production, beam dump",
    },
    {
        "question": "Name possible beam instabilities.",
        "answer_contains": "collective effects, longitudinal instabilities, coherent effects, incoherent effects",
    },
    {
        "question": "How is beam acceleration achieved?",
        "answer_contains": "rf cavities",
    },
    {
        "question": "How does an accelerator work?",
        "answer_contains": "injection, acceleration, extraction",
    },
    {"question": "What is the space charge effect?", "answer_contains": "beam charge"},
    {
        "question": "How many rings does the PSB have?",
        "answer_contains": "Four stacked rings",
    },
    {
        "question": "What is the name of the lattice element we use to inject/extract the beam?",
        "answer_contains": "kicker, septum",
    },
    {"question": "What is the purpose of a dipole?", "answer_contains": "steering"},
    {
        "question": "What is beam emittance?",
        "answer_contains": "total phase space area",
    },
    {
        "question": "How do we measure beam total electrical current?",
        "answer_contains": "Beam current transformer",
    },
    {
        "question": "What are the equations of motion?",
        "answer_contains": "transfer matrix",
    },
]

k_values = [1, 3, 6, 10]
max_k = max(k_values)
retriever = vectorstore.as_retriever(search_kwargs={"k": max_k})
BGE_PREFIX = "Represent this sentence for searching relevant passages: "

retrieved_per_q = []
for item in eval_set:
    docs = retriever.invoke(BGE_PREFIX + item["question"])
    # docs = retriever.invoke(item["question"])
    retrieved_per_q.append((item, docs))

recalls = []
for k in k_values:
    hits = 0
    for item, docs in retrieved_per_q:
        top_k_docs = docs[:k]   # slice to this k
        alternatives = [t.strip().lower() for t in item["answer_contains"].split(",")]
        combined = "\n".join(d.page_content.lower() for d in top_k_docs)
        found = any(term in combined for term in alternatives)

        if found:
            hits += 1
    recall = hits / len(eval_set)
    recalls.append(recall)
    print(f"Recall@{k}: {recall:.2f}")

# Plot results
plt.plot(k_values, recalls, marker="o")
plt.xlabel("k (number of retrieved chunks)")
plt.ylabel("Recall@k")
plt.title("Retrieval recall vs. k")
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.savefig("../plots/recall_curve.png", dpi=150, bbox_inches="tight")
plt.show()
