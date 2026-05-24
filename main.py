# ============================================================
# IMPORTS
# ============================================================

import time

# ChatOllama: the local LLM model that generates responses
# OllamaEmbeddings: converts text into numbers (vectors) so we can search it
from langchain_ollama import ChatOllama, OllamaEmbeddings

# ChatPromptTemplate: defines the structure of messages sent to the model
# MessagesPlaceholder: a slot in the prompt where conversation history gets inserted
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate

# StrOutputParser: converts the model's raw output into a plain string
from langchain_core.output_parsers import StrOutputParser

# HumanMessage / AIMessage: represent individual messages in the conversation history
from langchain_core.messages import HumanMessage, AIMessage

# PyPDFLoader: reads and extracts text from PDF files
# TextLoader: reads plain .txt files
from langchain_community.document_loaders import PyPDFLoader, TextLoader

# RecursiveCharacterTextSplitter: splits large documents into smaller chunks
# so the model can process them (models have a token/context limit)
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Chroma: a vector database that stores and searches through your document chunks
from langchain_community.vectorstores import Chroma

# IMPROVEMENT 1 — HYBRID SEARCH
# BM25Retriever: keyword based retriever that searches for exact word matches
# EnsembleRetriever: combines multiple retrievers into one (semantic + keyword)
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

# IMPROVEMENT 2 — RERANKING
# Takes the retrieved chunks and reranks them by relevance before sending to the model
# FlashrankRerank runs locally — no API key needed
# ContextualCompressionRetriever: wraps our retriever with the reranker
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank

import logging
logging.getLogger("httpx").setLevel(logging.WARNING)

# ============================================================
# STEP 1 — LOAD YOUR DOCUMENTS
# ============================================================

print("Loading document 1...")
loader1 = PyPDFLoader("main.pdf")

print("Loading document 2...")
loader2 = PyPDFLoader("api_error_codes.pdf")

docs1 = loader1.load()
docs2 = loader2.load()

# Tag each document with its filename so we know which PDF each chunk came from
# IMPROVEMENT 5 — SHOW SOURCES (metadata tagging happens here at load time)
for doc in docs1:
    doc.metadata["source"] = "main.pdf"
for doc in docs2:
    doc.metadata["source"] = "api_error_codes.pdf"

print("Combining documents...")
docs = docs1 + docs2


# ============================================================
# STEP 2 — SPLIT INTO CHUNKS
# ============================================================

# IMPROVEMENT 4 — INCREASED CHUNK OVERLAP
# chunk_overlap increased from 50 to 150 so answers split across
# chunk boundaries are less likely to be lost
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=150)
chunks = splitter.split_documents(docs)


# ============================================================
# STEP 3 — EMBED AND STORE IN VECTOR DATABASE
# ============================================================

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma.from_documents(chunks, embeddings)

# IMPROVEMENT 1 — HYBRID SEARCH
# Semantic retriever: finds chunks by meaning using embeddings
semantic_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# Keyword retriever: finds chunks by exact word matches using BM25 algorithm
# Great for specific names, numbers, and technical terms
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 5

# Combine both retrievers with equal weighting (50% semantic, 50% keyword)
# This gives us the best of both worlds
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, semantic_retriever],
    weights=[0.5, 0.5]
)

# IMPROVEMENT 2 — RERANKING
# Fetch chunks using the hybrid retriever, then rerank them by relevance
# This ensures the most relevant chunks are at the top before sending to the model
reranker = FlashrankRerank()
retriever = ContextualCompressionRetriever(
    base_compressor=reranker,
    base_retriever=ensemble_retriever
)

print("Document ready!\n" + "-" * 40)


# ============================================================
# STEP 4 — SET UP THE CHAT MODEL AND PROMPT
# ============================================================

model = ChatOllama(model="llama3.2", temperature=0.2)

# IMPROVEMENT 3 — QUERY REWRITING
# Before searching the document, we rewrite the user's question
# to be more search friendly and specific
# This improves the chances of finding the right chunks
rewrite_prompt = PromptTemplate.from_template("""
Rewrite this question to be more specific and search friendly.
Return only the rewritten question, nothing else.
Question: {question}
""")
rewrite_chain = rewrite_prompt | model | StrOutputParser()

# Main conversation prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a confident assistant. Answer directly and only from the context below.
Never say the information is hypothetical or that you lack real-time data.
If the answer is in the context, state it as fact.
Context: {context}"""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

chain = prompt | model | StrOutputParser()
history = []


# ============================================================
# STEP 5 — CONVERSATION LOOP
# ============================================================
print("Chat with your document! (type 'quit' to exit)\n")
response_times = []

while True:
    user_input = input("You: ")

    if user_input.lower() == "quit":
        break

    # IMPROVEMENT 3 — QUERY REWRITING
    # Rewrite the question before searching to improve retrieval accuracy
    rewritten = rewrite_chain.invoke({"question": user_input})
    print(f"  Rewritten question for retrieval: {rewritten}")  # Show the rewritten question for transparency

    # Retrieve and rerank chunks using the rewritten question
    context_docs = retriever.invoke(rewritten)

    # IMPROVEMENT 5 — SHOW SOURCES
    # Print which document and chunk each answer came from
    # Helps you understand and debug where answers are coming from
    print("\n  Sources used:")
    for doc in context_docs:
        source = doc.metadata.get("source", "unknown")
        preview = doc.page_content[:80].replace("\n", " ")
        print(f"  [{source}] {preview}...")
    print()

    context = "\n".join([d.page_content for d in context_docs])

    start_time = time.time()

    response = chain.invoke({
        "question": user_input,
        "history": history,
        "context": context
    })

    elapsed = time.time() - start_time
    response_times.append(elapsed)

    print(f"AI: {response}")
    print(f"    Response time: {elapsed:.2f}s\n")

    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=response))

# ============================================================
# SESSION SUMMARY
# ============================================================
if response_times:
    avg = sum(response_times) / len(response_times)
    print("-" * 40)
    print(f"Session Summary")
    print("-" * 40)
    print(f"Total questions asked : {len(response_times)}")
    print(f"Average response time : {avg:.2f}s")
    print(f"Fastest response      : {min(response_times):.2f}s")
    print(f"Slowest response      : {max(response_times):.2f}s")
    print("-" * 40)