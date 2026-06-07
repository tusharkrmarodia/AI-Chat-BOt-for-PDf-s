import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

print("Loading PDFs...")

documents = []

for file in os.listdir("data"):

    if file.endswith(".pdf"):

        print(f"Loading {file}")

        loader = PyPDFLoader(
            f"data/{file}"
        )

        docs = loader.load()

        documents.extend(docs)

print(f"Loaded {len(documents)} pages")

print("\nCreating chunks...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")
print("\nFirst Chunk:\n")
print(chunks[0].page_content[:500])



print("\nLoading embedding model...")

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

print("Embedding model loaded")

print("\nCreating vector database...")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)

print("Vector database created successfully!")