import os
from groq import Groq

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()
client= Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

print("Loading embedding model...")

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

print("Connecting to ChromaDB...")

db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_model
)

print("Connected successfully!")


#changes made here 
def answer_question(question):

    results = db.similarity_search_with_relevance_scores(
        question,
        k=3
    )

    relevant_docs = []

    for doc, score in results:

        if score > 0.5:
            relevant_docs.append(doc)

    context = "\n".join(
        [doc.page_content for doc in relevant_docs]
    )

    prompt = f"""
    You are a medical document assistant.

    Rules:

    1. Answer ONLY using the provided context.
    2. If the answer is not present in the context say:
   "I could not find this information in the uploaded documents."
    3. Do not use outside knowledge.
    4. Do not make assumptions.


    Context:
    {context}

    Question:
    {question}
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return {
    "answer": response.choices[0].message.content,
    "sources": relevant_docs
}