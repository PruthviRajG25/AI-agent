import os
import numpy
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv() #by default looks for .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL", "http://127.0.0.1:11434/v1"),
    api_key=os.getenv("API_KEY", "dummy")
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")
KB_FOLDER = os.getenv("KB_FOLDER", "knowledge_base")


#Get the embedding of a text from Embedding model
def get_embedding(text):
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding

#Get the cosine similarity between two vectors
def cosine_similarity(A, B):
    vector_a = numpy.asarray(A, dtype=float)
    vector_b = numpy.asarray(B, dtype=float)
    if vector_a.ndim != 1 or vector_b.ndim != 1:
        raise ValueError("Embeddings must be one-dimensional.")
    if vector_a.shape != vector_b.shape:
        raise ValueError("Embeddings must have the same dimensions.")
    norm_a = numpy.linalg.norm(vector_a)
    norm_b = numpy.linalg.norm(vector_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(numpy.dot(vector_a, vector_b) / (norm_a * norm_b))


#Load the documents
def load_documents(folder=KB_FOLDER):
    documents = []
    
    if not os.path.isdir(folder):
        return documents

    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder, filename)
        with open(path, "r", encoding="utf-8") as f:
            documents.append(
                {
                    "source": filename,
                    "text":f.read(),
                }
            )
        
    return documents

#Add embeddings in the documents
def add_embeddings(documents):
    for document in documents:
        vector = get_embedding(document["text"])
        document["vector"] = vector
    
    return documents


#Search method to search the top_k documents for a user_query
def search(query, documents, top_k=3):
    query_vector = get_embedding(query)

    results = []
    for document in documents:
        score = cosine_similarity(query_vector, document["vector"])
        results.append(
            {
                "score" : float(score),
                "source": document["source"],
                "text": document["text"],
                "size": len(document["text"])
            }
        )

    results.sort(key=lambda rec: rec["score"], reverse=True)
    return results[:top_k]
    

#testing method
def test(user_query, documents, top_k=3):
    print(f"\nUser Query: {user_query}\n")

    results = search(user_query, documents, top_k)

    for r in results:
        print(f" {r['score']:.2f} - {r['source']} - {r['size']} characters)")
    
    

def main():
    try:
        documents = load_documents()
        documents = add_embeddings(documents)

        print(f"We have embedded {len(documents)} documents")
        test("steps for interviewing?", documents, 3)
    except KeyboardInterrupt:
        print("\nStopped by user. Exiting safely.")


if __name__ == "__main__":
    main()
