from openai import OpenAI
import os
import numpy
from dotenv import load_dotenv

load_dotenv() #by default looks for .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL", "http://127.0.0.1:11434/v1"),
    api_key=os.getenv("API_KEY", "dummy"),
)


def get_embedding(text):
    response = client.embeddings.create(
        model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest"),
        input=text,
    )
    return response.data[0].embedding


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


text1 = "Python is a programming language"
text4= "Python is a programming language"
text2 = "Python is used to write AI related code snippets"
text3 = "I love eating Apples every morning"

embedding1 = get_embedding(text1)
embedding2 = get_embedding(text2)
embedding3 = get_embedding(text3)

similarity12 = cosine_similarity(embedding1, embedding2)
similarity13 = cosine_similarity(embedding1, embedding3)

print("Similarity between text1 and text2:", f"{similarity12:.2f}")
print("Similarity between text1 and text3:", f"{similarity13:.2f}")
print("Similarity between text1 and text4:", f"{cosine_similarity(embedding1, get_embedding(text4)):.2f}")