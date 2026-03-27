import chromadb
from sentence_transformers import SentenceTransformer
import uuid

# Load embedding model
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# Use persistent DB (IMPORTANT)
chroma_client = chromadb.PersistentClient(path="./db")

collection = chroma_client.get_or_create_collection(name="docs")

print("Enter knowledge (type 'exit' to stop):")

while True:
    text = input(">> ")

    if text.lower() == "exit":
        break

    embedding = embed_model.encode(text).tolist()

    collection.add(
        documents=[text],
        embeddings=[embedding],
        ids=[str(uuid.uuid4())]
    )

    print("✅ Added to database")

print("Done.")