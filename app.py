from flask import Flask, request, jsonify
from flask_cors import CORS
import chromadb
from sentence_transformers import SentenceTransformer
import ollama

app = Flask(__name__)
CORS(app)

# Load embedding model
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# Connect to persistent DB
chroma_client = chromadb.PersistentClient(path="./db")
collection = chroma_client.get_or_create_collection(name="docs")


@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json.get("message", "")

    if not user_input:
        return jsonify({"response": "Please enter a message."})

    # Convert to embedding
    query_embedding = embed_model.encode(user_input).tolist()

    # Search similar docs
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    retrieved_docs = results.get("documents", [[]])[0]

    print("\n--- DEBUG ---")
    print("User:", user_input)
    print("Retrieved:", retrieved_docs)
    print("-------------\n")

    # If nothing found
    if not retrieved_docs:
        return jsonify({
            "response": "I don't have that information in my database."
        })

    context = " ".join(retrieved_docs)

    # Generate response from Ollama
    response = ollama.chat(
        model="llama3",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer ONLY using the provided context. "
                    "If answer not in context, say: "
                    "'I don't have that information in my database.'"
                )
            },
            {
                "role": "user",
                "content": f"Context: {context}\nQuestion: {user_input}"
            }
        ]
    )

    return jsonify({
        "response": response["message"]["content"]
    })


if __name__ == "__main__":
    app.run(debug=True)