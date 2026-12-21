
from sentence_transformers import SentenceTransformer

# Load Embedding Model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Sample Text
texts = [
    "Convolutional Neural Networks are used in image processing.",
    "Recurrent Neural Networks are used for sequential data."
]

# Generate Embeddings
embeddings = model.encode(texts)

print("Embeddings Generated Successfully!")
print("Shape:", embeddings.shape)
print("First Embedding:", embeddings[0][:5])
