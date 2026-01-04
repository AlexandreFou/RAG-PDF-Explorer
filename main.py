import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Load the PDF document
def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

sample_pdf =load_pdf("Sample.pdf")
sample_pdf = sample_pdf.replace("\n", " ")      # remplacer les sauts de ligne par des espaces
sample_pdf = " ".join(sample_pdf.split())       # supprimer doubles espaces


# Split the text into chunks
def split_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

text_chunks = split_text(sample_pdf)

#create the embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(text_chunks)

#Create a FAISS index
dimension =embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

#Question
question = "Quand ont commencées les premières recherches sur l'IA ?"
question_embedding = model.encode([question])

#Search the index k = 2
distances, indices = index.search(question_embedding, k=2)

#display results
print("Question:\n", question)
print("Top 2 meilleurs chunks:")
for idx in indices[0]:
    print("\n", text_chunks[idx])



