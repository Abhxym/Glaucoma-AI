import os
import glob
from pinecone import Pinecone, ServerlessSpec
import google.generativeai as genai
from sentence_transformers import SentenceTransformer

# Auto-load .env file if present (for local development)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv optional; use system environment variables in production

class GlaucomaRAGAssistant:
    def __init__(self, pinecone_api_key=None, gemini_api_key=None, index_name="glaucoma-knowledge-base"):
        self.pinecone_api_key = pinecone_api_key or os.environ.get("PINECONE_API_KEY")
        self.gemini_api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
        
        if not self.pinecone_api_key or not self.gemini_api_key:
            raise ValueError("Both PINECONE_API_KEY and GEMINI_API_KEY must be provided or set in environment variables.")
        
        # Initialize Gemini
        genai.configure(api_key=self.gemini_api_key)
        self.llm = genai.GenerativeModel('gemini-2.5-flash')
        
        # Initialize Embedder (Local to save API costs)
        print("Loading embedding model...")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.embedding_dim = self.embedder.get_sentence_embedding_dimension()
        
        # Initialize Pinecone
        print("Connecting to Pinecone...")
        self.pc = Pinecone(api_key=self.pinecone_api_key)
        self.index_name = index_name
        
        # Create index if it doesn't exist
        if self.index_name not in [idx.name for idx in self.pc.list_indexes()]:
            print(f"Creating Pinecone index '{self.index_name}'...")
            self.pc.create_index(
                name=self.index_name,
                dimension=self.embedding_dim,
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region='us-east-1'
                )
            )
        self.index = self.pc.Index(self.index_name)
        
    def build_knowledge_base(self, kb_dir="data/knowledge_base"):
        """Reads all txt files in the directory, chunks them, and upserts to Pinecone."""
        print(f"Building knowledge base from {kb_dir}...")
        txt_files = glob.glob(os.path.join(kb_dir, "*.txt"))
        if not txt_files:
            print("No text files found in knowledge base directory.")
            return
            
        vectors = []
        doc_id = 0
        for file in txt_files:
            with open(file, 'r', encoding='utf-8') as f:
                text = f.read()
                
            # Simple chunking by paragraph
            paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 20]
            
            for para in paragraphs:
                emb = self.embedder.encode(para).tolist()
                vectors.append({
                    "id": f"doc_{doc_id}",
                    "values": emb,
                    "metadata": {"text": para, "source": os.path.basename(file)}
                })
                doc_id += 1
                
        # Upsert in batches
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i+batch_size]
            self.index.upsert(vectors=batch)
        print(f"Successfully upserted {len(vectors)} knowledge chunks to Pinecone.")

    def generate_explanation(self, prediction_dict: dict, user_question: str) -> str:
        """
        Retrieves relevant guidelines from Pinecone based on the user's question and the patient's data,
        then asks Gemini to answer the question securely as a clinical assistant.
        """
        # 1. Embed the query to find relevant context
        query_emb = self.embedder.encode(user_question).tolist()
        
        # 2. Retrieve top 6 most relevant knowledge chunks
        search_results = self.index.query(
            vector=query_emb,
            top_k=6,
            include_metadata=True
        )
        
        retrieved_texts = []
        for match in search_results.get("matches", []):
            retrieved_texts.append(match["metadata"]["text"])
            
        context_str = "\n\n".join(retrieved_texts)
        
        # 3. Format the patient data
        diagnosis = prediction_dict.get("diagnosis", "Unknown")
        prob = prediction_dict.get("glaucoma_probability", 0.0) * 100
        biomarkers = prediction_dict.get("biomarkers", {})
        vcdr = biomarkers.get("vcdr", 0.0)
        
        patient_summary = f"""
[Patient Pipeline Output]
- Diagnosis: {diagnosis}
- Glaucoma Probability: {prob:.1f}%
- Vertical Cup-to-Disc Ratio (VCDR): {vcdr:.2f}
"""

        # 4. Prompt Gemini
        prompt = f"""You are a helpful, expert clinical AI assistant for ophthalmologists and patients. 
Your job is to answer the user's question based ONLY on the provided Clinical Guidelines and the Patient's Output Data.
Do NOT diagnose the patient yourself, but explain the pipeline's output. If the user asks about staging (e.g. early, advanced, or late), specifically look for VCDR thresholds in the Clinical Guidelines and compare them to the patient's VCDR to give a staged assessment.

{patient_summary}

[Relevant Clinical Guidelines]
{context_str}

User Question: {user_question}

Answer in a clear, professional, and educational tone:
"""
        response = self.llm.generate_content(prompt)
        return response.text

# Example Usage:
if __name__ == "__main__":
    # You would pass your API keys here or set them in your environment
    import sys
    print("This is a module. Import GlaucomaRAGAssistant to use it.")
