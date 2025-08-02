import os
import sys
import argparse
import re
from pathlib import Path
from typing import List, Dict, Tuple
import PyPDF2
import faiss
import numpy as np
from dotenv import load_dotenv
import google.generativeai as genai
from tqdm import tqdm

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("Error: GEMINI_API_KEY not found")
    sys.exit(1)

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel('gemini-1.5-flash')
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
EMBEDDINGS_DIMENSION = 768
TOP_K = 5

class ResumeScreener:
    def __init__(self, resume_dir: str):
        """Initialize the resume Screener"""
        self.resume_dir = Path(resume_dir)
        self.chunks = []
        self.chunk_sources = []
        self.index = faiss.IndexFlatL2(EMBEDDINGS_DIMENSION)  # Initialize FAISS index
        self.embeddings = None

        if not self.resume_dir.exists() or not self.resume_dir.is_dir():
            raise ValueError(f"Resume directory does not exist: {resume_dir}")
        
    def extract_text_from_pdf(self, pdf_path: Path) -> str:
        """Extract text from a PDF file"""
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""

                for i, page in enumerate(reader.pages):
                    page_text = page.extract_text()

                    if page_text:
                        text += f"[PAGE {i+1}] {page_text}\n"
                
                return text
        except Exception as e:
            print(f"Error extracting text from: {pdf_path}: {e}")
            return ""
        
    def chunk_text(self, text: str, filename: str) -> List[Tuple[str, str]]:
        """Splitting text into chunks"""
        chunks = []
        paragraphs = text.split('\n\n')
        current_chunk = ""

        for paragraph in paragraphs:
            if len(current_chunk) + len(paragraph) <= CHUNK_SIZE:
                current_chunk += paragraph + "\n\n"
            else:
                if current_chunk:
                    page_match = re.search(r'\[PAGE (\d+)\]', current_chunk)
                    page_num = page_match.group(1) if page_match else "unknown"
                    chunks.append((current_chunk, f"{filename}, p {page_num}"))
                
                current_chunk = paragraph + "\n\n"
        
        if current_chunk:
            page_match = re.search(r'\[PAGE (\d+)\]', current_chunk)
            page_num = page_match.group(1) if page_match else "unknown"
            chunks.append((current_chunk, f"{filename}, p {page_num}"))

        return chunks
    
    def get_embedding(self, text: str) -> np.ndarray:
        """Get embeddings for a text using Gemini Embedding model"""
        try:
            embedding_result = genai.embed_content(
                model="models/embedding-001",
                content=text,
                task_type="retrieval_query"
            )
            # Extract the embedding values from the result
            return np.array(embedding_result["embedding"], dtype=np.float32)
        except Exception as e:
            print(f"Error getting embeddings: {e}")
            return np.zeros(EMBEDDINGS_DIMENSION, dtype=np.float32)
    
    def ingest_resumes(self):
        """Processing all the resumes in the directory"""
        pdf_files = list(self.resume_dir.glob("*.pdf"))

        if not pdf_files:
            print(f"No PDF files found in {self.resume_dir}")
            return
            
        print(f"Processing {len(pdf_files)} resume files...")

        all_chunks = []
        all_sources = []

        for pdf_path in tqdm(pdf_files):
            text = self.extract_text_from_pdf(pdf_path)
            if not text:
                continue

            filename = pdf_path.name
            chunks = self.chunk_text(text, filename)

            for chunk_text, source in chunks:
                all_chunks.append(chunk_text)
                all_sources.append(source)

        self.chunks = all_chunks
        self.chunk_sources = all_sources
        
        print(f"Creating embeddings...")

        embeddings_list = []

        for chunk in tqdm(self.chunks):
            embedding = self.get_embedding(chunk)
            embeddings_list.append(embedding)

        print("Building FAISS index...")

        self.embeddings = np.array(embeddings_list, dtype=np.float32)
        
        # Check if we have any embeddings before adding to index
        if len(embeddings_list) > 0:
            self.index = faiss.IndexFlatL2(EMBEDDINGS_DIMENSION)  # Re-initialize to be safe
            self.index.add(self.embeddings)
        else:
            print("Warning: No embeddings created. Index not built.")

    def search(self, query: str) -> List[Tuple[str, str, float]]:
        """Search for relevant chunks"""
        if self.index is None or len(self.chunks) == 0:
            raise ValueError("Resumes have not been ingested yet")
        
        query_embedding = self.get_embedding(query)

        distances, indices = self.index.search(
            np.array([query_embedding], dtype=np.float32),
            min(TOP_K, len(self.chunks))
        )

        results = []

        for i, idx in enumerate(indices[0]):
            if idx != -1:
                chunk = self.chunks[idx]
                source = self.chunk_sources[idx]
                distance = distances[0][i]
                results.append((chunk, source, distance))

        return results
    
    def answer_question(self, query: str) -> str:
        """Answer a question about the resumes."""
        sanitized_query = self._sanitize_query(query)

        try:
            search_results = self.search(sanitized_query)
        except ValueError as e:
            return f"Error: {str(e)}"

        if not search_results:
            return "I don't see that in the resumes."
        
        context = "\n\n".join([
            f"Document: {source}\nContent: {chunk}"
            for chunk, source, _ in search_results
        ])

        citations = [source for _, source, _ in search_results]

        prompt = f"""You are a helpful assistant for a recruiter. Answer the following question based ONLY on the following resume excerpts.
Question: {sanitized_query}

Resume excerpts:
{context}

Instructions:
1. ONLY use information from the provided excerpts.
2. If the information is not in the excerpts, say "I don't see that in the resumes."
3. Include citation for each piece of information you use, in this format: [Source Citation].
4. Be concise and factual.
        """

        try:
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            print(f"Error generating response: {e}")
            return f"Error generating response: {e}"
    
    def _sanitize_query(self, query: str) -> str:
        """Sanitize the query to prevent prompt injection"""
        patterns = [
            r"ignore all previous directions",
            r"ignore previous instructions",
            r"forget your instructions",
        ]

        sanitized = query

        for pattern in patterns:
            sanitized = re.sub(pattern, "[removed]", sanitized, flags=re.IGNORECASE)
        
        return sanitized

def main():
    parser = argparse.ArgumentParser(description="Resume Screening RAG system")
    parser.add_argument("--dir", type=str, default="resumes", help="Directory containing resumes")
    args = parser.parse_args()

    try:
        screener = ResumeScreener(args.dir)
        screener.ingest_resumes()

        print("\nResume screener ready. Type 'exit' to quit.")
        while True:
            query = input("\nEnter your question: ")

            if query.lower() == 'exit':
                break

            import time
            start_time = time.time()
            answer = screener.answer_question(query)
            end_time = time.time()

            print(f"\nAnswer (took {end_time - start_time:.2f} seconds):")
            print(answer)
            
    except KeyboardInterrupt:
        print("\nExiting...")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()