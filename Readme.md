# Resume Screener

A RAG (Retrieval-Augmented Generation) system for analyzing resumes with Google's Gemini AI.
![alt text](s2-1.png) ![alt text](s1-1.png)

## Requirements

- Python 3.7+
- PyPDF2
- FAISS
- NumPy
- Google Generative AI Python SDK
- tqdm
- python-dotenv

## Setup

1. Install dependencies:
   ```
   pip install PyPDF2 faiss-cpu numpy google-generativeai tqdm python-dotenv
   ```

2. Create a `.env` file in the project root directory with your Gemini API key:
   ```
   GEMINI_API_KEY=your_api_key_here
   ```

3. Create a directory for your resumes (default is `resumes/`).

4. Place PDF resumes in the directory.

## Usage

1. Run the script:
   ```
   python resume_screener.py --dir resumes
   ```

2. Enter questions when prompted. Examples:
   - "Who has experience with Python?"
   - "Which candidate worked at Microsoft?"
   - "List candidates with a Computer Science degree"
   - "Show me candidates with over 5 years of experience"

3. Type 'exit' to quit the program.

## How It Works

1. The system extracts text from PDF resumes
2. Text is chunked into smaller segments
3. Chunks are embedded using Gemini's embedding model
4. User queries are matched against the most relevant resume sections
5. Gemini generates answers based only on the matching sections

## Troubleshooting

- Ensure your API key is correctly set in the `.env` file
- Check that resume PDFs are readable and not password-protected
- If no results are found, try rephrasing your query