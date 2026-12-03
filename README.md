# RAG Student Answer Evaluator

A beginner-friendly Python 3.11 project that indexes teacher-provided PDF study material and will compare student answers with relevant retrieved passages.

## Stage 7: Compare answers and show PDF sources

From PowerShell in this folder:

1. Create and activate a virtual environment (recommended): `py -3.11 -m venv .venv` then `.venv\Scripts\Activate.ps1`.
2. Install packages: `python -m pip install -r requirements.txt`.
3. Run the app: `python app.py`.
4. Open the Teacher workspace, choose a text-based PDF, and select **Create / replace search index**.
5. Open the Student workspace, enter the question and answer, and select **Check answer similarity**.

PyMuPDF reads the selected file locally. The app does not upload it. A PDF made only of page images may have no selectable text; OCR is a separate future stage. The first index build may download the embedding model and take a few minutes.

### What this stage teaches

PyMuPDF extracts selectable text, and `chunking.py` divides it into overlapping passages. `indexer.py` uses Sentence Transformers to embed and save those passages in the local ChromaDB database. When a student asks a question, the same model embeds that question and ChromaDB returns the three closest passages. The model is not trained on the PDF. Creating a new index replaces the existing study-material collection.

The app retrieves the three passages closest to the question, embeds the student's answer, and compares it with each retrieved passage. It displays the closest match as a similarity percentage. That percentage is a text similarity signal, not a reliable grade: equivalent answers can use different words, and a high score does not prove correctness.

Retrieved passages include their source PDF page number. Rebuild the index after updating so ChromaDB stores the page references.
