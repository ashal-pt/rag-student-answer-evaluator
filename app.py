"""Stage 2: Tkinter shell with teacher PDF text extraction.

Run with Python 3.11: python app.py
"""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import fitz  # PyMuPDF
from chunking import split_into_chunks
from indexer import evaluate_answer, retrieve_passages, save_chunks_to_database


class AnswerEvaluationApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Student Answer Evaluator")
        self.geometry("760x700")
        self.minsize(620, 600)
        self.pdf_text = ""
        self.pdf_path = ""
        self.pdf_chunks = []

        container = ttk.Frame(self, padding=24)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(1, weight=1)

        ttk.Label(container, text="Student Answer Evaluator", font=("Segoe UI", 20, "bold")).grid(row=0, column=0, pady=(0, 20))
        page_area = ttk.Frame(container)
        page_area.grid(row=1, column=0, sticky="nsew")
        page_area.rowconfigure(0, weight=1)
        page_area.columnconfigure(0, weight=1)

        self.pages = {}
        for Page in (HomePage, TeacherPage, StudentPage):
            page = Page(page_area, self)
            page.grid(row=0, column=0, sticky="nsew")
            self.pages[Page.__name__] = page
        self.show_page("HomePage")

    def show_page(self, page_name):
        self.pages[page_name].tkraise()


class HomePage(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=20)
        ttk.Label(self, text="Choose a workspace", font=("Segoe UI", 15)).pack(pady=(20, 24))
        ttk.Button(self, text="Teacher: prepare study material", command=lambda: app.show_page("TeacherPage")).pack(fill="x", pady=8)
        ttk.Button(self, text="Student: answer a question", command=lambda: app.show_page("StudentPage")).pack(fill="x", pady=8)
        ttk.Label(self, text="Stage 5: index study PDFs and retrieve passages for student questions.", wraplength=500).pack(pady=24)


class TeacherPage(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=20)
        self.app = app
        ttk.Label(self, text="Teacher workspace", font=("Segoe UI", 16, "bold")).pack(anchor="w", pady=(0, 16))
        ttk.Label(self, text="Choose a PDF. The text is extracted and split into overlapping passages on this computer.", wraplength=620).pack(anchor="w", pady=6)
        ttk.Button(self, text="Choose PDF", command=self.choose_pdf).pack(anchor="w", pady=10)
        self.file_label = ttk.Label(self, text="No PDF selected.", wraplength=620)
        self.file_label.pack(anchor="w", pady=4)
        self.summary = ttk.Label(self, text="", wraplength=620)
        self.summary.pack(anchor="w", pady=4)
        ttk.Label(self, text="First passage preview", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(12, 4))
        self.preview = tk.Text(self, height=10, wrap="word", state="disabled")
        self.preview.pack(fill="both", expand=True, pady=4)
        self.index_button = ttk.Button(self, text="Create / replace search index", command=self.create_index, state="disabled")
        self.index_button.pack(anchor="w", pady=6)
        self.index_status = ttk.Label(self, text="")
        self.index_status.pack(anchor="w", pady=2)
        ttk.Button(self, text="Back to home", command=lambda: app.show_page("HomePage")).pack(anchor="w", pady=10)

    def choose_pdf(self):
        path = filedialog.askopenfilename(title="Select study PDF", filetypes=[("PDF files", "*.pdf")])
        if not path:
            return
        try:
            with fitz.open(path) as document:
                page_texts = [page.get_text("text") for page in document]
                text = "\n".join(page_texts).strip()
                page_count = document.page_count
            if not text:
                messagebox.showwarning(
                    "No selectable text",
                    "This PDF contains no selectable text. It may be a scanned document; OCR can be added later.",
                    parent=self,
                )
                return
        except (OSError, fitz.FileDataError, fitz.EmptyFileError) as error:
            messagebox.showerror("Could not read PDF", f"Please choose a valid, readable PDF.\n\nDetails: {error}", parent=self)
            return

        self.app.pdf_path = path
        self.app.pdf_text = text
        self.app.pdf_chunks = split_into_chunks(text)
        self.index_button.config(state="normal")
        self.index_status.config(text="")
        self.file_label.config(text=f"Selected: {path}")
        self.summary.config(text=f"Extracted {len(text):,} characters from {page_count} pages and created {len(self.app.pdf_chunks)} passages (about 1,000 characters each, with overlap).")
        self.preview.config(state="normal")
        self.preview.delete("1.0", "end")
        first_chunk = self.app.pdf_chunks[0]
        self.preview.insert("1.0", first_chunk)
        self.preview.config(state="disabled")

    def create_index(self):
        if not self.app.pdf_chunks:
            return
        self.index_button.config(state="disabled")
        self.index_status.config(text="Creating embeddings and saving the local index…")
        self.update_idletasks()
        try:
            count = save_chunks_to_database(self.app.pdf_chunks)
        except Exception as error:
            self.index_status.config(text="Index creation failed.")
            messagebox.showerror(
                "Could not create index",
                f"Check that the required packages are installed and that the embedding model can be downloaded.\n\nDetails: {error}",
                parent=self,
            )
        else:
            self.index_status.config(text=f"Saved {count} passages in the local chroma_db folder.")
        finally:
            self.index_button.config(state="normal")


class StudentPage(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=20)
        ttk.Label(self, text="Student workspace", font=("Segoe UI", 16, "bold")).pack(anchor="w", pady=(0, 8))
        ttk.Label(self, text="Enter the study question. The app will find relevant passages in the teacher's indexed PDF.", wraplength=620).pack(anchor="w", pady=4)
        self.question = ttk.Entry(self)
        self.question.pack(fill="x", pady=6)
        ttk.Button(self, text="Find reference passages", command=self.search).pack(anchor="w", pady=4)
        self.result = ttk.Label(self, text="Retrieved passages will appear below.")
        self.result.pack(anchor="w", pady=4)
        self.passages = tk.Text(self, height=7, wrap="word", state="disabled")
        self.passages.pack(fill="both", expand=True, pady=4)
        ttk.Label(self, text="Student answer (scoring is the next stage)").pack(anchor="w", pady=(8, 2))
        self.answer = tk.Text(self, height=5, wrap="word")
        self.answer.pack(fill="x", pady=8)
        ttk.Button(self, text="Check answer similarity", command=self.evaluate).pack(anchor="w", pady=4)
        self.score = ttk.Label(self, text="Similarity is a text signal, not a grade.", wraplength=620)
        self.score.pack(anchor="w", pady=4)
        ttk.Button(self, text="Back to home", command=lambda: app.show_page("HomePage")).pack(anchor="w", pady=8)

    def search(self):
        self.result.config(text="Searching the local study index…")
        self.update_idletasks()
        try:
            matches = retrieve_passages(self.question.get())
        except Exception as error:
            self.result.config(text="Could not retrieve passages.")
            messagebox.showerror("Search unavailable", str(error), parent=self)
            return

        self.show_passages(matches)
        self.result.config(text=f"Found {len(matches)} relevant passages. Read them, then write your answer below.")

    def evaluate(self):
        answer = self.answer.get("1.0", "end").strip()
        self.score.config(text="Comparing your answer with the retrieved passages…")
        self.update_idletasks()
        try:
            percentage, matches, best_match = evaluate_answer(self.question.get(), answer)
        except Exception as error:
            self.score.config(text="Could not check similarity.")
            messagebox.showerror("Evaluation unavailable", str(error), parent=self)
            return

        self.show_passages(matches)
        self.result.config(text=f"Your answer's closest reference was passage {best_match + 1} of {len(matches)}.")
        self.score.config(text=f"Similarity: {percentage}% — comparison with the closest retrieved passage. This is not a grade.")

    def show_passages(self, matches):
        self.passages.config(state="normal")
        self.passages.delete("1.0", "end")
        for number, passage in enumerate(matches, start=1):
            self.passages.insert("end", f"Passage {number}\n{passage}\n\n")
        self.passages.config(state="disabled")


if __name__ == "__main__":
    AnswerEvaluationApp().mainloop()
