
import os
import json
from pathlib import Path

from pypdf import PdfReader
from docx import Document


# Project folders
DOCS_FOLDER = Path("docs")
OUTPUT_FOLDER = Path("outputs")

OUTPUT_FOLDER.mkdir(exist_ok=True)
DOCS_FOLDER.mkdir(exist_ok=True)


def extract_pdf(file_path):
    """Extract text from every page of a PDF."""

    records = []

    reader = PdfReader(file_path)

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            records.append({
                "source": file_path.name,
                "page": page_number,
                "text": text.strip()
            })

    return records


def extract_docx(file_path):
    """Extract paragraphs from a Word document."""

    document = Document(file_path)

    paragraphs = [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    text = "\n".join(paragraphs)

    if not text:
        return []

    return [{
        "source": file_path.name,
        "page": 1,
        "text": text
    }]


def extract_txt(file_path):
    """Extract text from a TXT file."""

    with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
        text = file.read()

    if not text.strip():
        return []

    return [{
        "source": file_path.name,
        "page": 1,
        "text": text.strip()
    }]


def process_documents():
    all_records = []

    supported_extensions = [".pdf", ".docx", ".txt"]

    files = [
        file for file in DOCS_FOLDER.iterdir()
        if file.is_file() and file.suffix.lower() in supported_extensions
    ]

    print("\nDOCUMENT PROCESSING")
    print("-" * 40)

    if not files:
        print("No supported documents found in the docs folder.")
        print("Add PDF, DOCX, or TXT files and run again.")
        return

    for file_path in files:
        try:
            extension = file_path.suffix.lower()

            if extension == ".pdf":
                records = extract_pdf(file_path)

            elif extension == ".docx":
                records = extract_docx(file_path)

            elif extension == ".txt":
                records = extract_txt(file_path)

            all_records.extend(records)

            print(f"Processed: {file_path.name}")
            print(f"Extracted records: {len(records)}")

        except Exception as error:
            print(f"Error processing {file_path.name}: {error}")

    output_file = OUTPUT_FOLDER / "extracted_documents.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(all_records, file, indent=4, ensure_ascii=False)

    print("\nPROCESSING SUMMARY")
    print("-" * 40)
    print(f"Total files found: {len(files)}")
    print(f"Total extracted records: {len(all_records)}")
    print(f"Output saved to: {output_file}")

    if all_records:
        print("\nSample extracted text:")
        print(all_records[0]["text"][:300])


if __name__ == "__main__":
    process_documents()
