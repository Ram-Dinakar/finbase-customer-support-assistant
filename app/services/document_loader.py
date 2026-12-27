from pathlib import Path
import pymupdf  # Replaces deprecated 'import fitz'

# Automatically resolves to: finbase-customer-support-assistant/data
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"

def load_all_pdfs(data_dir: Path = DATA_DIR) -> list[dict]:
    if not data_dir.exists():
        print(f"Directory not found: {data_dir}")
        return []

    pdf_files = sorted(data_dir.glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF(s) in {data_dir}")

    extracted_pages = []
    for pdf_path in pdf_files:
        doc = pymupdf.open(pdf_path)
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")
            extracted_pages.append({
                "source": pdf_path.name,
                "page": page_num,
                "text": text,
            })
        doc.close()

    return extracted_pages

if __name__ == "__main__":
    pages = load_all_pdfs()
    print(f"Total pages extracted across all PDFs: {len(pages)}")
