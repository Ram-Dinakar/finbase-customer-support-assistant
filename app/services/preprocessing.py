import re
import sys
from app.services.document_loader import load_all_pdfs


def clean_financial_text(text: str) -> str:
    """Normalize currency symbols, whitespace, and broken PDF characters."""
    text = re.sub(r"(?:Rs\.?|INR|â‚¹|\ufffd)\s*(?=\d)", "₹", text, flags=re.IGNORECASE)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    cleaned_lines = []
    blank_count = 0
    for line in lines:
        if not line:
            blank_count += 1
            if blank_count <= 1:
                cleaned_lines.append("")
        else:
            blank_count = 0
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def extract_doc_id(text: str, fallback: str) -> str:
    """Pull Document ID (e.g., FB-SAV-2026) if present for richer citations."""
    match = re.search(r"Document ID:\s*([A-Z0-9-]+)", text)
    return match.group(1) if match else fallback


def get_clean_overlap(text: str, max_overlap: int) -> str:
    """Extract tail overlap starting at a clean newline or word boundary."""
    if len(text) <= max_overlap:
        return text
    tail = text[-max_overlap:]
    # Prefer starting at the first newline or space inside the tail
    newline_pos = tail.find("\n")
    if newline_pos != -1 and newline_pos < len(tail) - 10:
        return tail[newline_pos + 1:].strip()
    space_pos = tail.find(" ")
    if space_pos != -1:
        return tail[space_pos + 1:].strip()
    return tail.strip()


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 550,
    chunk_overlap: int = 90,
) -> list[dict]:
    """
    Split cleaned pages into overlapping chunks while keeping table rows
    and currency figures intact.
    """
    all_chunks = []

    for page_item in pages:
        cleaned = clean_financial_text(page_item["text"])
        if not cleaned:
            continue

        source = page_item["source"]
        page_num = page_item["page"]
        doc_id = extract_doc_id(cleaned, fallback=source)

        blocks = cleaned.split("\n\n")
        current_chunk = ""
        chunk_index = 0

        for block in blocks:
            candidate = f"{current_chunk}\n\n{block}".strip() if current_chunk else block

            if len(candidate) <= chunk_size:
                current_chunk = candidate
            else:
                if current_chunk:
                    chunk_index += 1
                    all_chunks.append({
                        "chunk_id": f"{source}_p{page_num}_c{chunk_index}",
                        "text": current_chunk,
                        "metadata": {
                            "source": source,
                            "page": page_num,
                            "doc_id": doc_id,
                            "chunk_index": chunk_index,
                        },
                    })
                    overlap_text = get_clean_overlap(current_chunk, chunk_overlap)
                    current_chunk = f"{overlap_text}\n\n{block}".strip()
                else:
                    # Split oversized block by lines so rows/figures never split mid-number
                    lines = block.split("\n")
                    line_buf = ""
                    for line in lines:
                        test_buf = f"{line_buf}\n{line}".strip() if line_buf else line
                        if len(test_buf) <= chunk_size:
                            line_buf = test_buf
                        else:
                            if line_buf:
                                chunk_index += 1
                                all_chunks.append({
                                    "chunk_id": f"{source}_p{page_num}_c{chunk_index}",
                                    "text": line_buf,
                                    "metadata": {
                                        "source": source,
                                        "page": page_num,
                                        "doc_id": doc_id,
                                        "chunk_index": chunk_index,
                                    },
                                })
                                overlap_text = get_clean_overlap(line_buf, chunk_overlap)
                                line_buf = f"{overlap_text}\n{line}".strip()
                            else:
                                line_buf = line
                    current_chunk = line_buf

        if current_chunk:
            chunk_index += 1
            all_chunks.append({
                "chunk_id": f"{source}_p{page_num}_c{chunk_index}",
                "text": current_chunk,
                "metadata": {
                    "source": source,
                    "page": page_num,
                    "doc_id": doc_id,
                    "chunk_index": chunk_index,
                },
            })

    return all_chunks


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raw_pages = load_all_pdfs()
    chunks = chunk_pages(raw_pages)
    print(f"Total chunks created: {len(chunks)}\n")
    for sample in chunks[:2]:
        print(f"--- {sample['chunk_id']} | Metadata: {sample['metadata']} ---")
        print(sample["text"])
        print()
