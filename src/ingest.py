import os

import fitz

from config import RAW_DATA_DIR


def load_pdfs(data_dir=RAW_DATA_DIR):
    """Return one record per non-empty PDF page."""
    docs = []
    for file in sorted(os.listdir(data_dir)):
        if not file.lower().endswith(".pdf"):
            continue

        path = os.path.join(data_dir, file)
        with fitz.open(path) as doc:
            for page_num, page in enumerate(doc, start=1):
                text = page.get_text().strip()
                if not text:
                    continue
                docs.append(
                    {
                        "source": file,
                        "page": page_num,
                        "text": text,
                    }
                )
    return docs


if __name__ == "__main__":
    docs = load_pdfs()
    print(f"pages: {len(docs)}")
    if docs:
        print(docs[0]["source"], "page", docs[0]["page"])
        print(docs[0]["text"][:200])
