import fitz
import os
from config import RAW_DATA_DIR

def load_pdfs():
    docs = []
    all_text = ''

    for file in os.listdir(RAW_DATA_DIR):
        if not file.lower().endswith(".pdf"):
            continue

        path = os.path.join(RAW_DATA_DIR, file)
        doc = fitz.open(path)
        for page in doc:
            all_text += page.get_text()
        return(all_text)

if __name__ == "__main__":
    docs = load_pdfs()
    print("document pages: ", docs[:50])
