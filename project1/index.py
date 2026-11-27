"""Index the regulation PDFs into the vector store. Run once, before any question.

    uv run python index.py

What this script must do:
- Read every PDF in data/regulations/.
- Split the text into passages and embed them with the embedding model in config.py.
- Store the passages in an InMemoryVectorStore and save it to the file in
  config.py with dump(), keeping for each passage the document file name and
  the page number as printed in the page footer (pages counted from 1).
  You may read the PDFs with PyPDFLoader (its "page" metadata counts from 0,
  so add 1) or with pypdf directly.

Questions never re-read the PDFs: chat.py and batch.py only search this index.
Running this script again should rebuild the index from scratch.
"""

import logging

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config
from embeddings import make_embeddings

logging.getLogger("pypdf").setLevel(logging.ERROR)


def read_pages(pdf_path):
    """Return a list of (page_number, title, body) for one PDF, pages counted from 1."""
    reader = PdfReader(pdf_path)
    pages = []
    for index, page in enumerate(reader.pages):
        lines = (page.extract_text() or "").splitlines()
        title = lines[0].strip() if lines else pdf_path.stem
        body = "\n".join(lines[2:]).strip()
        pages.append((index + 1, title, body))  
    return pages


def build_passages():
    """Split every page of every PDF into passages with document and page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    passages = []
    for pdf_path in sorted(config.REGULATIONS_DIR.glob("*.pdf")):
        for page_number, title, body in read_pages(pdf_path):
            if not body:
                continue
            for chunk in splitter.split_text(body):
                passages.append(Document(
                    page_content=f"[{title}, page {page_number}]\n{chunk}",
                    metadata={"document": pdf_path.name, "page": page_number},
                ))
    return passages


def main():
    passages = build_passages()
    print(f"{len(passages)} passages from {len({p.metadata['document'] for p in passages})} PDFs")

    store = InMemoryVectorStore(make_embeddings()) 
    store.add_documents(passages)
    store.dump(str(config.VECTOR_STORE_FILE))
    print(f"saved to {config.VECTOR_STORE_FILE.name}")

    query = "last day to drop a course without a W"
    print(f"\nsample search: {query!r}")
    for doc in store.similarity_search(query, k=3):
        first_line = doc.page_content.splitlines()[1][:70]
        print(f"  {doc.metadata['document']} p.{doc.metadata['page']}: {first_line}")


if __name__ == "__main__":
    main()
