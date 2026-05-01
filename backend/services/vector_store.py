import shutil
import tempfile

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_resume_retriever(resume_text: str):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )
    chunks = text_splitter.split_text(resume_text)

    if not chunks:
        raise ValueError("Resume text could not be split into analyzable chunks.")

    persist_dir = tempfile.mkdtemp(prefix="resume_chroma_")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vector_store = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="resume_upload",
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": min(6, len(chunks))})
    cleanup = lambda: shutil.rmtree(persist_dir, ignore_errors=True)
    return retriever, cleanup
