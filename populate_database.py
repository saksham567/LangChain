import argparse
import os
import shutil
## PyMUPDFLoader is a better loader with much more metadata information
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.documents import Document
## Document consist of page_content which is string, and metadata which is dictionary consisting of souce, pages etc for easier or semantic retrieval
from langchain_text_splitters import RecursiveCharacterTextSplitter
from get_embedding_function import get_embedding_function
from langchain_chroma import Chroma

CHROMA_PATH = './chroma_langchain_db'
DATA_PATH = './data'

def run(reset = False):
    if reset:
        print("✨ Clearing Database")
        clear_database()

    # Create (or update) the data store.
    documents = load_documents()
    chunks = split_documents(documents)
    add_to_chroma(chunks)

def main():

    # Check if the database should be cleared (using the --clear flag).
    
    ##This creates a command-in-line argument parser (helps accepting command line flags) for your script
    parser = argparse.ArgumentParser()

    ## --reset is the flag name, help shows up when --help, action: stores args.reset = True if --reset is passed in CLI
    parser.add_argument("--reset", action="store_true", help="Reset the database.")
    ## Reads the argument passed on the CLI and stores them in args
    args = parser.parse_args()
    run(reset = args.reset)

def load_documents():
    document_loader = PyPDFDirectoryLoader(DATA_PATH)
    return document_loader.load()

def split_documents(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200,
        length_function = len,
        is_separator_regex = False
    )
    return text_splitter.split_documents(documents)

def add_to_chroma(chunks: list[Document]):
    ## Load existing database
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function = get_embedding_function())

    ## Calculate Page IDs
    chunks_with_ids = calculate_chunk_ids(chunks)

    ## Add or Update the documents
    existing_items = db.get(include=[])
    existing_ids = set(existing_items["ids"])
    print(f"Number of existing documents in DB: {len(existing_ids)}")

    ## Only add documents that don't exist in the DB
    new_chunks = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)
    
    if len(new_chunks):
        print(f"Adding {len(new_chunks)} documents to the DB")
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        db.add_documents(new_chunks, ids = new_chunk_ids)
    else:
        print("No new docs to add")
    print("Process Complete")
        
def calculate_chunk_ids(chunks):
    last_page_id = None
    current_chunk_index = 0

    for chunk in chunks:
        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        current_page_id = f"{source}:{page}"
        
        if last_page_id == current_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0

        last_page_id = current_page_id
        chunk.metadata["id"] = f"{current_page_id}:{current_chunk_index}"

    return chunks

def clear_database():
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

if __name__ == "__main__":
    main()