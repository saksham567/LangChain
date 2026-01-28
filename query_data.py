import argparse
## Vectorstore
from langchain_chroma import Chroma
##prompts
from langchain_core.prompts import ChatPromptTemplate
## Ollama
# from langchain_ollama import Ollama
from langchain_ollama import ChatOllama
from get_embedding_function import get_embedding_function

DATA_PATH = './data'
CHROMA_PATH = './chroma_langchain_db'

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""
def main():
    # Create CLI.
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.") ## passing query_text from CLI
    args = parser.parse_args() ## Reading the CLI
    query_text = args.query_text
    query_rag(query_text)

def query_rag(query_text: str):
    # Prepare the DB.
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=get_embedding_function())

    # Search the DB.
    results = db.similarity_search_with_score(query_text, k=5)

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    # print(prompt)

    model = ChatOllama(model="llama3.2:1b")
    response_text = model.invoke(prompt)

    ## Below is commented for the streamlit application
    # sources = [doc.metadata.get("id", None) for doc, _score in results]
    # formatted_response = f"Response: {response_text}\nSources: {sources}"
    # print(formatted_response)
    # return response_text

    return response_text.content

if __name__ == "__main__":
    main()