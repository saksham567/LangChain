# from langchain_community.embeddings.bedrock import BedrockEmbeddings ## This is embedding from AWS
# from langchain_community.embeddings.ollama import OllamaEmbeddings   ## Easier way to pull it from langchain_ollama

## Pulling OllamaEmbedding
from langchain_ollama import OllamaEmbeddings

def get_embedding_function():
    # embeddings = BedrockEmbeddings(
    #     credentials_profile_name = "default",region_name="us-east-1"
    # )
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )
    return embeddings