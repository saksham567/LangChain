# from langchain_community.embeddings.bedrock import BedrockEmbeddings ## This is embedding from AWS
# from langchain_community.embeddings.ollama import OllamaEmbeddings   ## Easier way to pull it from langchain_ollama

## Pulling OllamaEmbedding
from langchain_ollama import OllamaEmbeddings

def get_embedding_function(flag = False):
    # embeddings = BedrockEmbeddings(
    #     credentials_profile_name = "default",region_name="us-east-1"
    # )
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )
    if flag:
        vector = embeddings.embed_query("test")
        print(f"The enbedding dimension is: {len(vector)}")
    
    return embeddings

if __name__ == "__main__":
    ## Only getting the dimension count when the get_embedding_function is run through terminal
    ## and not when it is called from another python script
    get_embedding_function(flag = True)