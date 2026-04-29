import os
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.deepseek import DeepSeek
from llama_index.core.storage import StorageContext
from llama_index.core.storage.index_store import SimpleIndexStore
from llama_index.core.vector_stores import SimpleVectorStore
from dotenv import load_dotenv
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError("DEEPSEEK_API_KEY not found in environment variables")

llm = DeepSeek(model="deepseek-chat", api_key=api_key)
Settings.llm = llm
embel_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.embed_model = embel_model

documents = SimpleDirectoryReader("data").load_data()

# # 2. 创建本地存储上下文（会自动生成文件）
# storage_context = StorageContext.from_defaults(
#     vector_store=SimpleVectorStore(),
#     index_store=SimpleIndexStore(),
# )
# index = VectorStoreIndex.from_documents(
#     documents,
#     storage_context=storage_context
# )

# index.storage_context.persist(persist_dir="./storage")
