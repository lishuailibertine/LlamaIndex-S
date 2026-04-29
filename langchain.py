from langchain_core.tools import create_retriever_tool
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from pydantic import Field
import requests
from typing import List


# ==============================================
# 1. 自定义【远程向量库检索器】（你只改这里！）
# ==============================================
class RemoteVectorDBRetriever(BaseRetriever):
    # 你的远程接口地址
    remote_api_url: str = "http://your-remote-vector-db/retrieve"

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        
        # ----------------------
        # 这里写你的远程调用逻辑
        # ----------------------
        try:
            # 1. 调用你的远程向量库 API
            resp = requests.post(
                self.remote_api_url,
                json={"query": query, "top_k": 3}
            )
            data = resp.json()

            # 2. 把返回结果转成 Document（必须！）
            docs = []
            for item in data.get("results", []):
                docs.append(Document(
                    page_content=item["content"],  # 你的内容字段
                    metadata={"source": "remote_db"}
                ))
            return docs

        except Exception as e:
            return [Document(page_content=f"检索失败：{str(e)}")]


# ==============================================
# 2. 用官方 create_retriever_tool 包装成工具
# ==============================================
def get_remote_retriever_tool():
    # 初始化远程检索器
    retriever = RemoteVectorDBRetriever()

    # ✅ 这就是你要的：官方 create_retriever_tool
    return create_retriever_tool(
        retriever=retriever,
        name="remote_kb_search",
        description="用于搜索私有远程知识库"
    )