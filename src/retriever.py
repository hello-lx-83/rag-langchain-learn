"""
检索模块
负责根据查询从向量存储中检索相关文档
"""

from typing import List, Dict, Any, Optional, Union
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from src.vector_store import VectorStore
from config.config import RETRIEVER_CONFIG


class Retriever:
    """检索器类，负责从向量存储中检索相关文档"""
    
    def __init__(self,
                 vector_store: VectorStore,
                 search_type: str = RETRIEVER_CONFIG["search_type"],
                 search_kwargs: Optional[Dict[str, Any]] = None):
        """
        初始化检索器
        
        Args:
            vector_store: 向量存储实例
            search_type: 检索类型，如"similarity"或"mmr"
            search_kwargs: 检索参数
        """
        self.vector_store = vector_store
        self.search_type = search_type
        self.search_kwargs = search_kwargs or RETRIEVER_CONFIG["search_kwargs"]
        
        # 创建检索器
        self.retriever = self._create_retriever()
    
    def _create_retriever(self) -> BaseRetriever:
        """创建检索器实例"""
        return self.vector_store.as_retriever(
            search_type=self.search_type,
            search_kwargs=self.search_kwargs
        )
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """
        根据查询获取相关文档
        
        Args:
            query: 查询文本
            
        Returns:
            相关文档列表
        """
        try:
            # 使用检索器获取相关文档
            docs = self.retriever.invoke(query)
            print(f"检索到 {len(docs)} 个相关文档")
            return docs
        except Exception as e:
            print(f"检索文档失败: {e}")
            raise
    
    def get_relevant_documents_with_scores(self, query: str) -> List[tuple]:
        """
        根据查询获取相关文档及其相似度分数
        
        Args:
            query: 查询文本
            
        Returns:
            包含文档和相似度分数的元组列表
        """
        try:
            # 使用向量存储直接获取带分数的搜索结果
            docs_with_scores = self.vector_store.similarity_search_with_score(
                query, 
                k=self.search_kwargs.get("k", 4)
            )
            print(f"检索到 {len(docs_with_scores)} 个相关文档(带分数)")
            return docs_with_scores
        except Exception as e:
            print(f"检索带分数文档失败: {e}")
            raise
    
    def customize_search(self, 
                        search_type: Optional[str] = None,
                        search_kwargs: Optional[Dict[str, Any]] = None):
        """
        自定义搜索参数
        
        Args:
            search_type: 检索类型
            search_kwargs: 检索参数
        """
        if search_type is not None:
            self.search_type = search_type
        if search_kwargs is not None:
            self.search_kwargs = search_kwargs
        
        # 重新创建检索器
        self.retriever = self._create_retriever()
        print(f"检索器已更新，类型: {self.search_type}, 参数: {self.search_kwargs}")
    
    def get_search_info(self) -> Dict[str, Any]:
        """
        获取检索器信息
        
        Returns:
            包含检索器信息的字典
        """
        return {
            "search_type": self.search_type,
            "search_kwargs": self.search_kwargs,
            "vector_store": self.vector_store.get_collection_info()
        }
    
    def search_and_format(self, query: str, include_scores: bool = False) -> Dict[str, Any]:
        """
        搜索并格式化结果
        
        Args:
            query: 查询文本
            include_scores: 是否包含相似度分数
            
        Returns:
            包含格式化搜索结果的字典
        """
        try:
            if include_scores:
                # 获取带分数的搜索结果
                docs_with_scores = self.get_relevant_documents_with_scores(query)
                
                # 格式化结果
                formatted_results = []
                for i, (doc, score) in enumerate(docs_with_scores):
                    formatted_results.append({
                        "rank": i + 1,
                        "content": doc.page_content,
                        "metadata": doc.metadata,
                        "similarity_score": float(score)  # 确保分数是可序列化的
                    })
                
                return {
                    "query": query,
                    "results_count": len(formatted_results),
                    "results": formatted_results
                }
            else:
                # 获取普通搜索结果
                docs = self.get_relevant_documents(query)
                
                # 格式化结果
                formatted_results = []
                for i, doc in enumerate(docs):
                    formatted_results.append({
                        "rank": i + 1,
                        "content": doc.page_content,
                        "metadata": doc.metadata
                    })
                
                return {
                    "query": query,
                    "results_count": len(formatted_results),
                    "results": formatted_results
                }
        except Exception as e:
            print(f"搜索和格式化结果失败: {e}")
            raise


# 示例使用
if __name__ == "__main__":
    try:
        # 创建向量存储实例
        vector_store = VectorStore(pre_delete_collection=True)
        
        # 创建示例文档
        documents = [
            Document(page_content="人工智能是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统", metadata={"source": "doc1"}),
            Document(page_content="机器学习是人工智能的子集，它使计算机系统能够从经验中学习和改进", metadata={"source": "doc2"}),
            Document(page_content="深度学习是机器学习的一个子集，它使用多层神经网络来模拟人脑的工作方式", metadata={"source": "doc3"}),
            Document(page_content="自然语言处理是人工智能的一个分支，专注于计算机与人类语言之间的交互", metadata={"source": "doc4"})
        ]
        
        # 添加文档到向量存储
        vector_store.add_documents(documents)
        
        # 创建检索器实例
        retriever = Retriever(vector_store)
        
        # 执行检索
        query = "什么是深度学习"
        print(f"查询: {query}")
        
        # 获取相关文档
        docs = retriever.get_relevant_documents(query)
        print("\n相关文档:")
        for i, doc in enumerate(docs):
            print(f"{i+1}. {doc.page_content}")
        
        # 获取带分数的相关文档
        docs_with_scores = retriever.get_relevant_documents_with_scores(query)
        print("\n带分数的相关文档:")
        for i, (doc, score) in enumerate(docs_with_scores):
            print(f"{i+1}. {doc.page_content} (相似度: {score:.4f})")
        
        # 搜索并格式化结果
        formatted_results = retriever.search_and_format(query, include_scores=True)
        print("\n格式化搜索结果:")
        print(f"查询: {formatted_results['query']}")
        print(f"结果数量: {formatted_results['results_count']}")
        for result in formatted_results['results']:
            print(f"排名 {result['rank']}: {result['content'][:50]}... (相似度: {result['similarity_score']:.4f})")
        
    except Exception as e:
        print(f"示例运行失败: {e}")