"""
向量存储模块
负责使用PostgreSQL存储和检索文本嵌入向量
"""

import os
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector
from langchain_community.embeddings import OllamaEmbeddings
from config.config import POSTGRES_CONFIG, OLLAMA_CONFIG, VECTOR_STORE_CONFIG


class VectorStore:
    """向量存储类，使用PostgreSQL存储和检索文本嵌入向量"""
    
    def __init__(self,
                 embedding_model: Optional[str] = None,
                 collection_name: Optional[str] = None,
                 pre_delete_collection: Optional[bool] = None):
        """
        初始化向量存储
        
        Args:
            embedding_model: 嵌入模型名称
            collection_name: 向量集合名称
            pre_delete_collection: 是否在初始化时删除现有集合
        """
        # 设置参数
        self.embedding_model = embedding_model or OLLAMA_CONFIG["embedding_model"]
        self.collection_name = collection_name or VECTOR_STORE_CONFIG["collection_name"]
        self.pre_delete_collection = pre_delete_collection if pre_delete_collection is not None else VECTOR_STORE_CONFIG["pre_delete_collection"]
        
        # 创建嵌入模型
        self.embeddings = self._create_embeddings()
        
        # 创建PostgreSQL连接字符串
        self.connection_string = self._create_connection_string()
        
        # 初始化向量存储
        self.vectorstore = None
        self._initialize_vectorstore()
    
    def _create_embeddings(self) -> Embeddings:
        """创建嵌入模型实例"""
        return OllamaEmbeddings(
            base_url=OLLAMA_CONFIG["base_url"],
            model=self.embedding_model
        )
    
    def _create_connection_string(self) -> str:
        """创建PostgreSQL连接字符串"""
        return (
            f"postgresql+psycopg2://{POSTGRES_CONFIG['username']}:{POSTGRES_CONFIG['password']}"
            f"@{POSTGRES_CONFIG['host']}:{POSTGRES_CONFIG['port']}/{POSTGRES_CONFIG['database']}"
        )
    
    def _initialize_vectorstore(self):
        """初始化向量存储"""
        try:
            self.vectorstore = PGVector(
                embeddings=self.embeddings,
                collection_name=self.collection_name,
                connection=self.connection_string,
                pre_delete_collection=self.pre_delete_collection
            )
            print(f"向量存储初始化成功，集合名称: {self.collection_name}")
        except Exception as e:
            print(f"向量存储初始化失败: {e}")
            raise
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        添加文档到向量存储
        
        Args:
            documents: 要添加的文档列表
            
        Returns:
            添加的文档ID列表
        """
        if not documents:
            return []
        
        try:
            # 添加文档到向量存储
            ids = self.vectorstore.add_documents(documents)
            print(f"成功添加 {len(documents)} 个文档到向量存储")
            return ids
        except Exception as e:
            print(f"添加文档到向量存储失败: {e}")
            raise
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """
        执行相似度搜索
        
        Args:
            query: 查询文本
            k: 返回的最相似文档数量
            
        Returns:
            最相似的文档列表
        """
        try:
            # 执行相似度搜索
            docs = self.vectorstore.similarity_search(query, k=k)
            print(f"找到 {len(docs)} 个相似文档")
            return docs
        except Exception as e:
            print(f"相似度搜索失败: {e}")
            raise
    
    def similarity_search_with_score(self, query: str, k: int = 4) -> List[tuple]:
        """
        执行带分数的相似度搜索
        
        Args:
            query: 查询文本
            k: 返回的最相似文档数量
            
        Returns:
            包含文档和相似度分数的元组列表
        """
        try:
            # 执行带分数的相似度搜索
            docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=k)
            print(f"找到 {len(docs_with_scores)} 个相似文档(带分数)")
            return docs_with_scores
        except Exception as e:
            print(f"带分数的相似度搜索失败: {e}")
            raise
    
    def max_marginal_relevance_search(self, query: str, k: int = 4, fetch_k: int = 20) -> List[Document]:
        """
        执行最大边际相关性搜索(MMR)
        这种方法在相关性和多样性之间取得平衡
        
        Args:
            query: 查询文本
            k: 返回的文档数量
            fetch_k: 初始检索的文档数量
            
        Returns:
            最相关且多样化的文档列表
        """
        try:
            # 执行MMR搜索
            docs = self.vectorstore.max_marginal_relevance_search(query, k=k, fetch_k=fetch_k)
            print(f"找到 {len(docs)} 个MMR文档")
            return docs
        except Exception as e:
            print(f"MMR搜索失败: {e}")
            raise
    
    def delete_collection(self):
        """删除整个向量集合"""
        try:
            self.vectorstore.delete_collection()
            print(f"成功删除向量集合: {self.collection_name}")
        except Exception as e:
            print(f"删除向量集合失败: {e}")
            raise
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        获取向量集合信息
        
        Returns:
            包含集合信息的字典
        """
        try:
            # 获取集合中的文档数量
            # 注意：PGVector可能不直接提供获取集合信息的方法
            # 这里返回基本信息
            return {
                "collection_name": self.collection_name,
                "embedding_model": self.embedding_model,
                "connection_string": self.connection_string.replace(POSTGRES_CONFIG['password'], '***')
            }
        except Exception as e:
            print(f"获取集合信息失败: {e}")
            return {}
    
    def as_retriever(self, search_type: str = "similarity", search_kwargs: Optional[Dict] = None):
        """
        将向量存储转换为检索器
        
        Args:
            search_type: 检索类型，如"similarity"或"mmr"
            search_kwargs: 检索参数
            
        Returns:
            检索器实例
        """
        if search_kwargs is None:
            search_kwargs = {"k": 4}
        
        try:
            retriever = self.vectorstore.as_retriever(
                search_type=search_type,
                search_kwargs=search_kwargs
            )
            print(f"创建检索器成功，类型: {search_type}")
            return retriever
        except Exception as e:
            print(f"创建检索器失败: {e}")
            raise


# 示例使用
if __name__ == "__main__":
    # 创建示例文档
    documents = [
        Document(page_content="人工智能是计算机科学的一个分支", metadata={"source": "doc1"}),
        Document(page_content="机器学习是人工智能的子集", metadata={"source": "doc2"}),
        Document(page_content="深度学习使用多层神经网络", metadata={"source": "doc3"})
    ]
    
    try:
        # 创建向量存储实例
        vector_store = VectorStore(pre_delete_collection=True)
        
        # 添加文档
        ids = vector_store.add_documents(documents)
        print(f"添加的文档ID: {ids}")
        
        # 执行相似度搜索
        query = "什么是深度学习"
        results = vector_store.similarity_search(query, k=2)
        
        # 打印搜索结果
        print(f"\n查询: {query}")
        print("搜索结果:")
        for i, doc in enumerate(results):
            print(f"{i+1}. {doc.page_content} (来源: {doc.metadata.get('source', '未知')})")
        
        # 获取集合信息
        info = vector_store.get_collection_info()
        print(f"\n集合信息: {info}")
        
    except Exception as e:
        print(f"示例运行失败: {e}")