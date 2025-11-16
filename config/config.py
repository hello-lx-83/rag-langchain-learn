"""
项目配置文件
包含数据库连接、模型配置和其他参数设置
"""

from typing import Dict, Any
import os

# PostgreSQL数据库配置
POSTGRES_CONFIG: Dict[str, Any] = {
    "type": "postgres",
    "host": "127.0.0.1",
    "port": 5435,
    "username": "postgres",
    "password": "123456",
    "database": "langchain-demo"
}

# Ollama配置
OLLAMA_CONFIG: Dict[str, str] = {
    "base_url": "http://localhost:11434",
    "chat_model": "qwen2.5:7b",  # 用于生成回答的聊天模型
    "embedding_model": "quentinz/bge-large-zh-v1.5:latest"  # 用于文本嵌入的模型
}

# 文本分割配置
TEXT_SPLITTER_CONFIG: Dict[str, Any] = {
    "chunk_size": 1000,  # 每个文本块的大小(字符数)
    "chunk_overlap": 200,  # 文本块之间的重叠字符数
    "separators": ["\n\n", "\n", " ", ""]  # 分割优先级
}

# 向量存储配置
VECTOR_STORE_CONFIG: Dict[str, Any] = {
    "collection_name": "langchain_demo",  # 向量集合名称
    "distance_strategy": "cosine",  # 相似度计算策略
    "pre_delete_collection": False  # 是否在初始化时删除现有集合
}

# 检索配置
RETRIEVER_CONFIG: Dict[str, Any] = {
    "search_type": "similarity",  # 检索类型: similarity, mmr
    "search_kwargs": {
        "k": 4  # 检索的文档数量
    }
}

# 生成配置
GENERATOR_CONFIG: Dict[str, Any] = {
    "temperature": 0.1,  # 生成温度(0-1, 越低越确定性)
    "max_tokens": 1000,  # 最大生成token数
    "top_p": 0.9,  # 核采样概率
    "verbose": True  # 是否打印详细日志
}

# RAG链配置
RAG_CHAIN_CONFIG: Dict[str, Any] = {
    "return_source_documents": True,  # 是否返回源文档
    "verbose": True  # 是否打印详细日志
}

# 示例文档路径
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
SAMPLE_DOCUMENT_PATH = os.path.join(DATA_DIR, "sample.txt")