"""
文本分割模块
负责将长文档分割为可管理的文本块，以便进行向量化处理
"""

from typing import List, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.config import TEXT_SPLITTER_CONFIG


class TextSplitter:
    """文本分割器类，负责将文档分割为文本块"""
    
    def __init__(self, 
                 chunk_size: int = TEXT_SPLITTER_CONFIG["chunk_size"],
                 chunk_overlap: int = TEXT_SPLITTER_CONFIG["chunk_overlap"],
                 separators: List[str] = TEXT_SPLITTER_CONFIG["separators"]):
        """
        初始化文本分割器
        
        Args:
            chunk_size: 每个文本块的大小(字符数)
            chunk_overlap: 文本块之间的重叠字符数
            separators: 分割优先级列表
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators
        
        # 创建RecursiveCharacterTextSplitter实例
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
            is_separator_regex=False
        )
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        分割文档列表
        
        Args:
            documents: 要分割的文档列表
            
        Returns:
            分割后的文档块列表
        """
        if not documents:
            return []
        
        # 使用分割器分割文档
        split_docs = self.splitter.split_documents(documents)
        
        # 为每个文档块添加额外的元数据
        for i, doc in enumerate(split_docs):
            # 添加文档块索引
            doc.metadata["chunk_index"] = i
            
            # 添加分割参数信息
            doc.metadata["chunk_size"] = self.chunk_size
            doc.metadata["chunk_overlap"] = self.chunk_overlap
            
            # 添加字符数统计
            doc.metadata["char_count"] = len(doc.page_content)
        
        return split_docs
    
    def split_text(self, text: str) -> List[str]:
        """
        分割纯文本
        
        Args:
            text: 要分割的文本
            
        Returns:
            分割后的文本块列表
        """
        if not text:
            return []
        
        return self.splitter.split_text(text)
    
    def get_split_info(self, documents: List[Document]) -> dict:
        """
        获取分割统计信息
        
        Args:
            documents: 原始文档列表
            
        Returns:
            包含分割统计信息的字典
        """
        if not documents:
            return {
                "original_docs": 0,
                "split_docs": 0,
                "total_chars": 0,
                "avg_chunk_size": 0
            }
        
        # 计算原始文档的总字符数
        total_chars = sum(len(doc.page_content) for doc in documents)
        
        # 分割文档
        split_docs = self.split_documents(documents)
        
        # 计算分割后的统计信息
        split_docs_count = len(split_docs)
        avg_chunk_size = sum(len(doc.page_content) for doc in split_docs) / split_docs_count if split_docs_count > 0 else 0
        
        return {
            "original_docs": len(documents),
            "split_docs": split_docs_count,
            "total_chars": total_chars,
            "avg_chunk_size": avg_chunk_size
        }
    
    def customize_splitter(self, 
                          chunk_size: Optional[int] = None,
                          chunk_overlap: Optional[int] = None,
                          separators: Optional[List[str]] = None):
        """
        自定义分割器参数
        
        Args:
            chunk_size: 每个文本块的大小(字符数)
            chunk_overlap: 文本块之间的重叠字符数
            separators: 分割优先级列表
        """
        if chunk_size is not None:
            self.chunk_size = chunk_size
        if chunk_overlap is not None:
            self.chunk_overlap = chunk_overlap
        if separators is not None:
            self.separators = separators
        
        # 重新创建分割器
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False
        )


# 示例使用
if __name__ == "__main__":
    # 创建示例文档
    sample_text = """
    人工智能(AI)是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统。
    这些任务包括学习、推理、问题解决、感知和语言理解。
    
    机器学习是人工智能的一个子集，它使计算机系统能够从经验中学习和改进，而无需明确编程。
    机器学习算法通过训练数据构建数学模型，以便对新数据做出预测或决策。
    
    深度学习是机器学习的一个子集，它使用多层神经网络来模拟人脑的工作方式。
    深度学习在图像识别、自然语言处理和语音识别等领域取得了重大突破。
    """
    
    # 创建文本分割器实例
    splitter = TextSplitter(chunk_size=200, chunk_overlap=50)
    
    # 分割文本
    chunks = splitter.split_text(sample_text)
    
    # 打印分割结果
    print(f"原始文本长度: {len(sample_text)} 字符")
    print(f"分割后块数: {len(chunks)}")
    print("-" * 50)
    
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}):")
        print(chunk)
        print("-" * 50)