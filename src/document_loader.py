"""
文档加载模块
负责从各种来源加载文档，并将其转换为LangChain的Document对象
"""

import os
from typing import List, Optional, Union
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredMarkdownLoader,
    DirectoryLoader
)
from config.config import SAMPLE_DOCUMENT_PATH


class DocumentLoader:
    """文档加载器类，支持多种文档格式的加载"""
    
    def __init__(self):
        """初始化文档加载器"""
        self.supported_formats = {
            ".txt": self._load_text,
            ".pdf": self._load_pdf,
            ".docx": self._load_docx,
            ".md": self._load_markdown,
            ".markdown": self._load_markdown
        }
    
    def load_document(self, file_path: str) -> List[Document]:
        """
        加载单个文档
        
        Args:
            file_path: 文档路径
            
        Returns:
            包含文档内容的Document对象列表
            
        Raises:
            ValueError: 当文件格式不支持时
            FileNotFoundError: 当文件不存在时
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        # 获取文件扩展名
        _, ext = os.path.splitext(file_path.lower())
        
        # 根据文件扩展名选择加载方法
        if ext in self.supported_formats:
            loader_func = self.supported_formats[ext]
            return loader_func(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")
    
    def load_directory(self, directory_path: str, glob_pattern: str = "**/*.*") -> List[Document]:
        """
        加载目录中的所有文档
        
        Args:
            directory_path: 目录路径
            glob_pattern: 文件匹配模式，默认为所有文件
            
        Returns:
            包含所有文档内容的Document对象列表
        """
        if not os.path.exists(directory_path):
            raise FileNotFoundError(f"目录不存在: {directory_path}")
        
        # 使用DirectoryLoader加载目录中的所有文档
        loader = DirectoryLoader(
            directory_path,
            glob=glob_pattern,
            show_progress=True,
            use_multithreading=True
        )
        
        return loader.load()
    
    def load_sample_document(self) -> List[Document]:
        """
        加载示例文档
        
        Returns:
            包含示例文档内容的Document对象列表
        """
        return self.load_document(SAMPLE_DOCUMENT_PATH)
    
    def _load_text(self, file_path: str) -> List[Document]:
        """加载文本文件"""
        loader = TextLoader(file_path, encoding="utf-8")
        return loader.load()
    
    def _load_pdf(self, file_path: str) -> List[Document]:
        """加载PDF文件"""
        loader = PyPDFLoader(file_path)
        return loader.load()
    
    def _load_docx(self, file_path: str) -> List[Document]:
        """加载Word文档"""
        loader = Docx2txtLoader(file_path)
        return loader.load()
    
    def _load_markdown(self, file_path: str) -> List[Document]:
        """加载Markdown文件"""
        loader = UnstructuredMarkdownLoader(file_path)
        return loader.load()
    
    def get_supported_formats(self) -> List[str]:
        """
        获取支持的文件格式列表
        
        Returns:
            支持的文件扩展名列表
        """
        return list(self.supported_formats.keys())


# 示例使用
if __name__ == "__main__":
    # 创建文档加载器实例
    loader = DocumentLoader()
    
    # 加载示例文档
    try:
        documents = loader.load_sample_document()
        print(f"成功加载 {len(documents)} 个文档")
        for i, doc in enumerate(documents):
            print(f"文档 {i+1}:")
            print(f"内容预览: {doc.page_content[:100]}...")
            print(f"元数据: {doc.metadata}")
            print("-" * 50)
    except Exception as e:
        print(f"加载文档时出错: {e}")