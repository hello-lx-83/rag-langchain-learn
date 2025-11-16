"""
RAG (检索增强生成) 主程序
整合文档加载、文本分割、向量存储、检索和生成模块
"""

import os
import sys
import argparse
from typing import List, Dict, Any, Optional

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.document_loader import DocumentLoader
from src.text_splitter import TextSplitter
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.generator import Generator
from config.config import (
    POSTGRES_CONFIG,
    OLLAMA_CONFIG,
    TEXT_SPLITTER_CONFIG,
    VECTOR_STORE_CONFIG,
    RETRIEVER_CONFIG,
    GENERATOR_CONFIG,
    SAMPLE_DOCUMENT_PATH
)


class RAGSystem:
    """RAG系统类，整合所有模块"""
    
    def __init__(self, 
                 pre_delete_collection: bool = False,
                 verbose: bool = True):
        """
        初始化RAG系统
        
        Args:
            pre_delete_collection: 是否预先删除向量存储集合
            verbose: 是否显示详细信息
        """
        self.verbose = verbose
        
        # 初始化各模块
        self.document_loader = DocumentLoader()
        self.text_splitter = TextSplitter()
        self.vector_store = VectorStore(pre_delete_collection=pre_delete_collection)
        self.retriever = Retriever(self.vector_store)
        self.generator = Generator()
        
        # 创建RAG链
        self.rag_chain = self.generator.create_rag_chain(self.retriever.retriever)
        
        if self.verbose:
            print("RAG系统初始化完成")
    
    def load_and_process_documents(self, 
                                   file_path: str = None, 
                                   directory_path: str = None,
                                   use_sample_docs: bool = False) -> List:
        """
        加载和处理文档
        
        Args:
            file_path: 单个文件路径
            directory_path: 目录路径
            use_sample_docs: 是否使用示例文档
            
        Returns:
            处理后的文档块列表
        """
        try:
            # 加载文档
            if use_sample_docs:
                if self.verbose:
                    print("加载示例文档...")
                documents = self.document_loader.load_sample_document()
            elif file_path:
                if self.verbose:
                    print(f"加载文件: {file_path}")
                documents = self.document_loader.load_document(file_path)
            elif directory_path:
                if self.verbose:
                    print(f"加载目录: {directory_path}")
                documents = self.document_loader.load_directory(directory_path)
            else:
                raise ValueError("必须指定file_path、directory_path或use_sample_docs中的一个")
            
            if self.verbose:
                print(f"加载了 {len(documents)} 个文档")
            
            # 分割文档
            if self.verbose:
                print("分割文档...")
            chunks = self.text_splitter.split_documents(documents)
            
            if self.verbose:
                print(f"分割为 {len(chunks)} 个文档块")
            
            return chunks
        except Exception as e:
            print(f"加载和处理文档失败: {e}")
            raise
    
    def add_documents_to_vector_store(self, chunks: List) -> None:
        """
        将文档块添加到向量存储
        
        Args:
            chunks: 文档块列表
        """
        try:
            if self.verbose:
                print("添加文档到向量存储...")
            
            self.vector_store.add_documents(chunks)
            
            if self.verbose:
                print("文档已成功添加到向量存储")
        except Exception as e:
            print(f"添加文档到向量存储失败: {e}")
            raise
    
    def query(self, question: str, include_sources: bool = False) -> Dict[str, Any]:
        """
        执行查询
        
        Args:
            question: 用户问题
            include_sources: 是否包含来源信息
            
        Returns:
            查询结果
        """
        try:
            if self.verbose:
                print(f"执行查询: {question}")
            
            # 使用RAG链生成回答
            answer = self.rag_chain.invoke(question)
            
            result = {
                "question": question,
                "answer": answer
            }
            
            # 如果需要包含来源信息，获取检索到的文档
            if include_sources:
                docs = self.retriever.get_relevant_documents(question)
                sources = []
                for doc in docs:
                    source_info = {
                        "content": doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content,
                        "metadata": doc.metadata
                    }
                    sources.append(source_info)
                result["sources"] = sources
            
            if self.verbose:
                print("查询完成")
            
            return result
        except Exception as e:
            print(f"查询失败: {e}")
            raise
    
    def setup_from_documents(self, 
                            file_path: str = None, 
                            directory_path: str = None,
                            use_sample_docs: bool = False) -> None:
        """
        从文档设置RAG系统
        
        Args:
            file_path: 单个文件路径
            directory_path: 目录路径
            use_sample_docs: 是否使用示例文档
        """
        try:
            # 加载和处理文档
            chunks = self.load_and_process_documents(
                file_path=file_path,
                directory_path=directory_path,
                use_sample_docs=use_sample_docs
            )
            
            # 添加到向量存储
            self.add_documents_to_vector_store(chunks)
            
            if self.verbose:
                print("RAG系统设置完成")
        except Exception as e:
            print(f"设置RAG系统失败: {e}")
            raise
    
    def interactive_mode(self):
        """交互式查询模式"""
        print("\n进入交互式查询模式，输入'exit'退出")
        while True:
            question = input("\n请输入您的问题: ")
            if question.lower() == 'exit':
                print("退出交互式模式")
                break
            
            try:
                result = self.query(question, include_sources=True)
                print(f"\n回答: {result['answer']}")
                
                if 'sources' in result:
                    print("\n参考来源:")
                    for i, source in enumerate(result['sources']):
                        print(f"{i+1}. {source['content']} (来源: {source['metadata']})")
            except Exception as e:
                print(f"查询出错: {e}")
    
    def get_system_info(self) -> Dict[str, Any]:
        """
        获取系统信息
        
        Returns:
            包含系统信息的字典
        """
        return {
            "postgres_config": POSTGRES_CONFIG,
            "ollama_config": OLLAMA_CONFIG,
            "text_splitter_config": TEXT_SPLITTER_CONFIG,
            "vector_store_config": VECTOR_STORE_CONFIG,
            "retriever_config": RETRIEVER_CONFIG,
            "generator_config": GENERATOR_CONFIG,
            "vector_store_info": self.vector_store.get_collection_info(),
            "retriever_info": self.retriever.get_search_info(),
            "generator_info": self.generator.get_model_info()
        }


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="RAG系统 - 检索增强生成")
    parser.add_argument("--file", type=str, help="要加载的文件路径")
    parser.add_argument("--dir", type=str, help="要加载的目录路径")
    parser.add_argument("--sample", action="store_true", help="使用示例文档")
    parser.add_argument("--query", type=str, help="要查询的问题")
    parser.add_argument("--interactive", action="store_true", help="进入交互式查询模式")
    parser.add_argument("--reset", action="store_true", help="重置向量存储")
    parser.add_argument("--info", action="store_true", help="显示系统信息")
    
    args = parser.parse_args()
    
    try:
        # 初始化RAG系统
        rag_system = RAGSystem(pre_delete_collection=args.reset)
        
        # 显示系统信息
        if args.info:
            info = rag_system.get_system_info()
            print("\n系统信息:")
            for key, value in info.items():
                print(f"{key}: {value}")
            return
        
        # 设置文档源
        if args.file or args.dir or args.sample:
            rag_system.setup_from_documents(
                file_path=args.file,
                directory_path=args.dir,
                use_sample_docs=args.sample
            )
        else:
            # 默认使用示例文档
            rag_system.setup_from_documents(use_sample_docs=True)
        
        # 执行查询
        if args.query:
            result = rag_system.query(args.query, include_sources=True)
            print(f"\n问题: {result['question']}")
            print(f"\n回答: {result['answer']}")
            
            if 'sources' in result:
                print("\n参考来源:")
                for i, source in enumerate(result['sources']):
                    print(f"{i+1}. {source['content']} (来源: {source['metadata']})")
        
        # 进入交互式模式
        if args.interactive or not args.query:
            rag_system.interactive_mode()
    
    except Exception as e:
        print(f"程序运行出错: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()