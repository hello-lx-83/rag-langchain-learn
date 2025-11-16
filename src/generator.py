"""
生成模块
负责根据检索到的文档和用户查询生成回答
"""

from typing import List, Dict, Any, Optional, Union
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_community.chat_models import ChatOllama
from config.config import GENERATOR_CONFIG, OLLAMA_CONFIG


class Generator:
    """生成器类，负责根据检索到的文档和用户查询生成回答"""
    
    def __init__(self, 
                 model_name: str = OLLAMA_CONFIG["chat_model"],
                 temperature: float = GENERATOR_CONFIG["temperature"],
                 top_p: float = GENERATOR_CONFIG["top_p"],
                 max_tokens: Optional[int] = GENERATOR_CONFIG["max_tokens"]):
        """
        初始化生成器
        
        Args:
            model_name: 模型名称
            temperature: 温度参数，控制随机性
            top_p: top_p参数，控制多样性
            max_tokens: 最大生成token数
        """
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        
        # 初始化Ollama聊天模型
        self.model = self._create_model()
        
        # 创建提示模板
        self.prompt_template = self._create_prompt_template()
        
        # 创建输出解析器
        self.output_parser = StrOutputParser()
        
        # 创建生成链
        self.chain = self._create_chain()
    
    def _create_model(self) -> ChatOllama:
        """创建Ollama聊天模型实例"""
        return ChatOllama(
            model=self.model_name,
            temperature=self.temperature,
            top_p=self.top_p
        )
    
    def _create_prompt_template(self) -> ChatPromptTemplate:
        """创建提示模板"""
        template = """
        你是一个有帮助的助手。请根据以下提供的上下文信息回答用户的问题。
        如果上下文中没有相关信息，请诚实地说明你无法基于提供的上下文回答该问题。
        
        上下文信息:
        {context}
        
        用户问题:
        {question}
        
        请提供详细、准确的回答:
        """
        return ChatPromptTemplate.from_template(template)
    
    def _create_chain(self):
        """创建生成链"""
        return (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | self.prompt_template
            | self.model
            | self.output_parser
        )
    
    def generate(self, 
                 context: str, 
                 question: str) -> str:
        """
        根据上下文和问题生成回答
        
        Args:
            context: 上下文信息，通常是检索到的文档内容
            question: 用户问题
            
        Returns:
            生成的回答
        """
        try:
            # 使用生成链生成回答
            response = self.chain.invoke({"context": context, "question": question})
            return response
        except Exception as e:
            print(f"生成回答失败: {e}")
            raise
    
    def generate_from_documents(self, 
                                documents: List[Document], 
                                question: str,
                                include_sources: bool = False) -> Union[str, Dict[str, Any]]:
        """
        根据检索到的文档和问题生成回答
        
        Args:
            documents: 检索到的文档列表
            question: 用户问题
            include_sources: 是否包含来源信息
            
        Returns:
            生成的回答，如果include_sources为True，则返回包含来源信息的字典
        """
        try:
            # 将文档内容合并为上下文
            context = self._combine_documents(documents)
            
            # 生成回答
            answer = self.generate(context, question)
            
            if include_sources:
                # 收集文档来源信息
                sources = []
                for doc in documents:
                    source_info = {
                        "content": doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content,
                        "metadata": doc.metadata
                    }
                    sources.append(source_info)
                
                return {
                    "question": question,
                    "answer": answer,
                    "sources": sources
                }
            else:
                return answer
        except Exception as e:
            print(f"根据文档生成回答失败: {e}")
            raise
    
    def _combine_documents(self, documents: List[Document]) -> str:
        """
        将文档列表合并为单个上下文字符串
        
        Args:
            documents: 文档列表
            
        Returns:
            合并后的上下文字符串
        """
        context_parts = []
        for i, doc in enumerate(documents):
            context_parts.append(f"文档 {i+1}:\n{doc.page_content}")
        
        return "\n\n".join(context_parts)
    
    def create_rag_chain(self, retriever):
        """
        创建完整的RAG链，整合检索和生成
        
        Args:
            retriever: 检索器实例
            
        Returns:
            完整的RAG链
        """
        try:
            # 创建检索文档格式化函数
            def format_docs(docs):
                return "\n\n".join(doc.page_content for doc in docs)
            
            # 创建RAG链
            rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | self.prompt_template
                | self.model
                | self.output_parser
            )
            
            return rag_chain
        except Exception as e:
            print(f"创建RAG链失败: {e}")
            raise
    
    def update_model_config(self, 
                           temperature: Optional[float] = None,
                           top_p: Optional[float] = None,
                           max_tokens: Optional[int] = None):
        """
        更新模型配置
        
        Args:
            temperature: 温度参数
            top_p: top_p参数
            max_tokens: 最大token数
        """
        if temperature is not None:
            self.temperature = temperature
        if top_p is not None:
            self.top_p = top_p
        if max_tokens is not None:
            self.max_tokens = max_tokens
        
        # 重新创建模型
        self.model = self._create_model()
        
        # 重新创建生成链
        self.chain = self._create_chain()
        
        print(f"模型配置已更新: temperature={self.temperature}, top_p={self.top_p}, max_tokens={self.max_tokens}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            包含模型信息的字典
        """
        return {
            "model_name": self.model_name,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens
        }


# 示例使用
if __name__ == "__main__":
    try:
        # 创建生成器实例
        generator = Generator()
        
        # 示例文档
        documents = [
            Document(page_content="人工智能是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统", metadata={"source": "doc1"}),
            Document(page_content="机器学习是人工智能的子集，它使计算机系统能够从经验中学习和改进", metadata={"source": "doc2"}),
            Document(page_content="深度学习是机器学习的一个子集，它使用多层神经网络来模拟人脑的工作方式", metadata={"source": "doc3"})
        ]
        
        # 示例问题
        question = "什么是深度学习？"
        
        # 生成回答
        print("问题:", question)
        print("\n生成回答:")
        answer = generator.generate_from_documents(documents, question)
        print(answer)
        
        # 生成带来源的回答
        print("\n生成带来源的回答:")
        answer_with_sources = generator.generate_from_documents(documents, question, include_sources=True)
        print("回答:", answer_with_sources["answer"])
        print("\n来源:")
        for i, source in enumerate(answer_with_sources["sources"]):
            print(f"{i+1}. {source['content']} (来源: {source['metadata']})")
        
        # 获取模型信息
        print("\n模型信息:")
        model_info = generator.get_model_info()
        for key, value in model_info.items():
            print(f"{key}: {value}")
        
    except Exception as e:
        print(f"示例运行失败: {e}")