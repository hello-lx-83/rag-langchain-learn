"""
RAG系统演示脚本
展示RAG系统的基本功能和使用方法
"""

import os
import sys
import time

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import RAGSystem


def demo_basic_workflow():
    """演示基本工作流程"""
    print("=" * 60)
    print("RAG系统基本工作流程演示")
    print("=" * 60)
    
    try:
        # 步骤1: 初始化系统
        print("\n步骤1: 初始化RAG系统")
        print("-" * 40)
        rag_system = RAGSystem(pre_delete_collection=True)
        print("✓ 系统初始化完成")
        
        # 步骤2: 加载文档
        print("\n步骤2: 加载文档")
        print("-" * 40)
        rag_system.setup_from_documents(use_sample_docs=True)
        print("✓ 文档加载完成")
        
        # 步骤3: 执行查询
        print("\n步骤3: 执行查询")
        print("-" * 40)
        questions = [
            "什么是人工智能?",
            "机器学习有哪些应用?",
            "深度学习和传统机器学习有什么区别?"
        ]
        
        for i, question in enumerate(questions, 1):
            print(f"\n查询 {i}: {question}")
            result = rag_system.query(question, include_sources=True)
            print(f"回答: {result['answer']}")
            
            if 'sources' in result:
                print(f"参考来源数量: {len(result['sources'])}")
        
        print("\n✓ 查询完成")
        
        # 步骤4: 显示系统信息
        print("\n步骤4: 系统信息")
        print("-" * 40)
        info = rag_system.get_system_info()
        print(f"文档数量: {info['文档数量']}")
        print(f"向量存储状态: {info['向量存储状态']}")
        
        print("\n✓ 演示完成!")
        
    except Exception as e:
        print(f"演示过程中出错: {e}")


def demo_custom_documents():
    """演示使用自定义文档"""
    print("=" * 60)
    print("使用自定义文档演示")
    print("=" * 60)
    
    try:
        # 创建一个临时文档
        temp_doc_path = "temp_demo.txt"
        with open(temp_doc_path, "w", encoding="utf-8") as f:
            f.write("""
LangChain是一个用于构建基于大型语言模型(LLM)应用程序的框架。
它提供了模块化的组件，可以轻松地组合成复杂的应用程序。

LangChain的主要组件包括:
1. Models: 提供与各种LLM的接口
2. Prompts: 管理和优化模型输入
3. Chains: 将多个组件组合成工作流
4. Indexes: 构建和查询外部数据的接口
5. Memory: 在链之间持久化状态
6. Agents: 使用LLM做出决策并采取行动

RAG(Retrieval-Augmented Generation)是LangChain的一个重要应用模式，
它结合了检索和生成，可以基于特定文档回答问题。
            """)
        
        print(f"已创建临时文档: {temp_doc_path}")
        
        # 初始化系统并加载文档
        rag_system = RAGSystem(pre_delete_collection=True)
        rag_system.setup_from_documents(file_path=temp_doc_path)
        
        # 执行查询
        questions = [
            "LangChain是什么?",
            "LangChain有哪些主要组件?",
            "什么是RAG?"
        ]
        
        for question in questions:
            print(f"\n查询: {question}")
            result = rag_system.query(question, include_sources=True)
            print(f"回答: {result['answer']}")
        
        # 清理临时文件
        os.remove(temp_doc_path)
        print(f"\n已删除临时文档: {temp_doc_path}")
        
    except Exception as e:
        print(f"演示过程中出错: {e}")


def demo_retrieval_types():
    """演示不同检索类型"""
    print("=" * 60)
    print("不同检索类型演示")
    print("=" * 60)
    
    try:
        # 初始化系统
        rag_system = RAGSystem()
        rag_system.setup_from_documents(use_sample_docs=True)
        
        # 测试问题
        question = "人工智能的发展历史"
        
        # 相似度检索
        print("\n1. 相似度检索 (Similarity)")
        print("-" * 40)
        result = rag_system.query(question, retrieval_type="similarity", include_sources=True)
        print(f"回答: {result['answer']}")
        
        # MMR检索
        print("\n2. 最大边际相关性检索 (MMR)")
        print("-" * 40)
        result = rag_system.query(question, retrieval_type="mmr", include_sources=True)
        print(f"回答: {result['answer']}")
        
        # 不同检索参数
        print("\n3. 不同检索参数")
        print("-" * 40)
        print("增加检索数量:")
        result = rag_system.query(question, k=5, include_sources=True)
        print(f"回答: {result['answer']}")
        
    except Exception as e:
        print(f"演示过程中出错: {e}")


def demo_performance():
    """演示性能"""
    print("=" * 60)
    print("性能演示")
    print("=" * 60)
    
    try:
        # 初始化系统
        rag_system = RAGSystem()
        rag_system.setup_from_documents(use_sample_docs=True)
        
        # 测试问题
        questions = [
            "什么是机器学习?",
            "深度学习的应用有哪些?",
            "人工智能和机器学习的关系?",
            "神经网络是如何工作的?",
            "自然语言处理的主要技术?"
        ]
        
        print("\n执行多个查询，测量响应时间:")
        print("-" * 40)
        
        total_time = 0
        for i, question in enumerate(questions, 1):
            start_time = time.time()
            result = rag_system.query(question)
            end_time = time.time()
            
            query_time = end_time - start_time
            total_time += query_time
            
            print(f"查询 {i}: {question}")
            print(f"响应时间: {query_time:.2f}秒")
            print(f"回答: {result['answer'][:100]}...")
            print()
        
        print(f"总查询时间: {total_time:.2f}秒")
        print(f"平均查询时间: {total_time/len(questions):.2f}秒")
        
    except Exception as e:
        print(f"演示过程中出错: {e}")


def main():
    """主函数"""
    print("RAG系统演示程序")
    print("请选择要运行的演示:")
    print("1. 基本工作流程演示")
    print("2. 使用自定义文档演示")
    print("3. 不同检索类型演示")
    print("4. 性能演示")
    print("5. 运行所有演示")
    
    choice = input("\n请输入选择(1-5): ")
    
    if choice == "1":
        demo_basic_workflow()
    elif choice == "2":
        demo_custom_documents()
    elif choice == "3":
        demo_retrieval_types()
    elif choice == "4":
        demo_performance()
    elif choice == "5":
        demo_basic_workflow()
        print("\n" + "=" * 60 + "\n")
        demo_custom_documents()
        print("\n" + "=" * 60 + "\n")
        demo_retrieval_types()
        print("\n" + "=" * 60 + "\n")
        demo_performance()
    else:
        print("无效选择，请重新运行程序")
    
    print("\n演示结束!")


if __name__ == "__main__":
    main()