"""
RAG系统测试脚本
用于测试各个模块的功能和整个RAG流程
"""

import os
import sys
import unittest
from typing import List, Dict, Any

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.document_loader import DocumentLoader
from src.text_splitter import TextSplitter
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.generator import Generator
from main import RAGSystem


class TestDocumentLoader(unittest.TestCase):
    """测试文档加载模块"""
    
    def setUp(self):
        self.loader = DocumentLoader()
    
    def test_load_sample_documents(self):
        """测试加载示例文档"""
        documents = self.loader.load_sample_documents()
        self.assertIsInstance(documents, list)
        self.assertGreater(len(documents), 0)
        print(f"✓ 加载了 {len(documents)} 个示例文档")
    
    def test_load_single_document(self):
        """测试加载单个文档"""
        # 使用示例文档路径
        sample_path = "data/sample.txt"
        if os.path.exists(sample_path):
            documents = self.loader.load_document(sample_path)
            self.assertIsInstance(documents, list)
            self.assertGreater(len(documents), 0)
            print(f"✓ 成功加载单个文档: {sample_path}")
        else:
            print(f"⚠ 跳过测试，文件不存在: {sample_path}")


class TestTextSplitter(unittest.TestCase):
    """测试文本分割模块"""
    
    def setUp(self):
        self.splitter = TextSplitter()
        self.loader = DocumentLoader()
    
    def test_split_documents(self):
        """测试分割文档"""
        # 加载示例文档
        documents = self.loader.load_sample_documents()
        
        # 分割文档
        chunks = self.splitter.split_documents(documents)
        
        self.assertIsInstance(chunks, list)
        self.assertGreater(len(chunks), 0)
        print(f"✓ 将 {len(documents)} 个文档分割为 {len(chunks)} 个文本块")
        
        # 检查每个块的内容
        for i, chunk in enumerate(chunks[:3]):  # 只检查前3个
            self.assertIsInstance(chunk.page_content, str)
            self.assertGreater(len(chunk.page_content), 0)
            print(f"  - 文本块 {i+1}: {len(chunk.page_content)} 字符")
    
    def test_split_text(self):
        """测试分割单个文本"""
        test_text = """
        人工智能是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统。
        机器学习是人工智能的子集，它使计算机系统能够从经验中学习和改进。
        深度学习是机器学习的一个子集，它使用多层神经网络来模拟人脑的工作方式。
        自然语言处理是人工智能的一个分支，专注于计算机与人类语言之间的交互。
        """
        
        chunks = self.splitter.split_text(test_text)
        
        self.assertIsInstance(chunks, list)
        self.assertGreater(len(chunks), 0)
        print(f"✓ 将测试文本分割为 {len(chunks)} 个文本块")


class TestVectorStore(unittest.TestCase):
    """测试向量存储模块"""
    
    def setUp(self):
        self.vector_store = VectorStore(pre_delete_collection=True)
        self.loader = DocumentLoader()
        self.splitter = TextSplitter()
    
    def test_add_and_search_documents(self):
        """测试添加和搜索文档"""
        # 加载和分割文档
        documents = self.loader.load_sample_documents()
        chunks = self.splitter.split_documents(documents)
        
        # 添加文档到向量存储
        self.vector_store.add_documents(chunks)
        print(f"✓ 添加了 {len(chunks)} 个文档块到向量存储")
        
        # 测试相似度搜索
        query = "什么是人工智能？"
        results = self.vector_store.similarity_search(query, k=3)
        
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        print(f"✓ 相似度搜索返回 {len(results)} 个结果")
        
        # 测试带分数的搜索
        results_with_scores = self.vector_store.similarity_search_with_score(query, k=3)
        
        self.assertIsInstance(results_with_scores, list)
        self.assertGreater(len(results_with_scores), 0)
        print(f"✓ 带分数的搜索返回 {len(results_with_scores)} 个结果")
        
        # 打印第一个结果
        if results_with_scores:
            doc, score = results_with_scores[0]
            print(f"  - 最佳匹配 (分数: {score:.4f}): {doc.page_content[:50]}...")


class TestRetriever(unittest.TestCase):
    """测试检索模块"""
    
    def setUp(self):
        self.vector_store = VectorStore(pre_delete_collection=True)
        self.loader = DocumentLoader()
        self.splitter = TextSplitter()
        self.retriever = Retriever(self.vector_store)
        
        # 添加测试文档
        documents = self.loader.load_sample_documents()
        chunks = self.splitter.split_documents(documents)
        self.vector_store.add_documents(chunks)
    
    def test_retrieve_documents(self):
        """测试检索文档"""
        query = "什么是深度学习？"
        docs = self.retriever.get_relevant_documents(query)
        
        self.assertIsInstance(docs, list)
        self.assertGreater(len(docs), 0)
        print(f"✓ 检索到 {len(docs)} 个相关文档")
        
        # 测试带分数的检索
        docs_with_scores = self.retriever.get_relevant_documents_with_scores(query)
        
        self.assertIsInstance(docs_with_scores, list)
        self.assertGreater(len(docs_with_scores), 0)
        print(f"✓ 检索到 {len(docs_with_scores)} 个带分数的相关文档")
        
        # 测试格式化搜索结果
        formatted_results = self.retriever.search_and_format(query, include_scores=True)
        
        self.assertIsInstance(formatted_results, dict)
        self.assertIn("results", formatted_results)
        self.assertIn("query", formatted_results)
        self.assertEqual(formatted_results["query"], query)
        print(f"✓ 格式化搜索结果包含 {formatted_results['results_count']} 个结果")


class TestGenerator(unittest.TestCase):
    """测试生成模块"""
    
    def setUp(self):
        self.generator = Generator()
        self.loader = DocumentLoader()
    
    def test_generate_from_context(self):
        """测试根据上下文生成回答"""
        context = """
        人工智能是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统。
        机器学习是人工智能的子集，它使计算机系统能够从经验中学习和改进。
        深度学习是机器学习的一个子集，它使用多层神经网络来模拟人脑的工作方式。
        """
        question = "什么是深度学习？"
        
        answer = self.generator.generate(context, question)
        
        self.assertIsInstance(answer, str)
        self.assertGreater(len(answer), 0)
        print(f"✓ 生成回答: {answer[:100]}...")
    
    def test_generate_from_documents(self):
        """测试根据文档生成回答"""
        documents = self.loader.load_sample_documents()
        question = "什么是人工智能？"
        
        # 测试普通生成
        answer = self.generator.generate_from_documents(documents, question)
        self.assertIsInstance(answer, str)
        self.assertGreater(len(answer), 0)
        print(f"✓ 根据文档生成回答: {answer[:100]}...")
        
        # 测试带来源的生成
        answer_with_sources = self.generator.generate_from_documents(documents, question, include_sources=True)
        self.assertIsInstance(answer_with_sources, dict)
        self.assertIn("answer", answer_with_sources)
        self.assertIn("sources", answer_with_sources)
        print(f"✓ 带来源的回答包含 {len(answer_with_sources['sources'])} 个来源")


class TestRAGSystem(unittest.TestCase):
    """测试整个RAG系统"""
    
    def setUp(self):
        self.rag_system = RAGSystem(pre_delete_collection=True)
    
    def test_setup_and_query(self):
        """测试设置和查询"""
        # 设置系统
        self.rag_system.setup_from_documents(use_sample_docs=True)
        print("✓ RAG系统设置完成")
        
        # 测试查询
        question = "什么是机器学习？"
        result = self.rag_system.query(question, include_sources=True)
        
        self.assertIsInstance(result, dict)
        self.assertIn("answer", result)
        self.assertIn("question", result)
        self.assertEqual(result["question"], question)
        
        if "sources" in result:
            self.assertIsInstance(result["sources"], list)
            print(f"✓ 查询返回回答和 {len(result['sources'])} 个来源")
        else:
            print("✓ 查询返回回答")
        
        print(f"  问题: {result['question']}")
        print(f"  回答: {result['answer'][:100]}...")


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("开始运行RAG系统测试")
    print("=" * 60)
    
    # 创建测试套件
    test_suite = unittest.TestSuite()
    
    # 添加测试类
    test_classes = [
        TestDocumentLoader,
        TestTextSplitter,
        TestVectorStore,
        TestRetriever,
        TestGenerator,
        TestRAGSystem
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # 输出测试结果摘要
    print("\n" + "=" * 60)
    print("测试结果摘要")
    print("=" * 60)
    print(f"运行测试: {result.testsRun}")
    print(f"失败: {len(result.failures)}")
    print(f"错误: {len(result.errors)}")
    
    if result.failures:
        print("\n失败的测试:")
        for test, traceback in result.failures:
            print(f"- {test}: {traceback}")
    
    if result.errors:
        print("\n错误的测试:")
        for test, traceback in result.errors:
            print(f"- {test}: {traceback}")
    
    success = len(result.failures) == 0 and len(result.errors) == 0
    print(f"\n测试结果: {'通过' if success else '失败'}")
    print("=" * 60)
    
    return success


def run_individual_tests():
    """单独运行各个模块测试"""
    print("=" * 60)
    print("单独运行各模块测试")
    print("=" * 60)
    
    modules = [
        ("文档加载模块", TestDocumentLoader),
        ("文本分割模块", TestTextSplitter),
        ("向量存储模块", TestVectorStore),
        ("检索模块", TestRetriever),
        ("生成模块", TestGenerator),
        ("RAG系统", TestRAGSystem)
    ]
    
    for name, test_class in modules:
        print(f"\n测试 {name}:")
        print("-" * 40)
        
        suite = unittest.TestLoader().loadTestsFromTestCase(test_class)
        runner = unittest.TextTestRunner(verbosity=1)
        result = runner.run(suite)
        
        if result.failures or result.errors:
            print(f"⚠ {name} 测试未完全通过")
        else:
            print(f"✓ {name} 测试全部通过")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG系统测试脚本")
    parser.add_argument("--module", type=str, help="指定要测试的模块 (document_loader, text_splitter, vector_store, retriever, generator, rag_system)")
    parser.add_argument("--all", action="store_true", help="运行所有测试")
    parser.add_argument("--individual", action="store_true", help="单独运行各模块测试")
    
    args = parser.parse_args()
    
    if args.all:
        run_all_tests()
    elif args.individual:
        run_individual_tests()
    elif args.module:
        module_map = {
            "document_loader": TestDocumentLoader,
            "text_splitter": TestTextSplitter,
            "vector_store": TestVectorStore,
            "retriever": TestRetriever,
            "generator": TestGenerator,
            "rag_system": TestRAGSystem
        }
        
        if args.module in module_map:
            print(f"运行 {args.module} 模块测试")
            print("=" * 60)
            
            suite = unittest.TestLoader().loadTestsFromTestCase(module_map[args.module])
            runner = unittest.TextTestRunner(verbosity=2)
            result = runner.run(suite)
            
            if result.failures or result.errors:
                print(f"\n{args.module} 模块测试未完全通过")
            else:
                print(f"\n{args.module} 模块测试全部通过")
        else:
            print(f"未知模块: {args.module}")
            print(f"可用模块: {', '.join(module_map.keys())}")
    else:
        print("请指定测试选项:")
        print("--all: 运行所有测试")
        print("--individual: 单独运行各模块测试")
        print("--module <模块名>: 运行指定模块测试")