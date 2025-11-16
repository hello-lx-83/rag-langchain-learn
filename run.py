"""
快速运行脚本
提供简单的命令行界面，方便用户快速测试RAG系统
"""

import os
import sys
import argparse

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import RAGSystem


def quick_start():
    """快速开始，使用示例文档"""
    print("=" * 60)
    print("RAG系统快速开始")
    print("=" * 60)
    
    try:
        # 初始化RAG系统
        print("正在初始化RAG系统...")
        rag_system = RAGSystem(pre_delete_collection=True)
        
        # 设置示例文档
        print("正在加载示例文档...")
        rag_system.setup_from_documents(use_sample_docs=True)
        
        # 进入交互模式
        print("\n系统已就绪！现在您可以提问了。")
        print("输入'exit'退出程序\n")
        
        rag_system.interactive_mode()
        
    except Exception as e:
        print(f"运行出错: {e}")
        print("\n请确保:")
        print("1. PostgreSQL已安装并运行")
        print("2. 已创建'langchain-demo'数据库")
        print("3. 已安装pgvector扩展")
        print("4. Ollama服务正在运行")
        print("5. 已下载所需模型(llama3, nomic-embed-text)")


def run_with_file(file_path):
    """使用指定文件运行"""
    print("=" * 60)
    print(f"使用文件运行RAG系统: {file_path}")
    print("=" * 60)
    
    if not os.path.exists(file_path):
        print(f"错误: 文件不存在 - {file_path}")
        return
    
    try:
        # 初始化RAG系统
        print("正在初始化RAG系统...")
        rag_system = RAGSystem()
        
        # 设置文档
        print(f"正在加载文件: {file_path}")
        rag_system.setup_from_documents(file_path=file_path)
        
        # 进入交互模式
        print("\n系统已就绪！现在您可以提问了。")
        print("输入'exit'退出程序\n")
        
        rag_system.interactive_mode()
        
    except Exception as e:
        print(f"运行出错: {e}")


def run_with_directory(dir_path):
    """使用指定目录运行"""
    print("=" * 60)
    print(f"使用目录运行RAG系统: {dir_path}")
    print("=" * 60)
    
    if not os.path.exists(dir_path):
        print(f"错误: 目录不存在 - {dir_path}")
        return
    
    try:
        # 初始化RAG系统
        print("正在初始化RAG系统...")
        rag_system = RAGSystem()
        
        # 设置文档
        print(f"正在加载目录: {dir_path}")
        rag_system.setup_from_documents(directory_path=dir_path)
        
        # 进入交互模式
        print("\n系统已就绪！现在您可以提问了。")
        print("输入'exit'退出程序\n")
        
        rag_system.interactive_mode()
        
    except Exception as e:
        print(f"运行出错: {e}")


def single_query(question, use_sample=True, file_path=None, dir_path=None):
    """执行单个查询"""
    print("=" * 60)
    print("RAG系统单次查询")
    print("=" * 60)
    
    try:
        # 初始化RAG系统
        print("正在初始化RAG系统...")
        rag_system = RAGSystem()
        
        # 设置文档
        if use_sample:
            print("正在加载示例文档...")
            rag_system.setup_from_documents(use_sample_docs=True)
        elif file_path:
            print(f"正在加载文件: {file_path}")
            rag_system.setup_from_documents(file_path=file_path)
        elif dir_path:
            print(f"正在加载目录: {dir_path}")
            rag_system.setup_from_documents(directory_path=dir_path)
        
        # 执行查询
        print(f"\n查询: {question}")
        result = rag_system.query(question, include_sources=True)
        
        print(f"\n回答: {result['answer']}")
        
        if 'sources' in result:
            print("\n参考来源:")
            for i, source in enumerate(result['sources']):
                print(f"{i+1}. {source['content']} (来源: {source['metadata']})")
        
    except Exception as e:
        print(f"查询出错: {e}")


def show_system_info():
    """显示系统信息"""
    print("=" * 60)
    print("RAG系统信息")
    print("=" * 60)
    
    try:
        # 初始化RAG系统
        rag_system = RAGSystem()
        
        # 获取系统信息
        info = rag_system.get_system_info()
        
        # 显示信息
        for key, value in info.items():
            print(f"\n{key}:")
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    print(f"  {sub_key}: {sub_value}")
            else:
                print(f"  {value}")
        
    except Exception as e:
        print(f"获取系统信息出错: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="RAG系统快速运行脚本")
    
    # 创建子命令
    subparsers = parser.add_subparsers(dest="command", help="可用命令")
    
    # 快速开始命令
    quick_parser = subparsers.add_parser("quick", help="使用示例文档快速开始")
    
    # 文件命令
    file_parser = subparsers.add_parser("file", help="使用指定文件运行")
    file_parser.add_argument("path", help="文件路径")
    
    # 目录命令
    dir_parser = subparsers.add_parser("dir", help="使用指定目录运行")
    dir_parser.add_argument("path", help="目录路径")
    
    # 查询命令
    query_parser = subparsers.add_parser("query", help="执行单个查询")
    query_parser.add_argument("question", help="查询问题")
    query_parser.add_argument("--sample", action="store_true", help="使用示例文档")
    query_parser.add_argument("--file", help="文件路径")
    query_parser.add_argument("--dir", help="目录路径")
    
    # 信息命令
    info_parser = subparsers.add_parser("info", help="显示系统信息")
    
    # 解析参数
    args = parser.parse_args()
    
    # 执行相应命令
    if args.command == "quick":
        quick_start()
    elif args.command == "file":
        run_with_file(args.path)
    elif args.command == "dir":
        run_with_directory(args.path)
    elif args.command == "query":
        # 确定文档源
        use_sample = args.sample or (not args.file and not args.dir)
        single_query(args.question, use_sample, args.file, args.dir)
    elif args.command == "info":
        show_system_info()
    else:
        # 没有指定命令，显示帮助
        parser.print_help()
        print("\n示例用法:")
        print("  python run.py quick                    # 使用示例文档快速开始")
        print("  python run.py file path/to/doc.pdf      # 使用指定文件")
        print("  python run.py dir path/to/docs/         # 使用指定目录")
        print("  python run.py query \"什么是AI?\" --sample # 使用示例文档查询")
        print("  python run.py info                      # 显示系统信息")


if __name__ == "__main__":
    main()