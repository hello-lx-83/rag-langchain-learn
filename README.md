# LangChain RAG学习示例项目

这是一个基于LangChain 1.0+的模块化RAG（检索增强生成）学习示例项目，使用本地Ollama模型和PostgreSQL向量存储。

## 项目概述

本项目实现了完整的RAG流程：文档加载→文本分块→向量嵌入→向量存储→检索→生成回答。项目采用模块化设计，便于学习和理解RAG工作流程的每个环节。

## 项目结构

```
langchain/
├── config/                 # 配置文件目录
│   ├── __init__.py
│   └── config.py          # 项目配置参数
├── src/                   # 源代码目录
│   ├── __init__.py
│   ├── document_loader.py # 文档加载模块
│   ├── text_splitter.py   # 文本分割模块
│   ├── vector_store.py    # 向量存储模块
│   ├── retriever.py       # 检索模块
│   └── generator.py       # 生成模块
├── data/                  # 示例文档目录
│   └── sample.txt         # 示例文档
├── tests/                 # 测试目录
│   ├── __init__.py
│   └── test_rag.py        # 测试脚本
├── main.py               # 主程序
├── run.py                # 快速运行脚本
├── demo.py               # 演示脚本
├── start.bat             # Windows批处理启动脚本
├── requirements.txt      # 依赖包列表
└── README.md            # 项目说明文档
```

## 环境要求

- Python 3.8+
- PostgreSQL 12+ (已安装pgvector扩展)
- Ollama (本地运行)

## 安装步骤

### 1. 克隆项目

```bash
git clone <repository-url>
cd langchain
```

### 2. 安装Python依赖

```bash
pip install -r requirements.txt
```

### 3. 配置PostgreSQL

1. 确保PostgreSQL已安装并运行
2. 创建数据库：
   ```sql
   CREATE DATABASE "langchain-demo";
   ```
3. 安装pgvector扩展：
   ```sql
   \c langchain-demo
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
4. 确保连接参数与config/config.py中的配置一致：
   - host: 127.0.0.1
   - port: 5435
   - username: postgres
   - password: 123456
   - database: langchain-demo

### 4. 配置Ollama

1. 安装Ollama：参考[Ollama官方文档](https://ollama.com/)
2. 启动Ollama服务：
   ```bash
   ollama serve
   ```
3. 拉取所需模型：
   ```bash
   # 拉取聊天模型
   ollama pull llama3
   # 拉取嵌入模型
   ollama pull nomic-embed-text
   ```

## 使用方法

### 1. 使用主程序运行

#### 使用示例文档运行

```bash
# 使用示例文档并进入交互式模式
python main.py --sample --interactive

# 使用示例文档并查询特定问题
python main.py --sample --query "什么是人工智能？"
```

#### 使用自定义文档

```bash
# 加载单个文件并进入交互式模式
python main.py --file path/to/your/document.pdf --interactive

# 加载整个目录并进入交互式模式
python main.py --dir path/to/your/documents --interactive

# 加载单个文件并查询特定问题
python main.py --file path/to/your/document.pdf --query "您的问题"
```

#### 重置向量存储

```bash
# 重置向量存储并使用示例文档
python main.py --sample --reset --interactive
```

#### 查看系统信息

```bash
# 显示系统配置信息
python main.py --info
```

### 2. 使用快速运行脚本 (run.py)

`run.py` 提供了更简洁的命令行界面，适合快速测试：

```bash
# 使用示例文档快速开始
python run.py quick

# 使用指定文件
python run.py file path/to/document.pdf

# 使用指定目录
python run.py dir path/to/documents/

# 执行单个查询
python run.py query "什么是人工智能?" --sample

# 显示系统信息
python run.py info
```

### 3. 使用演示脚本 (demo.py)

`demo.py` 提供了多种演示场景，帮助理解系统功能：

```bash
# 运行演示程序
python demo.py
```

演示选项包括：
1. 基本工作流程演示
2. 使用自定义文档演示
3. 不同检索类型演示
4. 性能演示

### 4. Windows用户批处理脚本 (start.bat)

Windows用户可以双击运行 `start.bat` 文件，通过菜单选择操作：

```bash
# 双击start.bat或命令行运行
start.bat
```

### 5. 运行测试

```bash
# 运行所有测试
python -m pytest tests/ -v

# 运行特定测试
python -m pytest tests/test_rag.py::TestDocumentLoader -v
```

## 模块说明

### 1. 文档加载模块 (document_loader.py)

负责加载各种格式的文档，支持：
- 纯文本文件 (.txt)
- PDF文件 (.pdf)
- Word文档 (.docx)
- Markdown文件 (.md)

主要功能：
- `load_document(file_path)`: 加载单个文档
- `load_documents_from_directory(dir_path)`: 加载目录中的所有文档
- `load_sample_documents()`: 加载示例文档

### 2. 文本分割模块 (text_splitter.py)

负责将长文档分割为适合向量化的文本块，使用RecursiveCharacterTextSplitter实现。

主要功能：
- `split_documents(documents)`: 分割文档列表
- `split_text(text)`: 分割单个文本
- `get_splitter_info()`: 获取分割器信息

### 3. 向量存储模块 (vector_store.py)

负责将文本块转换为向量并存储在PostgreSQL数据库中，使用Ollama嵌入模型和PGVector。

主要功能：
- `add_documents(documents)`: 添加文档到向量存储
- `similarity_search(query)`: 执行相似度搜索
- `similarity_search_with_score(query)`: 执行带分数的相似度搜索
- `max_marginal_relevance_search(query)`: 执行MMR搜索

### 4. 检索模块 (retriever.py)

负责根据查询从向量存储中检索相关文档。

主要功能：
- `get_relevant_documents(query)`: 获取相关文档
- `get_relevant_documents_with_scores(query)`: 获取带分数的相关文档
- `search_and_format(query)`: 搜索并格式化结果
- `customize_search()`: 自定义搜索参数

### 5. 生成模块 (generator.py)

负责根据检索到的文档和用户查询生成回答，使用Ollama聊天模型。

主要功能：
- `generate(context, question)`: 根据上下文和问题生成回答
- `generate_from_documents(documents, question)`: 根据文档和问题生成回答
- `create_rag_chain(retriever)`: 创建完整的RAG链
- `update_model_config()`: 更新模型配置

## 配置说明

所有配置参数都在`config/config.py`文件中定义：

### PostgreSQL配置
```python
POSTGRES_CONFIG = {
    "type": "postgres",
    "host": "127.0.0.1",
    "port": 5435,
    "username": "postgres",
    "password": "123456",
    "database": "langchain-demo"
}
```

### Ollama配置
```python
OLLAMA_CONFIG = {
    "base_url": "http://127.0.0.1:11434",
    "chat_model": "llama3",
    "embedding_model": "nomic-embed-text"
}
```

### 文本分割配置
```python
TEXT_SPLITTER_CONFIG = {
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "length_function": len,
    "separators": ["\n\n", "\n", " ", ""]
}
```

### 向量存储配置
```python
VECTOR_STORE_CONFIG = {
    "collection_name": "langchain_rag",
    "distance_strategy": "cosine"
}
```

### 检索配置
```python
RETRIEVER_CONFIG = {
    "search_type": "similarity",
    "search_kwargs": {"k": 4}
}
```

### 生成配置
```python
GENERATOR_CONFIG = {
    "model_name": "llama3",
    "temperature": 0.1,
    "top_p": 0.9,
    "max_tokens": None
}
```

## 常见问题解决

### 1. PostgreSQL连接问题

- 确保PostgreSQL服务正在运行
- 检查连接参数是否正确
- 确保pgvector扩展已安装

### 2. Ollama连接问题

- 确保Ollama服务正在运行
- 检查模型是否已下载
- 验证base_url配置是否正确

### 3. 内存不足问题

- 减小文本分割的chunk_size
- 限制检索的文档数量(k值)
- 使用较小的模型

### 4. 模型响应慢

- 使用较小的模型
- 调整生成参数(temperature, top_p)
- 限制max_tokens

## 进阶使用

### 1. 自定义文档加载器

可以扩展`DocumentLoader`类以支持更多文档格式：

```python
class CustomDocumentLoader(DocumentLoader):
    def load_custom_format(self, file_path):
        # 实现自定义格式加载逻辑
        pass
```

### 2. 自定义文本分割策略

可以修改`TextSplitter`类以使用不同的分割策略：

```python
from langchain.text_splitter import CharacterTextSplitter

class CustomTextSplitter(TextSplitter):
    def __init__(self):
        super().__init__()
        self.splitter = CharacterTextSplitter(
            separator="\n",
            chunk_size=1000,
            chunk_overlap=200
        )
```

### 3. 自定义检索策略

可以修改`Retriever`类以实现不同的检索策略：

```python
class CustomRetriever(Retriever):
    def hybrid_search(self, query):
        # 实现混合搜索逻辑
        pass
```

### 4. 自定义生成模板

可以修改`Generator`类以使用不同的提示模板：

```python
class CustomGenerator(Generator):
    def _create_prompt_template(self):
        template = """
        你是一个专业的助手。请根据以下上下文回答问题。
        
        上下文: {context}
        问题: {question}
        
        回答:
        """
        return ChatPromptTemplate.from_template(template)
```

## 学习资源

- [LangChain官方文档](https://python.langchain.com/docs/)
- [Ollama官方文档](https://ollama.com/)
- [PGVector文档](https://github.com/pgvector/pgvector)
- [RAG概念介绍](https://python.langchain.com/docs/concepts/#rag)

## 许可证

本项目仅用于学习目的，请遵循相关开源许可证。#   r a g - l a n g c h a i n - l e a r n  
 