# Code Indexer

一个用于给本地代码仓库建立索引并执行语义化搜索的 CLI 工具，核心能力包括：

- 递归遍历指定路径下的代码文件，自动忽略常见的构建产物目录（如 `target/`、`node_modules/` 等）
- 基于 tree-sitter 解析 Rust、JavaScript/TypeScript/TSX 与 Python 的语法节点，提取函数、类等高价值代码片段
- 调用 OpenAI Embeddings API（默认 `text-embedding-3-small`）为片段向量化，并把结果持久化为 JSON 索引
- 读取索引文件后，对自然语言或代码查询生成语义向量，计算余弦相似度并排序返回最相关的片段

## 快速开始

1. **准备环境**
   - 安装 Rust (1.75+) 与 Cargo
   - 设置 `OPENAI_API_KEY`

     ```bash
     export OPENAI_API_KEY=sk-...
     ```

2. **编译与运行**

   ```bash
   cd code-indexer
   cargo build
   ```

3. **建立索引**

   ```bash
   cargo run -- index /path/to/repo --output repo-index.json --model text-embedding-3-small
   ```

   - 会输出解析到的代码片段数量，并在 `repo-index.json` 中存储每个片段的路径、行号、源码与 embedding。

4. **执行搜索**

   ```bash
   cargo run -- search --index repo-index.json "怎么初始化数据库连接" --top-k 5
   ```

   - CLI 会对查询生成 embedding，计算与索引内片段的余弦相似度，并打印得分最高的片段和对应位置。

## 设计说明

- **语言支持**：Rust、JavaScript、TypeScript、TSX、Python，可在 `LanguageKind` 中扩展。
- **文件过滤**：同时遵循 `.gitignore`，并主动跳过 `target/`、`node_modules/`、`dist/`、`build/`、`.next/`、`.turbo/`、`venv/`、`.venv/` 等常见构建产物目录。
- **Chunk 策略**：优先使用 tree-sitter 解析的函数 / 类等语法节点；若无法解析则 fallback 为固定行数切片（默认 200 行）。
- **索引格式**：JSON 数组，元素包含 `path`, `start_line`, `end_line`, `content`, `embedding`，可方便地被其他工具消费。
- **搜索评分**：使用标准余弦相似度；`--top-k` 控制输出结果数量。

## 后续扩展思路

1. 引入 SQLite / Parquet 等更高效的本地向量存储格式
2. 支持更多语言或通过配置驱动的 parser 注册表
3. 增加增量更新索引、并发调用 OpenAI API、以及本地模型（如 gguf embedding）的适配
