# AI Agent Engineering Labs

按阶段拆开的 Agent 工程训练仓库。每个阶段都是一个能独立运行的最小作品，从手写工具执行器一路走到带长期记忆的会话。

## 目录

| 目录 | 内容 | 训练重点 |
| --- | --- | --- |
| `01_tool_calling/` | 工具执行器 + Agent 循环 | 参数校验、结构化错误、线程池超时、同参复用 |
| `02_langgraph/` | 库存查询图 | 自定义工具节点、检查点、interrupt 暂停与恢复 |
| `03_rag/` | 带重排的 RAG 问答 | 切块入库、向量召回、CrossEncoder 重排、带引用作答 |
| `04_memory/` | 用户资料与会话记忆 | Store 长期资料、滚动摘要、局部更新、会话归属校验 |
| `experiments/` | 过程练习脚本 | 与四阶段作品区分开，只用来复现单点结论 |

## 环境要求

- Python 3.11
- 一个 DeepSeek API Key（https://platform.deepseek.com/api_keys ）
- 03 阶段首次运行会下载 BGE 向量模型和重排模型，需要联网；之后走本机缓存

## 快速开始

```bash
git clone https://github.com/liuda112817-alt/ai-agent-engineering-labs.git
cd ai-agent-engineering-labs

python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate

pip install -r 01_tool_calling/requirements.txt   # 只装当前阶段需要的
cp .env.example .env            # Windows: copy .env.example .env
```

`.env` 放在仓库根目录。脚本启动时用 `load_dotenv()` 从自身所在目录向上查找，因此从任何阶段目录运行都能命中。

## 各阶段入口

```bash
python 01_tool_calling/tool_executor.py
python 02_langgraph/langgraph_inventory_lab.py
python 03_rag/main.py ingest
python 03_rag/main.py ask "耳机可以带回家用吗"
python 04_memory/memory_rebuild.py init
```

具体依赖、运行命令和验证方法见各阶段 README。

## 仓库约定

- 所有脚本按自身所在目录定位数据库和向量库，克隆到任何路径都能跑，不依赖 `E:\code` 这类本机路径
- `.env`、SQLite 及其附属文件、`chroma_data/`、模型权重、虚拟环境与缓存都不入库
- `experiments/` 里的脚本是练习记录，不作为可复现作品，README 只标注它验证了什么

## 数据与隐私

仓库内只有 Atlas 风格的示例库存、示例 IT 设备制度文本和虚构的训练代号，不含真实业务数据与密钥。
