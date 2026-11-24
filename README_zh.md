<div align="center">

<img src="web/public/logo-v2.png" alt="Sirchmunk 标志" width="250" style="border-radius: 15px;">

# Sirchmunk：无需向量数据库和预索引的自进化搜索引擎

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-14-000000?style=flat-square&logo=next.js&logoColor=white)](https://nextjs.org/)
[![TailwindCSS](https://img.shields.io/badge/Tailwind-3.4-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![DuckDB](https://img.shields.io/badge/DuckDB-OLAP-FFF000?style=flat-square&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2608.16185-b31b1b?style=flat-square)](https://arxiv.org/pdf/2608.16185)
[![ripgrep-all](https://img.shields.io/badge/ripgrep--all-Search-E67E22?style=flat-square&logo=rust&logoColor=white)](https://github.com/phiresky/ripgrep-all)
[![OpenAI](https://img.shields.io/badge/OpenAI-API-412991?style=flat-square&logo=openai&logoColor=white)](https://github.com/openai/openai-python)
[![Kreuzberg](https://img.shields.io/badge/Kreuzberg-Text_Extraction-4CAF50?style=flat-square)](https://github.com/kreuzberg-dev/kreuzberg)
[![MCP](https://img.shields.io/badge/MCP-Python_SDK-8B5CF6?style=flat-square&logo=python&logoColor=white)](https://github.com/modelcontextprotocol/python-sdk)

📄 **[主论文](https://arxiv.org/pdf/2608.16185)** · 📖 **[官方文档](https://modelscope.github.io/sirchmunk-web/zh/)**

[**快速开始**](#-快速开始) · [**核心特性**](#-核心特性) · [**MCP 服务器**](#-mcp-服务器) · [**Web UI**](#️-web-ui) · [**Docker 部署**](#-docker-部署) · [**工作原理**](#️-工作原理) · [**FAQ**](#-faq)


</div>

<div align="center">

🔍 **智能体搜索** &nbsp;•&nbsp; 🧠 **知识聚类** &nbsp;•&nbsp; 📊 **预算约束证据探索**<br>
⚡ **无索引检索** &nbsp;•&nbsp; 🔄 **自进化知识库** &nbsp;•&nbsp; 💬 **实时对话**

</div>

<br>

[English](README.md) | [中文](README_zh.md)

---

## 🌰 为什么选择 “Sirchmunk”？

基于向量检索的智能流水线往往 _僵硬且脆弱_。它们依赖静态向量嵌入，**计算成本高、对实时变化不敏感，并且脱离原始上下文**。我们引入 **Sirchmunk**，开启更敏捷的范式：数据不再是静态的快照和分块，而是直接从原始数据中洞见所查。

---

## ✨ 核心特性

### 1. 无需向量数据库和预索引：直接面向原始数据形态

**Sirchmunk** 直接处理 **原始数据** —— 无需将大量而繁杂的文件压缩为固定维度向量，或是构建为图数据库。

* **即开即用搜索：** 不再需要复杂、耗时的预处理与索引；直接添加文件即可检索。
* **全量保真：** 零信息损失，避免向量近似带来的偏差。

### 2. 自进化：实时动态索引

数据是流动的，而非静态快照。**Sirchmunk** 天然具备动态特性。相比之下，向量数据库可能在数据变化的瞬间就过时。

* **上下文感知：** 随数据上下文实时演化。
* **LLM 自主驱动：** 面向智能体设计，通过精心设计的上下文检索技术，仅在必要时触发LLM推理，提高Token使用效率，兼顾智能与成本。

### 3. 规模化：实时与海量数据支持
**Sirchmunk** 具备 **高吞吐** 与 **实时感知** 的特性，能够高效处理本地大型数据集和文件系统。


> 更多技术细节，参考 [Sirchmunk blog](https://modelscope.github.io/sirchmunk-web/zh/blog/).

可复现实验请参考 [`benchmarks/README_ZH.md`](benchmarks/README_ZH.md)。该文档说明 frozen sampled evaluation 工作流、动态 `G_n/D_n` 语料快照、生命周期成本计量，以及 LENS 消融变体。


---

### 传统 RAG vs. Sirchmunk

<div style="display: flex; justify-content: center; width: 100%;">
  <table style="width: 100%; max-width: 900px; border-collapse: separate; border-spacing: 0; overflow: hidden; border-radius: 12px; font-family: sans-serif; border: 1px solid rgba(128, 128, 128, 0.2); margin: 0 auto;">
    <colgroup>
      <col style="width: 25%;">
      <col style="width: 30%;">
      <col style="width: 45%;">
    </colgroup>
    <thead>
      <tr style="background-color: rgba(128, 128, 128, 0.05);">
        <th style="text-align: left; padding: 16px; border-bottom: 2px solid rgba(128, 128, 128, 0.2); font-size: 1.3em;">维度</th>
        <th style="text-align: left; padding: 16px; border-bottom: 2px solid rgba(128, 128, 128, 0.2); font-size: 1.3em; opacity: 0.7;">传统 RAG</th>
        <th style="text-align: left; padding: 16px; border-bottom: 2px solid rgba(58, 134, 255, 0.5); color: #3a86ff; font-weight: 800; font-size: 1.3em;">✨Sirchmunk</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td style="padding: 16px; font-weight: 600; border-bottom: 1px solid rgba(128, 128, 128, 0.1);">💰 搭建成本</td>
        <td style="padding: 16px; opacity: 0.6; border-bottom: 1px solid rgba(128, 128, 128, 0.1);">高开销 <br/>（VectorDB、GraphDB、复杂文档解析器...）</td>
        <td style="padding: 16px; background-color: rgba(58, 134, 255, 0.08); color: #4895ef; border-bottom: 1px solid rgba(128, 128, 128, 0.1);">
          ✅ 零基础设施 <br/>
          <small style="opacity: 0.8; font-size: 0.85em;">直接面向数据检索，无向量孤岛</small>
        </td>
      </tr>
      <tr>
        <td style="padding: 16px; font-weight: 600; border-bottom: 1px solid rgba(128, 128, 128, 0.1);">🕒 数据新鲜度</td>
        <td style="padding: 16px; opacity: 0.6; border-bottom: 1px solid rgba(128, 128, 128, 0.1);">滞后（批量重建索引）</td>
        <td style="padding: 16px; background-color: rgba(58, 134, 255, 0.08); color: #4895ef; border-bottom: 1px solid rgba(128, 128, 128, 0.1);">
          ✅ 即时 &amp; 动态 <br/>
          <small style="opacity: 0.8; font-size: 0.85em;">自进化索引反映实时变化</small>
        </td>
      </tr>
      <tr>
        <td style="padding: 16px; font-weight: 600; border-bottom: 1px solid rgba(128, 128, 128, 0.1);">📈 可扩展性</td>
        <td style="padding: 16px; opacity: 0.6; border-bottom: 1px solid rgba(128, 128, 128, 0.1);">线性成本增长</td>
        <td style="padding: 16px; background-color: rgba(58, 134, 255, 0.08); color: #4895ef; border-bottom: 1px solid rgba(128, 128, 128, 0.1);">
          ✅ 极低 RAM/CPU 占用 <br/>
          <small style="opacity: 0.8; font-size: 0.85em;">原生弹性支持，高效处理大规模数据集</small>
        </td>
      </tr>
      <tr>
        <td style="padding: 16px; font-weight: 600; border-bottom: 1px solid rgba(128, 128, 128, 0.1);">🎯 准确性</td>
        <td style="padding: 16px; opacity: 0.6; border-bottom: 1px solid rgba(128, 128, 128, 0.1);">近似向量匹配</td>
        <td style="padding: 16px; background-color: rgba(58, 134, 255, 0.08); color: #4895ef; border-bottom: 1px solid rgba(128, 128, 128, 0.1);">
          ✅ 确定性 &amp; 上下文相关 <br/>
          <small style="opacity: 0.8; font-size: 0.85em;">混合逻辑确保语义精度</small>
        </td>
      </tr>
      <tr>
        <td style="padding: 16px; font-weight: 600;">⚙️ 工作流</td>
        <td style="padding: 16px; opacity: 0.6;">复杂 ETL 流水线</td>
        <td style="padding: 16px; background-color: rgba(58, 134, 255, 0.08); color: #4895ef;">
          ✅ 直接检索 <br/>
          <small style="opacity: 0.8; font-size: 0.85em;">零配置集成，快速部署</small>
        </td>
      </tr>
    </tbody>
  </table>
</div>

---


## 演示


<div align="center">
  <video controls autoplay muted loop playsinline width="100%" src="https://github.com/user-attachments/assets/704dbc0a-3df6-436a-b7f7-fb1edefbfb8c"></video>
  <p style="font-size: 1.1em; font-weight: 600; margin-top: 8px; color: #00bcd4;">
    直接访问文件或文件夹即可开始对话
  </p>
</div>

---


|  微信群  |  钉钉群  |
|:--------:|:--------:|
|  <img src="assets/pic/wechat.jpg" width="200" height="200">  |  <img src="assets/pic/dingtalk.png" width="200" height="200">  |

---


## 🎉 News

* 🚀 **2026年9月20日**: Sirchmunk v0.2.0
  - **多路 DEEP 检索**：并行融合词法、精确实体、目录、结构与跨文档主题图多条检索路径，采用置信度加权 RRF；高置信单文件查询触发 soft 路由收缩快通道，在不损失答案质量的前提下降低延迟与 token。
  - **大语料鲁棒性**：对单文件与单次查询的检索成本设界 — 基于能力的 `rga` 适配器白名单、单文件大小上限、`rg` 优先的分层检索 + 富文档二次抽取、单文件匹配上限 — 使超大、含归档、海量文件的语料不再卡顿或超时；默认开启目录扫描以增强文件名路由，硬 token 预算将每次查询限制在可配置额度内。
  - **更广格式覆盖**：LOG/PPTX/XLSX 原生精确匹配回退，启发式文档树 v2（含 DOCX/RST）并以结构锚点引导证据抽取。
  - **接地数值校验**：计算类答案基于模型披露且证据接地的操作数进行确定性复算 — 语料无关，无任何硬编码数据集规则。
* 🚀 **2026年8月28日**: Sirchmunk v0.1.0
  - **LENS 检索框架**：引入 LENS（Latent Evidence Navigation and Search）——一套预算约束的检索框架，可直接从原始、动态语料中定位源级接地证据；组件可配置：批量证据排序、多臂证据导航、自适应探索/利用混合、推理链引导采样、统计式停止决策。
  - **先验预热的 DEEP 智能体循环**：将预检索证据与迭代式 ReAct 探索、答案合成相结合；面向单跳、桥接、比较问题的 hop-aware 策略（含可选二跳再检索）；对非语义文件名、无扩展名文本、大型 JSON/JSONL 分片的格式无关检索。
  - **默认 DEEP**：Python API、CLI、HTTP API、MCP 服务、Web UI、Docker 与 OpenClaw 集成的默认搜索模式由 FAST 切换为 DEEP。
  - **富响应与统一格式**：响应包含最终答案、源链接证据、检索决策，以及 token/循环/文件读取遥测；`rich` / `minimal` / `context` / `json` 四种格式在 Python API、CLI、HTTP API、MCP 间统一；`return_context` 由 `response_format` 取代（保留已弃用的兼容开关）。
  - **AnswerPolicy 抽象**：拒答与强制猜测行为收敛到 `AnswerPolicy` 接口之后，将产品行为与基准评测语义解耦。
  - **ResearchOps 基准框架**：实验编排支持检查点、重试、产物注册、控制门、报告与 Pareto 分析；HotpotQA 评测支持冻结样本集、校验和、动态 G_n/D_n 语料快照、raw-corpus 同步校验与 stale-index 评测；BM25-RAG、Hybrid-RAG、ReAct、LightRAG v1.3.6、SDK、词法、索引与 closed-book 基线统一走共享检索契约，并提供生命周期/扩展性成本评测与 LENS 消融画像。
* 🚀 **2026年7月21日**: Sirchmunk v0.0.9
  - **知识自进化引擎**：新增运行时知识演化器（`KnowledgeEvolver`），四阶段周期驱动 — 连接合并、边刷新、元聚类发现、全局更新，知识图谱随搜索使用自动进化。
  - **元聚类发现**：基于 Leiden 社区发现算法划分知识图社区，LLM 汇聚共性查询生成元聚类（`META` 生命周期），以更高层抽象降低搜索复杂度。
  - **后台异步演化**：搜索完成后以 fire-and-forget 方式触发演化步骤，不阻塞搜索返回；锁与信号量保证并发安全，manifest 持久化支持增量恢复。
  - **知识图谱可视化**：Web 端新增知识聚类图谱，直观呈现聚类间的语义关联与生命周期状态，支持交互式探索与过滤。

<details>
<summary><b>历史版本（v0.0.1 – v0.0.8）</b></summary>

* 🚀 **2026年6月18日**: Sirchmunk v0.0.8
  - **知识编译（Beta）**：新增 `sirchmunk compile` 命令，支持离线文档预处理 — 构建层次化树索引与知识集群，提升 FAST 和 DEEP 模式的检索精度。
  - **搜索管线集成**：编译产物（树索引、文档目录、摘要索引）在可用时自动检测并接入搜索管线；无编译产物时平滑回退至标准检索。
  - **健康检查工具**：`sirchmunk compile --lint` 执行知识完整性检查，支持 `--fix` 自动修复。
  - **I/O 优化**：管线内文件哈希复用，消除冗余 I/O；模型名称与处理上限改为动态配置，移除硬编码。
* 🚀 **2026年4月13日**: Sirchmunk v0.0.7
  - **C/S 部署加固**：远程模式下严格的 `allowed_paths` 路径约束与符号链接检测；按 IP 速率限制与 JSON Lines 审计日志；本地模式保持向后兼容。
  - **远程文件上传**：三种上传模式（选择文件 / 选择文件夹 / 拖拽上传）；服务端上传前重复检测，支持跳过/覆盖；基于 manifest 的存储统计。
  - **服务端文件浏览**：`FileBrowser` 默认打开服务端 `data/` 目录；手动路径输入校验 `allowed_paths`；远程访问的权限感知错误提示。
  - **Init 对齐**：`sirchmunk init` 生成与 `config/env.example` 完全对齐的 `.env`，覆盖所有 C/S 部署变量。
* 🚀 **2026年3月31日**: Sirchmunk v0.0.6post3
  - **Docker 多架构支持**：通过 Docker Buildx 原生构建 `linux/amd64` 和 `linux/arm64` 镜像；CI 自动构建双架构。
  - **FAST 模式优化**：`_fast_find_best_file` 新增文件级去重与动态分数剪枝；知识集群复用增加搜索范围感知。
* 🚀 **2026年3月20日**: Sirchmunk v0.0.6post1
  - **🐿️x🦞OpenClaw 技能**：Sirchmunk 已发布为 [OpenClaw](https://openclaw.org/) 技能，上架 [ClawHub](https://clawhub.ai/wangxingjun778/sirchmunk) — 任何兼容 OpenClaw 的 AI Agent均可通过自然语言搜索本地文件。详见 [openclaw-recipe](recipes/openclaw_skills/README.md)。
  - **Search API**：新增 SSE 流式端点（`POST /api/v1/search/stream`），支持实时日志输出；通过 `SIRCHMUNK_MAX_CONCURRENT_SEARCHES` 控制并发；`paths` 参数同时支持字符串和数组，且为可选（回退到 `SIRCHMUNK_SEARCH_PATHS`）。
  - **依赖修复**：`sirchmunk serve` 不再要求安装 `sirchmunk[web]` — `uvicorn` 已纳入核心依赖；`psutil` 改为可选。

* 🚀 **2026年3月12日**: Sirchmunk v0.0.6
  - **多轮对话**：上下文管理与 LLM 查询重写；配置项 `CHAT_HISTORY_MAX_TURNS` / `CHAT_HISTORY_MAX_TOKENS`；搜索默认 token 预算 128K
  - **文档摘要与跨语言检索**：摘要流水线（分块/合并/重排）、跨语言关键词提取、聊天历史相关性过滤
  - **Docker**：支持 `SIRCHMUNK_SEARCH_PATHS` 环境变量；更新 entrypoint；文档处理依赖
  - **OpenAI 客户端**：`_ProviderProfile` 多提供商管理；按 `base_url` 自动检测；统一流式处理；支持 `thinking_content`

* 🚀 **2026.3.5**: **Sirchmunk v0.0.5 发布**
  - **破坏性变更**：统一搜索 API：重构 search() 接口的返回类型，引入 SearchContext 对象，并采用 response_format 统一控制输出。
  - **高可用 RAG 对话**：引入重试机制与细粒度异常处理，大幅提升了 RAG 聊天在复杂网络环境下的稳定性。
  - **稳定 MCP 集成**：修复 mcp run 初始化问题，确保 MCP 协议服务器在各环境下均能顺畅启动。
  - **PyPI 安装修复**：解决了标准 pip 安装后的 Web 源码定位问题，确保 Web UI 即装即用。

* 🚀 **2026.2.27**: **Sirchmunk v0.0.4 发布**
  - **Docker 部署支持**：提供预构建 Docker 镜像，支持容器化一键部署。
  - **FAST 检索模式**：新增贪心搜索模式，采用两级关键词级联与上下文窗口采样策略，仅需 2 次 LLM 调用（2-5s vs 10-30s），大幅提升检索速度。
  - **简化部署链路**：精简命令行与 Web 端的部署和配置流程，降低上手门槛。
  - **Windows 兼容性修复**：修复 Windows 环境下的兼容性问题。

* 🚀 **2026.2.12**: **Sirchmunk v0.0.3 发布：核心搜索算法与 MCP 集成双升级**

  - **MCP 增强**：深度优化 Model Context Protocol 集成及配置文档。
  - **搜索精细化**：搜索工具支持 Glob 模式过滤，默认自动排除缓存与日志文件。
  - **算法文档**：新增“预算约束证据探索”与“自进化知识簇”核心原理深度解析。
  - **架构稳定性**：重构搜索管线（AgenticSearch.search），引入 SHA256 确定性 ID 确保知识簇一致性。


* 🚀 **2026.2.5**: 发布 **v0.0.2** — MCP 支持、CLI 命令行 & 知识持久化！
  - **MCP 集成**：完整支持 [Model Context Protocol](https://modelcontextprotocol.io)，与 Claude Desktop 和 Cursor IDE 无缝协作。
  - **CLI 命令行**：全新 `sirchmunk` 命令行工具，支持 `init`、`serve`、`search`、`web` 和 `mcp` 命令。
  - **KnowledgeCluster 持久化**：基于 DuckDB 存储，支持 Parquet 导出，高效管理知识聚类。
  - **知识复用**：基于语义相似度的知识聚类检索，通过 embedding 向量加速搜索。

* 🎉🎉 2026.1.22: **Sirchmunk** 初始版本 v0.0.1 现已发布！

</details>

---


## 🚀 快速开始

### 前置条件

- **Python** 3.10+
- **LLM API Key**（OpenAI 兼容 Endpoint，本地或远程）
- **Node.js** 18+（可选，用于 Web 界面）

### 安装

```bash
# 创建虚拟环境（推荐）
conda create -n sirchmunk python=3.13 -y && conda activate sirchmunk 

pip install sirchmunk

# 或使用 UV：
uv pip install sirchmunk

# 或从源码安装：
git clone https://github.com/modelscope/sirchmunk.git && cd sirchmunk
pip install -e .
```

### Python SDK 使用

```python
import asyncio

from sirchmunk import AgenticSearch
from sirchmunk.llm import OpenAIChat

llm = OpenAIChat(
        api_key="your-api-key",
        base_url="your-base-url",         # 例如 https://api.openai.com/v1
        model="your-model-name",          # 例如 gpt-5.2
        enable_knowledge_evolution=False  # 是否启用运行时知识进化，默认为 False
    )

async def main():
    
    agent_search = AgenticSearch(llm=llm)
    
    # DEEP 模式（默认）：返回 rich Markdown 报告，进行预算约束证据探索
    result: str = await agent_search.search(
        query="How does transformer attention work?",
        paths=["/path/to/documents"],
        mode="DEEP",
        response_format="rich",
    )
    
    # FAST 模式：贪心搜索，2 次 LLM 调用，2-5s
    result_fast: str = await agent_search.search(
        query="How does transformer attention work?",
        paths=["/path/to/documents"],
        mode="FAST",
    )
    
    print(result)

asyncio.run(main())
```

**⚠️ 注意：**
- 初始化时，AgenticSearch 会自动检查是否安装 ripgrep-all 和 ripgrep。如缺失，会尝试自动安装。若自动安装失败，请手动安装。
  - 参考：https://github.com/BurntSushi/ripgrep | https://github.com/phiresky/ripgrep-all
- 将 `"your-api-key"`、`"your-base-url"`、`"your-model-name"` 和 `/path/to/documents` 替换为实际值。

<details>
<summary><b>使用 MiniMax</b></summary>

```python
from sirchmunk.llm import OpenAIChat

llm = OpenAIChat(
    api_key="your-minimax-api-key",
    base_url="https://api.minimax.io/v1",     # 海外版
    # base_url="https://api.minimaxi.com/v1", # 国内版
    model="MiniMax-M3"                         # 或 "MiniMax-M2.7" / "MiniMax-M2.7-highspeed"
)
```

</details>

<details>
<summary><b>使用 OrcaRouter</b></summary>

[OrcaRouter](https://www.orcarouter.ai) 是 OpenAI 兼容路由器，一个 API key 即可
访问 200+ 模型。模型 id 使用路由器自身的 `provider/model` 格式，例如
`openai/gpt-4o`：

```python
from sirchmunk.llm import OpenAIChat

llm = OpenAIChat(
    api_key="sk-orca-...",
    base_url="https://api.orcarouter.ai/v1",
    model="openai/gpt-4o"          # 或 "openai/gpt-4o-mini" / "deepseek/deepseek-v4-flash"
)
```

</details>


### 命令行界面

Sirchmunk 提供强大的 CLI，用于服务器管理和搜索操作。


#### 安装

```bash
pip install "sirchmunk[web]"

# 或使用UV安装
uv pip install "sirchmunk[web]"
```


#### 初始化

```bash
# 使用默认设置初始化 Sirchmunk，默认工作路径为 `~/.sirchmunk/`
sirchmunk init

# 或者，也可以使用自定义工作路径初始化
sirchmunk init --work-path /path/to/workspace
```

#### 启动服务器

```bash
# 仅启动后端 API 服务器
sirchmunk serve

# 自定义主机和端口
sirchmunk serve --host 0.0.0.0 --port 8000
```

#### 搜索

```bash
# 在当前目录搜索（默认 DEEP 模式，输出 rich 报告）
sirchmunk search "认证是如何工作的？"

# 在指定路径搜索
sirchmunk search "查找所有 API 端点" ./src ./docs

# FAST 模式：贪心搜索，2 次 LLM 调用
sirchmunk search "数据库架构" --mode FAST

# 快速文件名搜索
sirchmunk search "config" --mode FILENAME_ONLY

# 输出为 JSON 格式
sirchmunk search "数据库模式" --output json

# 通过 API 服务器搜索（需要先启动服务器）
sirchmunk search "查询" --api --api-url http://localhost:8584
```

#### 可用命令

| 命令 | 说明 |
|------|------|
| `sirchmunk init` | 初始化工作目录、.env 及 MCP 配置 |
| `sirchmunk serve` | 仅启动后端 API 服务器 |
| `sirchmunk search` | 执行搜索查询 |
| `sirchmunk web init` | 构建 WebUI 前端（需要 Node.js 18+） |
| `sirchmunk web serve` | 启动 API + WebUI（单端口） |
| `sirchmunk web serve --dev` | 开发模式，Next.js 热重载 |
| `sirchmunk mcp serve` | 启动 MCP 服务器（stdio/HTTP） |
| `sirchmunk mcp version` | 显示 MCP 版本信息 |
| `sirchmunk compile` | 编译文档为知识索引 **（Beta）** |
| `sirchmunk version` | 显示版本信息 |

#### 知识编译（Beta）

将文档集合预处理为层次化树索引与知识集群，以提升检索精度。这是一个**可选**步骤 — 不编译也能正常搜索，但编译产物可显著提升大规模文档集的检索准确率。

```bash
# 编译文档（默认增量模式）
sirchmunk compile --paths /path/to/documents

# 全量重编译（忽略缓存）
sirchmunk compile --paths /path/to/documents --full

# 浅层模式（跳过树索引，更快）
sirchmunk compile --paths /path/to/documents --shallow

# 查看编译状态
sirchmunk compile --paths /path/to/documents --status

# 运行知识健康检查
sirchmunk compile --lint --work-path ~/.sirchmunk

# 自动修复 lint 问题
sirchmunk compile --lint --fix --work-path ~/.sirchmunk
```

> **注意**：此功能为 **Beta** 版本。编译产物会被搜索管线自动检测和使用，编译完成后无需额外配置。

---

## 🔌 MCP 服务器

Sirchmunk 提供 [Model Context Protocol (MCP)](https://modelcontextprotocol.io) 服务器，将其智能搜索能力作为 MCP 工具暴露。可与 **Claude Desktop** 和 **Cursor IDE** 等 AI 助手无缝集成。

### 快速开始

```bash
# 安装（含 MCP 支持）
pip install sirchmunk[mcp]

# 初始化（生成 .env 和 mcp_config.json）
sirchmunk init
# 可选：使用自定义工作目录
# sirchmunk init --work-path /path/to/your_work_path

# 编辑 ~/.sirchmunk/.env 配置 LLM API Key

# 使用 MCP Inspector 测试
npx @modelcontextprotocol/inspector sirchmunk mcp serve
# 可选：本次 MCP 运行使用自定义工作目录
# npx @modelcontextprotocol/inspector sirchmunk mcp serve --work-path /path/to/your_work_path
```

### `mcp_config.json` 配置

运行 `sirchmunk init` 后会生成 `~/.sirchmunk/mcp_config.json` 文件。将其复制到你的 MCP 客户端配置目录即可。

**示例：**

```json
{
  "mcpServers": {
    "sirchmunk": {
      "command": "sirchmunk",
      "args": ["mcp", "serve"],
      "env": {
        "SIRCHMUNK_SEARCH_PATHS": "",
        "SIRCHMUNK_WORK_PATH": "/path/to/your_work_path"
      }
    }
  }
}
```

| 参数 | 说明 |
|---|---|
| `command` | 启动 MCP 服务器的命令。如果在虚拟环境中运行，请使用完整路径（如 `/path/to/venv/bin/sirchmunk`）。 |
| `args` | 命令参数。`["mcp", "serve"]` 以 stdio 模式启动 MCP 服务器。 |
| `env.SIRCHMUNK_SEARCH_PATHS` | 默认文档搜索目录（逗号分隔）。同时支持英文逗号 `,` 和中文逗号 `，` 作为分隔符。设置后，若工具调用时未提供 `paths` 参数，将使用这些路径作为默认值。 |
| `env.SIRCHMUNK_WORK_PATH` | 指定 MCP 服务器使用的 Sirchmunk 工作目录（`.env`、缓存、知识库、历史记录）。推荐在持久化 MCP 客户端中配置。 |

> **提示**：MCP Inspector 非常适合在连接 AI 助手之前测试集成是否正常。
> 在 MCP Inspector 中：**Connect** → **Tools** → **List Tools** → `sirchmunk_search` → 输入参数（`query` 和 `paths`，如 `["/path/to/your_docs"]`）→ **Run Tool**。
> 也可通过 `sirchmunk mcp serve --work-path /path/to/your_work_path` 临时覆盖工作目录。

### HTTP 安全配置

`--transport http` 当前使用 legacy SSE（`/sse` + `/messages/`）。HTTP 必须配置
`SIRCHMUNK_API_TOKEN`，包括 loopback 部署；客户端每次握手和消息 POST 均须携带
`Authorization: Bearer <token>`，会话 ID 不能代替 Token。stdio 不要求 HTTP Token。

HTTP 只开放 `SIRCHMUNK_ALLOWED_PATHS` 及工作目录的 `data/uploads`。默认搜索路径
`SIRCHMUNK_SEARCH_PATHS` 不扩大权限，未提供路径时不会搜索 cwd。外部域名还须通过
`MCP_ALLOWED_HOSTS` 配置 Host，Origin 由 `SIRCHMUNK_ALLOWED_ORIGINS` 限制。
显式白名单也约束 stdio 和 Web 搜索。越界路径整批拒绝，无法验证完整来源的历史缓存不复用。
密钥与文档应分离；网络部署使用 TLS、最小权限进程和只读文档挂载。

### 特性

- **多模式搜索**：DEEP 模式（默认，全面分析 10-30s）、FAST 模式（贪心搜索 2-5s）、FILENAME_ONLY 模式（快速文件发现）
- **知识聚类管理**：自动提取、存储和复用知识
- **标准 MCP 协议**：支持 stdio 和带认证的 legacy SSE HTTP 传输

📖 **详细文档请参阅 [Sirchmunk MCP README](src/sirchmunk_mcp/README.md)**。

---

## 🖥️ Web UI

Web UI 专为快速、透明的工作流设计：对话、知识分析、系统监控一体化。

<div align="center">
  <img src="assets/pic/Sirchmunk_Home.png" alt="Sirchmunk Home" width="85%">
  <p><sub>Home — 流式日志聊天、基于文件的 RAG 与会话管理。</sub></p>
</div>

<div align="center">
  <img src="assets/pic/Sirchmunk_Monitor.png" alt="Sirchmunk Monitor" width="85%">
  <p><sub>Monitor — 系统健康、聊天活动、知识分析与 LLM 用量。</sub></p>
</div>

<div align="center">
  <img src="assets/pic/Sirchmunk_Knowledge_Graph.png" alt="Sirchmunk Knowledge Graph" width="85%">
  <p><sub>Knowledge Graph — 知识簇交互式可视化与生命周期阶段。</sub></p>
</div>

### 方式一：单端口模式（推荐）

一次构建前端，随后通过单端口同时提供 API 和 WebUI — 运行时无需 Node.js。

```bash
# 构建 WebUI 前端（构建时需要 Node.js 18+）
sirchmunk web init

# 启动含内嵌 WebUI 的服务器
sirchmunk web serve
```

**访问地址：** http://localhost:8584（API + WebUI 同端口）

### 方式二：开发模式

支持前端热重载的开发环境：

```bash
# 启动后端 + Next.js 开发服务器
sirchmunk web serve --dev
```

**访问地址：**
   - 前端（热重载）：http://localhost:8585
   - 后端 API：http://localhost:8584/docs

### 方式三：传统脚本

```bash
# 通过脚本启动前后端
python scripts/start_web.py 

# 停止所有服务
python scripts/stop_web.py
```

**配置：**

- 访问 `Settings` → `Envrionment Variables` 设置 LLM API Key 和其他环境变量


---

## 🐳 Docker 部署

预构建的 Docker 镜像托管在阿里云容器镜像服务：

| 区域 | 镜像                                                                                                      |
|---|---------------------------------------------------------------------------------------------------------|
| 美西 | `modelscope-registry.us-west-1.cr.aliyuncs.com/modelscope-repo/sirchmunk:ubuntu22.04-py312-0.0.7`  |
| 北京 | `modelscope-registry.cn-beijing.cr.aliyuncs.com/modelscope-repo/sirchmunk:ubuntu22.04-py312-0.0.7` |

```bash
# 拉取镜像（根据地理位置选择最近的 Registry）
docker pull modelscope-registry.cn-beijing.cr.aliyuncs.com/modelscope-repo/sirchmunk:ubuntu22.04-py312-0.0.7

# 启动服务
docker run -d \
  --name sirchmunk \
  --cpus="4" \
  --memory="2g" \
  -p 8584:8584 \
  -e LLM_API_KEY="your-api-key-here" \
  -e LLM_BASE_URL="https://api.openai.com/v1" \
  -e LLM_MODEL_NAME="gpt-5.2" \
  -e LLM_TIMEOUT=60.0 \
  -e UI_THEME=light \
  -e UI_LANGUAGE=en \
  -e SIRCHMUNK_VERBOSE=false \
  -e SIRCHMUNK_ENABLE_CLUSTER_REUSE=false \
  -e SIRCHMUNK_SEARCH_PATHS=/mnt/docs \
  -v /path/to/your_work_path:/data/sirchmunk \
  -v /path/to/your/docs:/mnt/docs:ro \
  modelscope-registry.cn-beijing.cr.aliyuncs.com/modelscope-repo/sirchmunk:ubuntu22.04-py312-0.0.7
  
# 停止和删除容器
docker stop sirchmunk && docker rm sirchmunk
```


<details>
<summary><b>历史版本</b></summary>

| 版本 | 区域 | 镜像 |
|---|---|---|
| v0.0.6post3 | 美西 | `modelscope-registry.us-west-1.cr.aliyuncs.com/modelscope-repo/sirchmunk:ubuntu22.04-py312-0.0.6post3` |
| v0.0.6post3 | 北京 | `modelscope-registry.cn-beijing.cr.aliyuncs.com/modelscope-repo/sirchmunk:ubuntu22.04-py312-0.0.6post3` |
| v0.0.4 | 美西 | `modelscope-registry.us-west-1.cr.aliyuncs.com/modelscope-repo/sirchmunk:ubuntu22.04-py312-0.0.4` |
| v0.0.4 | 北京 | `modelscope-registry.cn-beijing.cr.aliyuncs.com/modelscope-repo/sirchmunk:ubuntu22.04-py312-0.0.4` |

</details>

打开 http://localhost:8584 访问 WebUI，或直接调用 API：

```python
import requests

response = requests.post(
    "http://localhost:8584/api/v1/search",
    json={
        "query": "你的搜索问题",
        "paths": ["/mnt/docs"],
    },
)
print(response.json())
```

📖 **完整 Docker 参数和使用说明，请参阅 [docker/README.md](docker/README.md)**。

---

## 🏗️ 工作原理

### LENS 框架

<div align="center">
  <img src="assets/pic/Sirchmunk_LENS_Framework.png" alt="LENS 框架：在隐式证据空间上进行预算约束证据探索" width="95%">
  <p><sub>LENS 将 in-context search 表述为动态原始文档诱导的隐式证据空间上的预算约束证据探索。</sub></p>
</div>

Sirchmunk 与 LENS 的完整技术细节请参考 [Sirchmunk 主论文](https://arxiv.org/pdf/2608.16185)。

### 核心组件

| 组件                    | 说明                                                                   |
|:------------------------|:-----------------------------------------------------------------------|
| **AgenticSearch**       | 搜索编排器，支持 FAST / DEEP / FILENAME_ONLY 模式与预算感知证据定位     |
| **KnowledgeBase**       | 将源可追溯证据聚类持久化为可复用的 warm prior                          |
| **EvidenceProcessor**   | 将候选区域整合为紧凑、可追踪的证据单元                                  |
| **GrepRetriever**       | 高性能 _无索引_ 文件检索，支持并行处理                                 |
| **OpenAIChat**          | 统一 LLM 接口，支持流式与用量统计                                       |
| **MonitorTracker**      | 实时系统与应用指标采集                                                 |

### 预算约束证据探索

传统检索系统要么读取完整文档，要么依赖固定大小的分块，导致 Token 浪费或上下文丢失。LENS 将相关证据视为由查询条件决定的隐式对象：系统先用低成本信号形成候选证据区域的先验，再把 LLM 调用预算投入到最有信息量的观测位置。

工作流包含三层：

1. **低成本先验：** lexical anchors、文档路径结构、已编译文档摘要、历史源可追溯证据和轻量语料扫描，在昂贵 oracle 调用前缩小候选子空间。

2. **预算约束序贯推断：** 系统提出候选区域，由 LLM relevance oracle 观测并更新 belief state，直到预算感知停止规则判断证据已足够。

3. **证据整合与答案合成：** 被选中的区域合并为紧凑的源可追溯证据集，再合成为答案，并可持久化为后续查询可复用的知识。

**核心特性：**

- **直接面向原始文档且无索引：** 可在动态文件上直接搜索，无需预先物化持久 embedding 或 chunk index。
- **源可追溯：** 最终答案绑定可定位的证据区域，而不是不可解释的向量命中。
- **预算感知：** LLM 调用自适应投入到不确定或高价值证据区域，并显式记录成本与延迟 telemetry。

### 自进化知识聚类（Knowledge Cluster）

Sirchmunk 不会在回答完查询后丢弃搜索结果。相反，每次搜索都会产生一个 **KnowledgeCluster（知识聚类）**——一个结构化、可复用的知识单元，随着使用不断变得更加智能。这正是系统具备_自进化_能力的核心机制。

#### 什么是 KnowledgeCluster？

KnowledgeCluster 是一个丰富标注的对象，完整记录了单次搜索周期的认知产出：

| 字段 | 用途 |
|:-----|:-----|
| **Evidences（证据）** | 由 LENS 定位的源可追溯证据区域，包含文件路径、摘要和原始文本 |
| **Content（内容）** | LLM 合成的结构化 Markdown 分析，附带引用 |
| **Patterns（模式）** | 从证据中提炼的 3–5 条设计原则或核心机制 |
| **Confidence（置信度）** | 共识评分 \[0, 1\]，指示聚类的可靠性 |
| **Queries（查询历史）** | 贡献或复用该聚类的历史查询（FIFO，最多 5 条） |
| **Hotness（热度）** | 反映查询频率和时效性的活跃度评分 |
| **Embedding（嵌入向量）** | 由累积查询生成的 384 维向量，用于语义检索 |

#### 生命周期：从创建到进化

```
 ┌─────── 新查询 ───────┐
 │                       ▼
 │     ┌───────────────────────────────┐
 │     │  阶段 0：语义复用             │──── 匹配命中 ──→ 返回缓存聚类
 │     │  （余弦相似度 ≥ 0.85）         │                  + 更新热度/查询/嵌入
 │     └──────────┬────────────────────┘
 │           未匹配
 │                ▼
 │     ┌───────────────────────────────┐
 │     │  阶段 1–3：完整搜索           │
 │     │  （关键词 → 检索 →            │
 │     │   证据定位 → LLM 合成）       │
 │     └──────────┬────────────────────┘
 │                ▼
 │     ┌───────────────────────────────┐
 │     │  构建新聚类                   │
 │     │  确定性 ID: C{sha256}         │
 │     └──────────┬────────────────────┘
 │                ▼
 │     ┌───────────────────────────────┐
 │     │  阶段 5：持久化               │
 │     │  嵌入查询 → DuckDB →         │
 │     │  Parquet（原子写入同步）       │
 └─────└───────────────────────────────┘
```

1. **复用检查（阶段 0）：** 在任何检索开始之前，查询会被嵌入并通过余弦相似度与所有已存储聚类进行比对。若发现高置信度匹配，系统直接返回已有聚类——完全省去 LLM 推理和搜索开销。

2. **创建（阶段 1–3）：** 当无复用匹配时，完整管线运行：关键词提取、文件检索、预算约束证据定位、LLM 合成，最终生成新的 `KnowledgeCluster`。

3. **持久化（阶段 5）：** 聚类存储在内存中的 DuckDB 表中，并定期刷写为 Parquet 文件。原子写入和基于文件修改时间的重载机制确保多进程安全。

4. **复用时进化：** 每当聚类被复用时，系统会：
   - 将新查询追加到聚类的查询历史中（FIFO，最多 5 条）
   - 提升热度（+0.1，上限 1.0）
   - 基于更新后的查询集重新计算嵌入——扩展聚类的语义覆盖范围
   - 更新版本号和时间戳

5. **运行时定期进化：** 随着检索的持续发生，系统会定期触发以下操作，使聚类的拓扑从离散点集逐步演化为局部连通的语义图。
   - 新聚类归并。为近期新创建的聚类寻找嵌入相似度最高的已有聚类。若相似度超过阈值，则将两者合并（合并后基于联合查询集重新计算嵌入）；否则在二者之间建立语义边。
   - 语义边刷新。为近期重新计算过嵌入的聚类，重新评估其与相邻聚类的语义边连接情况（仅新增或增强，不删除已有边）。
   - 元聚类发现。元聚类由 `Leiden` 算法在聚类图上检测得到；随后，基于各子聚类的查询集，调用 LLM 生成元聚类级查询并计算其嵌入，作为后续相似聚类检索的第一层粗筛索引。
   - 全局重校准。重新计算所有语义边两端聚类的嵌入相似度，据此更新边权重或移除已失效的低相似度边。此步骤同时包含上述三项操作，作为一次完整的周期性全局同步。

#### 知识进化器架构

四阶段进化周期由 `KnowledgeEvolver` 编排，在后台异步运行：

<p align="center">
  <img src="assets/pic/Knowledge_Evolver_Architecture.png" alt="知识进化器架构" width="700"/>
</p>

- **顶层**：事件循环监控搜索活动，根据缓冲区计数和步数间隔触发进化阶段。
- **中间层**：四个阶段顺序执行 — 连接与合并（Connect & Merge）整合相关聚类（相似度 ≥ 0.90 合并，≥ 0.60 建边），刷新边（Refresh Edges）更新聚类间关系，检测元聚类（Detect Meta Clusters）应用 Leiden 社区检测发现高阶结构，全局更新（Global Update）同步生命周期状态。
- **底层**：结果持久化到 DuckDB + Parquet，增量 manifest 确保崩溃恢复。

**知识进化过程演示**

观看知识聚类如何在一系列搜索交互中涌现、合并并形成元社区：

<div align="center">
  <video controls autoplay muted loop playsinline width="100%" src="https://github.com/user-attachments/assets/6f5109f1-7b61-4134-9447-00787fb87c78"></video>
</div>

#### 核心特性

- **零成本加速：** 重复或语义相似的查询直接从缓存聚类获取答案，无需任何 LLM 推理，后续搜索几乎瞬时完成。
- **查询驱动的嵌入：** 聚类嵌入基于_查询_而非内容生成，确保检索与用户的实际提问方式对齐——而非文档的书写方式。
- **语义拓展：** 随着多样化查询复用同一聚类，其嵌入会漂移以覆盖更广的语义邻域，自然提升相关未来查询的召回率。
- **轻量级持久化：** DuckDB 内存存储 + Parquet 磁盘持久化——无需外部数据库基础设施。后台守护线程同步，可配置刷写间隔，开销极小。

---


### 数据存储

所有持久化数据存储在配置的 `SIRCHMUNK_WORK_PATH`（默认：`~/.sirchmunk/`）：

```
{SIRCHMUNK_WORK_PATH}/
  ├── .cache/
    ├── history/              # 聊天会话历史（DuckDB）
    │   └── chat_history.db
    └── knowledge/            # 知识聚类（Parquet）
        └── knowledge_clusters.parquet

```

---

## 🔗 HTTP 客户端访问（Search API）

服务器启动后（`sirchmunk serve` 或 `sirchmunk web serve`），Search API 可通过任何 HTTP 客户端访问。

<details>
<summary><b>API 端点</b></summary>

| 方法 | 端点 | 说明 |
|------|------|------|
| `POST` | `/api/v1/search` | 执行搜索查询（完成后一次性返回 JSON） |
| `POST` | `/api/v1/search/stream` | 请求体与 `/search` 相同；通过 **SSE** 流式返回运行日志及最终 `result` / `error` |
| `GET` | `/api/v1/search/status` | 检查服务器与 LLM 配置（含 `max_concurrent_searches`） |

**交互式文档：** http://localhost:8584/docs（Swagger UI）

</details>

<details>
<summary><b>cURL 示例</b></summary>

**`paths` 规则（`/search` 与 `/search/stream` 相同）：**

- **可选**。类型：**单个字符串**或**字符串数组**（`"paths": "/一个目录"` 或 `"paths": ["/a", "/b"]`）。
- **不传**、**`null`**、**`""`**、**`[]`**，或列表里全是空白项时，使用服务器环境变量 **`SIRCHMUNK_SEARCH_PATHS`**（一般在 `~/.sirchmunk/.env` 中配置，服务启动时加载）。若未设置，则回退到服务进程**当前工作目录**。
- **优先级：** 请求里非空的 `paths` → `SIRCHMUNK_SEARCH_PATHS` → cwd。

```bash
# DEEP 模式（默认 rich 报告，预算约束证据探索）
curl -X POST http://localhost:8584/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "认证是如何工作的？",
    "paths": ["/path/to/project"],
    "mode": "DEEP",
    "response_format": "rich"
  }'

# 单个路径用字符串（等价于单元素数组）
curl -X POST http://localhost:8584/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "认证是如何工作的？",
    "paths": "/path/to/project"
  }'

# 省略 paths — 使用服务器上 ~/.sirchmunk/.env 中的 SIRCHMUNK_SEARCH_PATHS
curl -X POST http://localhost:8584/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "认证是如何工作的？"}'

# DEEP 模式（预算约束证据探索全面分析）
curl -X POST http://localhost:8584/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "数据库连接池",
    "paths": ["/path/to/project/src"],
    "mode": "DEEP",
    "response_format": "rich"
  }'

# 文件名搜索（快速，无需 LLM）
curl -X POST http://localhost:8584/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "config",
    "paths": ["/path/to/project"],
    "mode": "FILENAME_ONLY"
  }'

# 完整参数（详见下表「请求参数说明」）
curl -X POST http://localhost:8584/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "数据库连接池",
    "paths": ["/path/to/project/src"],
    "mode": "DEEP",
    "max_depth": 10,
    "top_k_files": 20,
    "max_loops": 10,
    "include_patterns": ["*.py", "*.java"],
    "exclude_patterns": ["*test*", "*__pycache__*"],
    "response_format": "rich"
  }'

# 检查服务器状态
curl http://localhost:8584/api/v1/search/status
```

</details>

<details>
<summary><b>Python 客户端示例</b></summary>

**使用 `requests`：**

```python
import requests

response = requests.post(
    "http://localhost:8584/api/v1/search",
    json={
        "query": "认证是如何工作的？",
        "paths": ["/path/to/project"],
    },
    timeout=60
)

data = response.json()
if data["success"]:
        payload = data.get("data") or {}
        # API 返回 type: "summary" | "files" | "context"。
        # 对 summary 响应，format 为 "rich"（默认）或 "minimal"。
        print(payload.get("summary", payload))
```

**使用 `httpx`（异步）：**

```python
import httpx
import asyncio

async def search():
    async with httpx.AsyncClient(timeout=300) as client:
        resp = await client.post(
            "http://localhost:8584/api/v1/search",
            json={
                "query": "查找所有 API 端点",
                # 可选：省略 paths 时使用服务端 SIRCHMUNK_SEARCH_PATHS
                "paths": ["/path/to/project"],
            }
        )
        data = resp.json()
        if data.get("success"):
            p = data.get("data") or {}
            print(p.get("summary", p))

asyncio.run(search())
```

</details>

<details>
<summary><b>JavaScript 客户端示例</b></summary>

```javascript
const response = await fetch("http://localhost:8584/api/v1/search", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    query: "认证是如何工作的？",
    paths: ["/path/to/project"],
  })
});

const data = await response.json();
if (data.success) {
  const p = data.data || {};
  console.log(p.summary ?? p);
}
```

</details>

<details>
<summary><b>SSE 流式搜索（<code>/api/v1/search/stream</code>）</b></summary>

需要 **实时查看搜索过程日志** 时使用本接口（检索流程与 `POST /api/v1/search` 一致）。响应类型为 **`text/event-stream`**（Server-Sent Events）。请求 JSON 与 `/api/v1/search` **完全相同**（**`paths`** 可选；可为字符串或数组，见上文 cURL 说明）。

**事件类型**

| SSE `event` | `data`（JSON） | 含义 |
|-------------|----------------|------|
| `log` | `{"level":"info",...,"message":"..."}` | 搜索流水线输出的一条日志 |
| `result` | `{"success":true,"data":{...}}` | 最终结果（`data` 与 `/search` 一致：可为 `summary`、`files` 或 `context`） |
| `error` | `{"error":"..."}` | 致命错误，流结束 |

以 `:` 开头的行是心跳/注释，可忽略。

**并发限制**

服务端通过环境变量 **`SIRCHMUNK_MAX_CONCURRENT_SEARCHES`**（默认 `3`）限制同时进行的搜索任务数，超出时新请求会排队等待。可在 `GET /api/v1/search/status` 的响应中查看 **`max_concurrent_searches`**。

**cURL（使用 `-N` / `--no-buffer` 才能实时看到分块输出）**

```bash
curl -N -X POST "http://localhost:8584/api/v1/search/stream" \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d '{
    "query": "认证是如何工作的？",
    "paths": ["/path/to/project"],
    "mode": "DEEP",
    "response_format": "rich"
  }'
```

**Python — `requests`（按行流式读取）**

```python
import json
import requests

url = "http://localhost:8584/api/v1/search/stream"
payload = {
    "query": "认证是如何工作的？",
    "paths": ["/path/to/project"],
    "mode": "DEEP",
    "response_format": "rich",
}

event_type = ""
with requests.post(
    url, json=payload, stream=True, timeout=(10, 600),
    headers={"Accept": "text/event-stream"},
) as resp:
    resp.raise_for_status()
    for raw in resp.iter_lines(decode_unicode=True):
        if raw is None or raw == "":
            continue
        if raw.startswith(":"):
            continue
        if raw.startswith("event: "):
            event_type = raw[7:].strip()
            continue
        if raw.startswith("data: "):
            obj = json.loads(raw[6:])
            if event_type == "log":
                print(f"[{obj.get('level', 'info')}] {obj.get('message', '')}")
            elif event_type == "result":
                print("完成:", json.dumps(obj, indent=2, ensure_ascii=False))
            elif event_type == "error":
                print("错误:", obj.get("error"))
            event_type = ""
```

**Python — `httpx`**

```python
import json
import httpx

url = "http://localhost:8584/api/v1/search/stream"
payload = {"query": "查找 API 路由", "paths": ["/path/to/project"], "mode": "DEEP"}

event_type = ""
with httpx.Client(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
    with client.stream(
        "POST",
        url,
        json=payload,
        headers={"Accept": "text/event-stream"},
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or line.startswith(":"):
                continue
            if line.startswith("event: "):
                event_type = line[7:].strip()
                continue
            if line.startswith("data: "):
                obj = json.loads(line[6:])
                if event_type == "log":
                    print(obj.get("message", ""))
                elif event_type == "result":
                    data = obj.get("data", {})
                    print(data.get("summary") or data)
                event_type = ""
```

**JavaScript — `fetch` + ReadableStream**（`EventSource` 仅支持 GET；POST 的 SSE 需用 `fetch`）

```javascript
async function searchStream(baseUrl, body) {
  const res = await fetch(`${baseUrl}/api/v1/search/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await res.text());

  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let currentEvent = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const parts = buf.split("\n\n");
    buf = parts.pop() || "";
    for (const block of parts) {
      let dataLine = null;
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) currentEvent = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLine = line.slice(5).trim();
      }
      if (!dataLine) continue;
      const obj = JSON.parse(dataLine);
      if (currentEvent === "log") console.log(`[${obj.level}]`, obj.message);
      if (currentEvent === "result") console.log("result", obj);
      if (currentEvent === "error") console.error(obj.error);
    }
  }
}

await searchStream("http://localhost:8584", {
  query: "认证是如何工作的？",
  paths: ["/path/to/project"],
  mode: "DEEP",
  response_format: "rich",
});
```

**命令行**

`sirchmunk search --api` 在可用时会优先调用本流式端点，实时打印日志，最后输出摘要。

</details>

<details>
<summary><b>请求参数说明</b></summary>

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `query` | `string` | *必填* | 搜索查询或问题 |
| `paths` | `string` \| `string[]` | *可选* | 单路径或多路径。省略 / `null` / `""` / `[]` / 仅空白 → 使用服务端 `SIRCHMUNK_SEARCH_PATHS`（如 `~/.sirchmunk/.env`），再回退 cwd。请求中的路径优先于环境变量。 |
| `mode` | `string` | `"DEEP"` | `DEEP`、`FAST` 或 `FILENAME_ONLY` |
| `enable_dir_scan` | `bool` | `true` | 是否启用目录扫描（FAST/DEEP）以发现文件 |
| `max_depth` | `int` | `null` | 最大目录深度 |
| `top_k_files` | `int` | `null` | 返回的文件数量 |
| `max_loops` | `int` | `null` | ReAct 最大迭代次数（DEEP 模式） |
| `max_token_budget` | `int` | `null` | LLM token 预算（DEEP 模式，默认 128K） |
| `include_patterns` | `string[]` | `null` | 文件 glob 匹配模式（包含） |
| `exclude_patterns` | `string[]` | `null` | 文件 glob 匹配模式（排除） |
| `response_format` | `string` | `"rich"` | `"rich"` 富 Markdown 报告、`"minimal"` 短答案、`"context"` SearchContext 对象或 `"json"` 序列化上下文 |

> **注意：** `FILENAME_ONLY` 模式无需 LLM API Key。`FAST` 和 `DEEP` 模式需要配置 LLM。

</details>

---

## ❓ FAQ

<details>
<summary><b>这与传统 RAG 系统有什么不同？</b></summary>

Sirchmunk 采用 **无索引** 方法：

1. **无预索引**：无需向量数据库，直接检索文件
2. **自进化**：知识聚类随检索模式演化
3. **多层检索**：自适应关键词粒度提升召回
4. **证据驱动**：预算约束证据定位实现精准、源可追溯的内容抽取

</details>

<details>
<summary><b>支持哪些 LLM 提供商？</b></summary>

任何 OpenAI 兼容 API 端点，包括但不限于：
- OpenAI（GPT-5.2, ...）
- [MiniMax](https://platform.minimax.io)（MiniMax-M3、MiniMax-M2.7、MiniMax-M2.7-highspeed）
- [OrcaRouter](https://www.orcarouter.ai)（openai/gpt-4o、openai/gpt-4o-mini、deepseek/deepseek-v4-flash、...）
- DeepSeek、Moonshot、Mistral、Groq、Together AI、Cohere
- Google Gemini、智谱（GLM）、百川、零一万物、硅基流动、火山引擎
- Azure OpenAI
- 通过 Ollama、llama.cpp、vLLM、SGLang 等托管的本地模型
- 通过 API 代理接入的 Claude

使用 MiniMax 的配置示例：
```bash
LLM_BASE_URL=https://api.minimax.io/v1        # 海外版
# LLM_BASE_URL=https://api.minimaxi.com/v1    # 国内版
LLM_API_KEY=your-minimax-api-key
LLM_MODEL_NAME=MiniMax-M3
```

详见 [MiniMax OpenAI 兼容 API 文档](https://platform.minimax.io/docs/api-reference/text-openai-api)。

使用 OrcaRouter 的配置示例：
```bash
LLM_BASE_URL=https://api.orcarouter.ai/v1
LLM_API_KEY=your-orcarouter-api-key
LLM_MODEL_NAME=openai/gpt-4o
```

OrcaRouter 一个 API key 即可访问 200+ 模型（OpenAI、Anthropic、Google、DeepSeek 等）；模型 id 使用路由器自身的 `provider/model` 格式（如 `openai/gpt-4o`、`deepseek/deepseek-v4-flash`）。

</details>

<details>
<summary><b>如何添加需要检索的文档？</b></summary>

只需在搜索请求中指定路径：

```python
result = await search.search(
    query="Your question",
    paths=["/path/to/folder", "/path/to/file.pdf"]
)
```

</details>

<details>
<summary><b>知识聚类存储在哪里？</b></summary>

知识聚类以 Parquet 格式持久化于：
```
{SIRCHMUNK_WORK_PATH}/.cache/knowledge/knowledge_clusters.parquet
```

你可以使用 DuckDB 或 `KnowledgeManager` API 查询。

</details>

<details>
<summary><b>如何监控 LLM Token 使用量？</b></summary>

1. **Web 面板**：访问 Monitor 页面查看实时统计
2. **API**：`GET /api/v1/monitor/llm` 返回用量指标
3. **代码**：搜索完成后访问 `search.llm_usages`

</details>

---

## 📋 Roadmap

- [x] 原始文件文本检索
- [x] 知识结构化与持久化
- [x] 基于 RAG 的实时对话
- [x] Web UI 支持
- [x] 支持多轮对话
- [ ] Web 搜索集成
- [ ] 多模态支持（图片、视频）
- [ ] 分布式跨节点检索
- [ ] 知识可视化与深度分析
- [ ] 更多文件类型支持

---

## 🤝 贡献

欢迎 [贡献](https://github.com/modelscope/sirchmunk/pulls)！

---

## 📄 许可

本项目采用 [Apache License 2.0](LICENSE)。

---

<div align="center">

**[ModelScope](https://github.com/modelscope)** · [⭐ Star us](https://github.com/modelscope/sirchmunk/stargazers) · [🐛 反馈问题](https://github.com/modelscope/sirchmunk/issues) · [💬 Discussions](https://github.com/modelscope/sirchmunk/discussions)

*✨ Sirchmunk：原始数据到自进化智能，实时。*

</div>

<p align="center">
  <em> ❤️ 感谢访问 ✨ Sirchmunk ！</em><br><br>
  <img src="https://visitor-badge.laobi.icu/badge?page_id=modelscope.sirchmunk&style=for-the-badge&color=00d4ff" alt="Views">
</p>