<p align="center">
  <a href="https://github.com/docling-project/docling">
    <img loading="lazy" alt="Docling" src="https://github.com/docling-project/docling/raw/main/docs/assets/docling_processing.png" width="100%"/>
  </a>
</p>

# Docling

[English](README.md) | 简体中文

<p align="center">
  <a href="https://trendshift.io/repositories/17240" target="_blank"><img src="https://trendshift.io/api/badge/repositories/17240" alt="DS4SD%2Fdocling | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

[![arXiv](https://img.shields.io/badge/arXiv-2408.09869-b31b1b.svg)](https://arxiv.org/abs/2408.09869)
[![Docs](https://img.shields.io/badge/docs-live-brightgreen)](https://docling-project.github.io/docling/)
[![PyPI version](https://img.shields.io/pypi/v/docling)](https://pypi.org/project/docling/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/docling)](https://pypi.org/project/docling/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://pydantic.dev)
[![prek](https://img.shields.io/badge/prek-enabled-brightgreen)](https://pypi.org/project/prek/)
[![License MIT](https://img.shields.io/github/license/docling-project/docling)](https://opensource.org/licenses/MIT)
[![PyPI Downloads](https://static.pepy.tech/badge/docling/month)](https://pepy.tech/projects/docling)
[![Docling Actor](https://apify.com/actor-badge?actor=vancura/docling&fpr=docling)](https://apify.com/vancura/docling)
[![Chat with Dosu](https://dosu.dev/dosu-chat-badge.svg)](https://app.dosu.dev/097760a8-135e-4789-8234-90c8837d7f1c/ask?utm_source=github)
[![Discord](https://img.shields.io/discord/1399788921306746971?color=6A7EC2&logo=discord&logoColor=ffffff)](https://docling.ai/discord)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/10101/badge)](https://www.bestpractices.dev/projects/10101)
[![LF AI & Data](https://img.shields.io/badge/LF%20AI%20%26%20Data-003778?logo=linuxfoundation&logoColor=fff&color=0094ff&labelColor=003778)](https://lfaidata.foundation/projects/)

## Docling 是什么？

Docling 致力于简化文档处理：它可以解析多种格式（包括深入的 PDF 理解），并与生成式 AI 生态无缝集成。

## 特性

- 🗂️ 解析[多种文档格式][supported_formats]，包括 PDF、DOCX、PPTX、XLSX、HTML、EPUB、Apple Pages、Numbers 与 Keynote、WAV、MP3、WebVTT、Box Notes、电子邮件格式（EML、MSG）、iCalendar（ICS）、图像（PNG、TIFF、JPEG 等）、LaTeX、DocLang、纯文本等
- 📑 深入的 PDF 理解能力，包括页面版面、阅读顺序、表格结构、代码、公式、图像分类等
- 🧬 统一且富有表现力的 [DoclingDocument][docling_document] 表示格式
- ↪️ 多种[导出格式][supported_formats]与选项，包括 Markdown、HTML、WebVTT、DocLang、[DocTags](https://arxiv.org/abs/2503.11576) 以及无损 JSON
- 📜 支持多种面向特定应用的 XML schema，包括 [DocLang](https://doclang.ai)、[USPTO](https://www.uspto.gov/patents) 专利、[JATS](https://jats.nlm.nih.gov/) 文章以及 [XBRL](https://www.xbrl.org/) 财务报告
- 🔒 本地执行能力，适用于敏感数据和隔离网络（air-gapped）环境
- 🤖 即插即用的[集成][integrations]，包括 LangChain、LlamaIndex、Crew AI 和 Haystack，可用于智能体 AI（agentic AI）
- 🔍 对扫描版 PDF 和图像的广泛 OCR 支持
- 👓 支持多种视觉语言模型，例如 [GraniteDocling](https://huggingface.co/ibm-granite/granite-docling-258M)
- 🎙️ 通过自动语音识别（ASR）模型支持音频
- 🔌 使用 [MCP 服务器](https://docling-project.github.io/docling/usage/mcp/)连接任意智能体
- 🌐 借助 [API 服务器](https://docling-project.github.io/docling/usage/api_server/)（docling-serve）以服务形式运行 Docling
- 💻 简单便捷的命令行工具（CLI）

### 新特性

- 🎬 解析视频文件（MP4、AVI、MOV、MKV 和 WebM），生成 ASR 转录文本和代表性关键帧
- 📄 解析 ODF（OpenDocument Format）文件，包括文本文档（`.odt`）、电子表格（`.ods`）和演示文稿（`.odp`）
- 💼 解析 XBRL（eXtensible Business Reporting Language）和 iXBRL（Inline eXtensible Business Reporting Language）文档，用于财务报告
- 📧 解析电子邮件文件（`.eml`、`.msg`），包括会议邀请
- 📅 解析日历文件（`.ics`、`.ical`、`.icalendar`、`.ifb`），支持事件、任务、日志条目和空闲/忙碌时间，以及参会者、提醒和附件名称
- 📚 解析电子书 EPUB（Electronic Publication）文件
- 🍎 解析 Apple Pages（`.pages`）文档、Numbers（`.numbers`）电子表格和 Keynote（`.key`）演示文稿
- 📝 解析纯文本文件（`.txt`、`.text`）以及 Markdown 超集（`.qmd`、`.Rmd`）
- 📊 图表理解（柱状图、饼图、折线图）：将其转换为表格或代码，并补充详细描述

### 即将推出

- 📝 元数据提取，包括标题、作者、参考文献和语言
- 📝 复杂化学结构理解（分子结构）

## 快速开始

### 1. 安装

```bash
pip install docling
```

> **注意：** docling 自 2.70.0 版本起不再支持 Python 3.9。请使用 Python 3.10 或更高版本。

支持 macOS、Linux 和 Windows 环境，覆盖 x86_64 与 arm64 架构。

更多[详细安装说明](https://docling-project.github.io/docling/getting_started/installation/)请参阅文档。

## 2. 转换文档（CLI）

```bash
docling https://arxiv.org/pdf/2206.01062
```

该命令会在当前目录生成一个 `.md` 文件，其中包含结构化的文档内容。

你也可以通过 Docling CLI 使用 🥚[GraniteDocling](https://huggingface.co/ibm-granite/granite-docling-258M) 及其他视觉语言模型：

```bash
docling --vlm-model granite_docling https://arxiv.org/pdf/2206.01062
```

## 3. Python 用法（推荐）

```python
from docling.document_converter import DocumentConverter

source = "https://arxiv.org/pdf/2408.09869"  # a document via a local path or URL
converter = DocumentConverter()
result = converter.convert(source)
print(result.document.export_to_markdown())  # output: "## Docling Technical Report[...]"
```

更多高级[用法](https://docling-project.github.io/docling/usage/)与[配置](https://docling-project.github.io/docling/getting_started/installation/)选项。

## 文档

有关安装、用法、概念、实践示例（recipes）、扩展等详情，请查阅 Docling [文档](https://docling-project.github.io/docling/)。

## 示例

通过[示例](https://docling-project.github.io/docling/examples/)动手实践，了解如何使用 Docling 应对不同的应用场景。

## 集成

为进一步加速你的 AI 应用开发，请查看 Docling 与主流框架和工具的原生[集成](https://docling-project.github.io/docling/integrations/)。

## 获取帮助与支持

欢迎通过[讨论区](https://github.com/docling-project/docling/discussions)与我们联系。

## 技术报告

如需了解 Docling 内部工作原理的更多细节，请查阅 [Docling 技术报告](https://arxiv.org/abs/2408.09869)。

## 参与贡献

详情请阅读 [Contributing to Docling](https://github.com/docling-project/docling/blob/main/CONTRIBUTING.md)。

## 参考文献

如果你在项目中使用 Docling，请考虑引用以下内容：

```bib
@techreport{Docling,
  author = {Deep Search Team},
  month = {8},
  title = {Docling Technical Report},
  url = {https://arxiv.org/abs/2408.09869},
  eprint = {2408.09869},
  doi = {10.48550/arXiv.2408.09869},
  version = {1.0.0},
  year = {2024}
}
```

## 许可证

Docling 代码库采用 MIT 许可证。
对于各个模型的使用，请参考原始软件包中的模型许可证。

## LF AI & Data

Docling 是 [LF AI & Data 基金会](https://lfaidata.foundation/projects/)的托管项目。

### IBM ❤️ 开源 AI

本项目由 IBM 苏黎世研究院（IBM Research Zurich）的 AI for knowledge 团队发起。

[supported_formats]: https://docling-project.github.io/docling/usage/supported_formats/
[docling_document]: https://docling-project.github.io/docling/concepts/docling_document/
[integrations]: https://docling-project.github.io/docling/integrations/
[extraction]: https://docling-project.github.io/docling/_generated/examples/extraction/
