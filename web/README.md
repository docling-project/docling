# Docling 文档转换工作台

工作台复用 Docling Serve 的异步文件转换接口。将本地文档拖到页面，设置 OCR 和表格识别，再预览或下载 Markdown 与 JSON。

## 启动

在仓库根目录运行。下面的命令使用已安装 Docling Serve 的 Conda 环境。

```bash
conda activate docling-serve
DOCLING_DEVICE=cpu DOCLING_SERVE_ENABLE_REMOTE_SERVICES=false \
  python -m uvicorn web.serve:create_workspace --factory --host 127.0.0.1 --port 5002
```

用浏览器打开 <http://127.0.0.1:5002/workspace/>。

## 转换状态

页面显示排队、转换、结果读取和完成状态，以及已用时间。Docling Serve 的接口提供文档级状态和计数。停止等待会暂停网页查询，可用「继续查看进度」恢复查询。

## Word 文档语义分片

工作台顶部的「语义分片」打开 `/workspace/semantic.html`。上传 Word 并处理后，默认显示带分片框的 Word 页面。跨页的同一分片使用相同编号。可切换到分片文本、句子框和正文，并下载 Markdown 或 JSON。

### 准备本地模型

在仓库根目录激活 `docling-serve` 环境，再下载本地模型。网页、Python 函数和 HTTP API 都使用同一份模型。

```bash
conda activate docling-serve
hf download intfloat/multilingual-e5-small \
  --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 \
  --include config.json tokenizer_config.json tokenizer.json model.safetensors \
  --local-dir "$HOME/.cache/docling-web/multilingual-e5-small"
```

### 打开网页

启动工作台。`DOCLING_WEB_ENABLE_WORD_LAYOUT=1` 启用原版式预览，需要本机安装 LibreOffice 和 Python 包 `pypdfium2`。`DOCLING_WEB_ENABLE_LEGACY_WORD=1` 启用旧版 `.doc` 转换。原版式在本机渲染，分页和字形取决于 LibreOffice 与本机字体。请给 LibreOffice 配置文档语言所需的字体。单独的无界面 LibreOffice 可通过 `FONTCONFIG_FILE` 指定字体配置。

```bash
DOCLING_WEB_EMBEDDING_DIR="$HOME/.cache/docling-web/multilingual-e5-small" \
  DOCLING_WEB_ENABLE_LEGACY_WORD=1 \
  DOCLING_WEB_ENABLE_WORD_LAYOUT=1 \
  DOCLING_DEVICE=cpu DOCLING_SERVE_ENABLE_REMOTE_SERVICES=false \
  DOCLING_SERVE_LOAD_MODELS_AT_BOOT=false \
  python -m uvicorn web.serve:create_workspace --factory --host 127.0.0.1 --port 5003
```

打开 <http://127.0.0.1:5003/workspace/semantic.html>，选择或拖入不超过 20 MB 的 Word 文档，再点击「开始拆句与合并」。文档内容和向量计算留在本机。Word 正文处理不包含图片 OCR。

原版式预览最多支持 30 页。渲染失败或无法在页面上定位每个分片时，页面提示原因，并显示文本结果。

相似度阈值默认为 `0.84`，分片字符上限默认为 `600`。每个候选句会与上一句和当前分片的平均向量比较。段落之间可以合并，章节边界和表格会结束当前分片。超长单句和表格保留在独立分片中。模型在计算单句向量时最多读取 512 个 token，导出的原文保留完整内容。

### 用 Python 函数获得相同分片

从仓库根目录运行以下代码，将 `document.docx` 改为你的文件路径。纯文本分片可以直接调用函数，无需启动网页服务。旧版 `.doc` 文件需将 `allow_legacy` 设为 `True`，并安装 LibreOffice。

```python
from dataclasses import asdict
from pathlib import Path

from web.semantic import analyze, get_encoder, merge_sentences, read_word

source = Path("document.docx")
model_dir = Path.home() / ".cache" / "docling-web" / "multilingual-e5-small"

document = read_word(
    source.read_bytes(), suffix=source.suffix.lower(), allow_legacy=False
)
sentences = analyze(document)
vectors = get_encoder(model_dir).encode(sentences)
chunks = merge_sentences(sentences, vectors, threshold=0.84, max_chars=600)

for chunk in chunks:
    print(asdict(chunk))
```

`sentences` 包含拆出的语句和原文编号。每个 `chunk` 包含 `id`、`text`、`headings`、`start` 和 `end`。`start` 和 `end` 都包含在该分片的原文编号范围内。

### 用 HTTP API 获得相同分片

按「打开网页」中的命令启动服务。用 `POST /api/semantic/analyze`，把文件以二进制请求体发送。将 `suffix` 改为文件的实际扩展名。支持 `.docx` 和已启用旧版转换时的 `.doc`。

```bash
curl --fail-with-body --noproxy 127.0.0.1 \
  -H 'Content-Type: application/octet-stream' \
  --data-binary '@document.docx' \
  'http://127.0.0.1:5003/api/semantic/analyze?suffix=.docx&threshold=0.84&max_chars=600' \
  -o chunks.json
```

返回的 `sentences` 是拆句结果，`chunks` 是合并结果。要与网页得到相同的语义分片，请使用相同的输入文件、模型、`threshold` 和 `max_chars`。

要同时取得网页使用的带框页面，在 URL 末尾加上 `&include_layout=true`，并在启动服务时启用 `DOCLING_WEB_ENABLE_WORD_LAYOUT=1`。成功时，`pages` 中每项包含页码 `page`、图片尺寸 `width` 和 `height`、页内分片编号 `chunks`，以及 Base64 编码的 PNG `image`。渲染或定位失败时，`layout_error` 说明原因，文本分片仍会返回。

### 测试

从仓库根目录运行 `python -m unittest web.test_semantic web.test_word_layout` 可以验证拆句、合并、Word 文档提取和页面标注。
