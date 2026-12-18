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

## OCR 原图对照

在 `docling-serve` 环境中装好 RapidOCR、PyTorch 和 `pypdfium2`，然后下载本地模型。

```bash
docling-tools models download rapidocr --rapidocr-backend-lang torch:ch \
  -o "$HOME/.cache/docling/models"
```

按「启动」中的命令启动工作台，点击顶部的「OCR 对照」，或打开 <http://127.0.0.1:5002/workspace/ocr.html>。如果同一个工作台启动在 `5003`，将链接端口改为 `5003`。模型保存在其他目录时，启动前将 `DOCLING_WEB_OCR_ARTIFACTS_DIR` 设为包含 `RapidOcr` 子目录的路径。

选择或拖入不超过 20 MB 的 PNG、JPEG、WebP 或 PDF 文件，页面会识别第一页。左侧显示原图和识别框，右侧显示识别文字。点击任一侧可选中并定位另一侧的对应区域。PDF 可以翻页逐页识别。点击「复制所选」复制当前条目，未选择时可复制本页文字。

右侧默认使用「按语义合并」。页面结合标点、行距和对齐判断跨行续句。配置 `DOCLING_WEB_EMBEDDING_DIR` 后，位置上可能相连的行还会用 Word 分片的本地模型比较语义。一个合并条目可对应多个原始识别框。切换「逐行显示」可以核对 OCR 原始行。

HTTP 接口 `POST /api/ocr/page?page=1` 接收文件的二进制请求体。返回的 `lines` 包含 OCR 原始行，每行含 `left`、`top`、`right` 和 `bottom`，坐标以预览左上角为原点，并按图像宽高归一化到 `0` 到 `1`。合并后的 `segments` 包含 `text` 和从零开始的原始行索引 `line_indexes`。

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

## Word 与扫描件语义溯源

从工作台打开「语义溯源」，上传一份 Word，可同时选择多份 PDF 或图片。页面为每个 Word 分片从这一批扫描件中查找最多三处候选。每份 PDF 最多识别前 10 页，每批最多识别 20 页。若扫描件页数超过上限，页面先为每份扫描件保留至少一页。处理完成后，页面显示识别页数和总页数。

匹配结束后，页面显示找到候选的 Word 分片数，并打开第一个有候选的分片。右侧扫描原图一次显示一处候选，并标明文件名和页码。用「上一处」或「下一处」切换识别框。数字或否定措辞有差异时，页面会提示核对。确认记录保存在当前页面。

单独的聊天时间戳和「好的」「是的」等简短应答会从候选中滤除。如果同一识别段包含具体事实或报告日期等字段，该段仍可参与匹配。

页面只显示有共同原文，或有对应日期、报告季度、付款金额的候选。只匹配到字段时，页面会标出对应的字段。对于培训退款条款，系统也能匹配常见改写，例如「第一轮考试」与「初试」。考试阶段、通过条件、凭证和退款结果必须对应。未找到对应内容时，页面显示空结果。其他类型的深度改写、图片字迹不清或关键内容只出现在画面中时，可能找不到候选。

金额比较会统一阿拉伯数字、中文数字和中文大写金额。例如 Word 中的「转账 50000 元」可以定位 OCR 中的「五万」或「人民币伍万元整」。页面标为「仅金额对应」。单独出现的编号和带数量单位的数字不作为金额对应。

左侧按原文顺序显示 Word。带框的区域有候选。点击任一行的框，右侧会定位该行所属分片的首个候选位置。开启 `DOCLING_WEB_ENABLE_WORD_LAYOUT=1` 且本机可以用 LibreOffice 渲染时，页面按 Word 原版式逐行画框。原版式不可用时，页面保留正文、标题和段落顺序，并在对应文本上画框。

溯源使用上面的本地 multilingual E5 和 RapidOCR 模型设置。也可以单独启动溯源页面：

```sh
python -m uvicorn web.provenance:create_app --factory --host 127.0.0.1 --port 3000
```

访问 `/workspace/provenance.html`。页面内的「查看示例」使用预设候选和分数，供核对交互。
