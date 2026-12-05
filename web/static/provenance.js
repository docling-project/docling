const byId = (id) => document.getElementById(id);
const status = byId("trace-status");
const maxBytes = 20 * 1024 * 1024;
const maxPagesPerFile = 10;
const maxScanPages = 20;
const matchLabels = {
  date: "仅日期对应",
  quarter: "仅报告季度对应",
  amount: "仅金额对应",
  refund_terms: "退款条件、凭证和结果对应",
};
let review;

async function requestJson(url, options) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) {
    throw new Error(typeof result.detail === "string" ? result.detail : "请求失败。");
  }
  return result;
}

function placeBox(box, bounds, width = 1, height = 1) {
  const { left, right, top, bottom } = bounds;
  box.style.inset = `${top / height * 100}% ${(1 - right / width) * 100}% ${(1 - bottom / height) * 100}% ${left / width * 100}%`;
}

function showSource({ filename, page, segment }) {
  byId("preview-heading").textContent = `${filename} · 第 ${page.page} 页`;
  byId("source-image").src = `data:image/png;base64,${page.image}`;
  const boxes = segment.line_indexes.map((index) => {
    const line = page.lines[index];
    const box = document.createElement("span");
    box.className = "trace-box";
    placeBox(box, line);
    return box;
  });
  byId("source-boxes").replaceChildren(...boxes);
  const preview = byId("preview");
  preview.hidden = false;
  preview.scrollTop = 0;
  const target = boxes[0];
  if (target) {
    const reveal = () => {
      if (target.isConnected) preview.scrollTop = target.offsetTop - preview.clientHeight / 3;
    };
    byId("source-image").decode().then(reveal, () => {});
  }
}

function showCandidate(chunkIndex, matchIndex = 0) {
  const candidates = review.matches[chunkIndex];
  const candidate = candidates[matchIndex];
  const confirm = byId("confirm");
  byId("review-controls").hidden = !candidate;
  byId("review-empty").hidden = Boolean(candidate);
  confirm.hidden = !candidate;
  if (!candidate) {
    byId("preview").hidden = true;
    byId("preview-heading").textContent = "扫描原图";
    return;
  }
  showSource(review.segments[candidate.segment]);
  byId("review-navigation").hidden = candidates.length === 1;
  const previous = byId("previous-match");
  previous.disabled = matchIndex === 0;
  previous.onclick = () => showCandidate(chunkIndex, matchIndex - 1);
  const next = byId("next-match");
  next.disabled = matchIndex === candidates.length - 1;
  next.onclick = () => showCandidate(chunkIndex, matchIndex + 1);

  const key = `${chunkIndex}:${candidate.segment}`;
  const updateConfirmation = () => {
    const confirmed = review.confirmed.has(key);
    const note = confirmed
      ? "人工已确认"
      : ["待核对", matchLabels[candidate.basis], ...candidate.differences].filter(Boolean).join(" · ");
    byId("review-position").textContent = `候选位置 ${matchIndex + 1} / ${candidates.length} · ${note}`;
    confirm.disabled = confirmed;
    confirm.textContent = confirmed ? "已确认" : "确认这条关联";
  };
  updateConfirmation();
  confirm.onclick = () => {
    review.confirmed.add(key);
    updateConfirmation();
    status.textContent = review.demo
      ? "示例关联已确认。"
      : "已确认关联，刷新页面后本次审核记录会清除。";
  };
}

function selectChunk(index) {
  review.wordTargets.get(review.selected)?.forEach((target) => target.setAttribute("aria-pressed", "false"));
  review.wordTargets.get(index)?.forEach((target) => target.setAttribute("aria-pressed", "true"));
  review.selected = index;
  showCandidate(index);
}

function registerWordTarget(target, index) {
  const count = review.matches[index].length;
  const chunk = review.chunks[index];
  const label = `分片 ${chunk.id} · ${count} 条候选`;
  const targets = review.wordTargets.get(index) ?? [];
  target.tabIndex = targets.length === 0 ? 0 : -1;
  target.dataset.match = String(count > 0);
  target.setAttribute("aria-pressed", "false");
  target.setAttribute("aria-label", `${label}。 ${chunk.text}`);
  target.title = label;
  target.addEventListener("click", () => selectChunk(index));
  targets.push(target);
  review.wordTargets.set(index, targets);
}

function renderWordPages(pages) {
  const indexes = new Map(review.chunks.map((chunk, index) => [chunk.id, index]));
  return pages.map((page) => {
    const figure = document.createElement("figure");
    figure.className = "trace-word-page";
    const caption = document.createElement("figcaption");
    caption.textContent = `第 ${page.page} 页`;
    const surface = document.createElement("div");
    surface.className = "trace-image";
    const image = document.createElement("img");
    image.alt = `Word 原文第 ${page.page} 页`;
    image.width = page.width;
    image.height = page.height;
    image.loading = page.page === 1 ? "eager" : "lazy";
    image.src = `data:image/png;base64,${page.image}`;
    surface.append(image);
    for (const line of page.line_boxes) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "trace-word-box";
      placeBox(button, line.bounds, page.width, page.height);
      registerWordTarget(button, indexes.get(line.chunk));
      surface.append(button);
    }
    figure.append(caption, surface);
    return figure;
  });
}

function renderWordText(sentences) {
  const documentText = document.createElement("article");
  documentText.className = "trace-word-text";
  let previousHeadings = [];
  for (const [index, chunk] of review.chunks.entries()) {
    const entries = sentences.slice(chunk.start - 1, chunk.end);
    const headings = chunk.headings ?? [];
    const changedLevel = headings.findIndex((name, level) => name !== previousHeadings[level]);
    if (changedLevel === -1 && index > 0) {
      documentText.append(document.createTextNode(entries[0]?.separator ?? "\n"));
    }
    for (let level = changedLevel; level >= 0 && level < headings.length; level += 1) {
      const title = document.createElement(`h${Math.min(level + 3, 6)}`);
      title.textContent = headings[level];
      documentText.append(title);
    }
    const fragment = document.createElement("span");
    fragment.className = "trace-word-fragment";
    fragment.setAttribute("role", "button");
    fragment.textContent = entries.length
      ? entries[0].text + entries.slice(1).map((entry) => entry.separator + entry.text).join("")
      : chunk.text;
    fragment.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        fragment.click();
      }
    });
    documentText.append(fragment);
    registerWordTarget(fragment, index);
    previousHeadings = headings;
  }
  return [documentText];
}

function showReview({ chunks, matches, segments, sentences = [], pages, layoutError, demo = false }) {
  review = { chunks, matches, segments, demo, confirmed: new Set(), wordTargets: new Map() };
  const note = byId("word-layout-note");
  note.textContent = layoutError ? `显示提取的正文。 ${layoutError}` : "";
  note.hidden = !layoutError;
  const word = byId("chunks");
  word.replaceChildren(...(pages?.length ? renderWordPages(pages) : renderWordText(sentences)));
  word.scrollTop = 0;
  byId("results").hidden = !chunks.length;
  const firstMatch = matches.findIndex((candidates) => candidates.length > 0);
  if (firstMatch >= 0) {
    selectChunk(firstMatch);
    review.wordTargets.get(firstMatch)?.[0]?.scrollIntoView({ block: "nearest", inline: "nearest" });
  } else if (chunks.length) {
    showCandidate(0);
  }
}

async function scanEvidence(sources) {
  const segments = [];
  let scannedPages = 0;
  let totalPages = 0;
  for (const [index, source] of sources.entries()) {
    // Reserve one page for each later file in the batch.
    const remainingFiles = sources.length - index - 1;
    const pageLimit = Math.min(maxPagesPerFile, maxScanPages - scannedPages - remainingFiles);
    let pageCount = 1;
    for (let number = 1; number <= Math.min(pageLimit, pageCount); number += 1) {
      status.textContent = `正在识别 ${index + 1} / ${sources.length} 个文件 · ${source.name} 第 ${number} 页…`;
      let page;
      try {
        page = await requestJson(`../api/ocr/page?page=${number}`, {
          method: "POST", body: source,
        });
      } catch (error) {
        throw new Error(`${source.name} 第 ${number} 页识别失败。 ${error.message}`);
      }
      scannedPages += 1;
      pageCount = page.page_count;
      for (const segment of page.segments) {
        if (segment.text.trim()) segments.push({ filename: source.name, page, segment });
      }
      if (segments.length > 3000) {
        throw new Error("OCR 文本超过 3000 条，请分批上传扫描件。");
      }
    }
    totalPages += pageCount;
  }
  return { segments, scannedPages, totalPages };
}

byId("trace-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const wordInput = byId("word");
  const scanInput = byId("scan");
  const word = wordInput.files[0];
  const sources = Array.from(scanInput.files);
  if (sources.length > maxScanPages) {
    status.textContent = `一次最多选择 ${maxScanPages} 份扫描件，请分批上传。`;
    return;
  }
  const oversized = [word, ...sources].find((file) => file.size > maxBytes);
  if (oversized) {
    status.textContent = `${oversized.name} 超过 20 MB，请缩小后重试。`;
    return;
  }
  const suffix = word.name.toLowerCase().endsWith(".docx") ? ".docx" : ".doc";
  byId("run").disabled = true;
  byId("demo").disabled = true;
  wordInput.disabled = true;
  scanInput.disabled = true;
  byId("results").hidden = true;
  status.textContent = "正在拆分 Word 文档…";
  try {
    const analysis = await requestJson(`../api/semantic/analyze?suffix=${suffix}&interactive_layout=true`, {
      method: "POST", body: word,
    });
    if (analysis.chunks.length === 0) {
      status.textContent = "Word 中没有可匹配的正文。";
      return;
    }
    if (analysis.chunks.length > 400) {
      throw new Error("Word 分片超过 400 块，请缩小文件范围。");
    }
    const { segments, scannedPages, totalPages } = await scanEvidence(sources);
    status.textContent = "正在检索语义候选…";
    const matches = await requestJson("../api/provenance/match", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        queries: analysis.chunks.map((chunk) => chunk.text),
        segments: segments.map((entry) => entry.segment.text),
      }),
    });
    showReview({
      chunks: analysis.chunks, matches, segments,
      sentences: analysis.sentences, pages: analysis.pages, layoutError: analysis.layout_error,
    });
    const matchedChunks = matches.filter((candidates) => candidates.length > 0).length;
    const progress = `已扫描 ${sources.length} 个文件，共 ${scannedPages} / ${totalPages} 页。`;
    const summary = !segments.length
      ? "扫描件中没有识别到文字。"
      : matchedChunks
        ? `${matchedChunks} / ${analysis.chunks.length} 个 Word 分片找到候选。`
        : `已检索 ${analysis.chunks.length} 个 Word 分片，未找到可核对的候选。`;
    status.textContent = `${progress} ${summary}`;
  } catch (error) {
    status.textContent = error.message;
  } finally {
    byId("run").disabled = false;
    byId("demo").disabled = false;
    wordInput.disabled = false;
    scanInput.disabled = false;
  }
});

byId("demo").addEventListener("click", () => {
  const lines = [
    { text: "买方应在验收通过之日起 30 日内支付款项。", left: 0.08, right: 0.90, top: 0.28, bottom: 0.36 },
    { text: "另一批货物于验收通过之日起 60 日内付款。", left: 0.08, right: 0.92, top: 0.49, bottom: 0.57 },
  ];
  const canvas = document.createElement("canvas");
  canvas.width = 850;
  canvas.height = 480;
  const context = canvas.getContext("2d");
  context.fillStyle = "#fffdf7";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "#1e293b";
  context.font = "bold 34px sans-serif";
  context.fillText("合同条款示例", 68, 78);
  context.font = "28px sans-serif";
  for (const line of lines) {
    context.fillText(line.text, 75, line.bottom * canvas.height - 8, 675);
  }
  const page = { page: 1, image: canvas.toDataURL("image/png").split(",")[1], lines };
  const segments = lines.map((line, index) => ({
    filename: "合同示例.pdf", page, segment: { text: line.text, line_indexes: [index] },
  }));
  showReview({
    chunks: [
      { id: 1, text: "验收合格后 30 天内付款。" },
      { id: 2, text: "保修期为两年。" },
    ],
    segments,
    matches: [[
      { segment: 0, similarity: 0.94, differences: [] },
      { segment: 1, similarity: 0.88, differences: ["数字不一致"] },
    ], []],
    demo: true,
  });
  status.textContent = "示例使用预设候选和分数，用于查看核对流程。";
});
