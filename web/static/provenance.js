const byId = (id) => document.getElementById(id);
const status = byId("trace-status");
const maxBytes = 20 * 1024 * 1024;
const maxPages = 10;
let review;

async function requestJson(url, options) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) {
    throw new Error(typeof result.detail === "string" ? result.detail : "请求失败。");
  }
  return result;
}

function item(meta, text, handler) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "trace-item";
  button.setAttribute("aria-pressed", "false");
  const label = document.createElement("span");
  label.className = "trace-meta";
  label.textContent = meta;
  button.append(label, document.createTextNode(text));
  button.addEventListener("click", handler);
  return button;
}

function selectButton(container, button) {
  for (const child of container.children) {
    child.setAttribute("aria-pressed", String(child === button));
  }
}

function showSource(entry) {
  byId("preview-heading").textContent = `${review.filename} · 第 ${entry.page.page} 页`;
  byId("source-image").src = `data:image/png;base64,${entry.page.image}`;
  const boxes = entry.segment.line_indexes.map((index) => {
    const line = entry.page.lines[index];
    const box = document.createElement("span");
    box.className = "trace-box";
    box.style.inset = `${line.top * 100}% ${(1 - line.right) * 100}% ${(1 - line.bottom) * 100}% ${line.left * 100}%`;
    return box;
  });
  byId("source-boxes").replaceChildren(...boxes);
  byId("preview").hidden = false;
}

function showCandidates(chunkIndex) {
  const list = byId("candidates");
  const candidates = review.matches[chunkIndex];
  byId("preview").hidden = true;
  byId("confirm").hidden = true;
  byId("preview-heading").textContent = "扫描原图";
  if (candidates.length === 0) {
    list.textContent = "未找到达到相似度门槛的 OCR 候选。";
    return;
  }
  const buttons = candidates.map((candidate) => {
    const entry = review.segments[candidate.segment];
    const key = `${chunkIndex}:${candidate.segment}`;
    const similarity = Math.round(candidate.similarity * 100);
    const note = review.confirmed.has(key)
      ? "人工已确认"
      : candidate.differences.join("、") || "待核对";
    const button = item(
      `第 ${entry.page.page} 页 · 相似度 ${similarity}% · ${note}`,
      entry.segment.text,
      () => {
        selectButton(list, button);
        showSource(entry);
        const confirm = byId("confirm");
        confirm.hidden = false;
        confirm.disabled = review.confirmed.has(key);
        confirm.textContent = confirm.disabled ? "已确认" : "确认这条关联";
        confirm.onclick = () => {
          review.confirmed.add(key);
          showCandidates(chunkIndex);
          list.children[candidates.indexOf(candidate)].click();
          status.textContent = review.demo
            ? "示例关联已确认。"
            : "已确认关联，刷新页面后本次审核记录会清除。";
        };
      },
    );
    return button;
  });
  list.replaceChildren(...buttons);
  buttons[0].click();
}

function showReview({ filename, chunks, matches, segments, demo = false }) {
  review = { filename, matches, segments, demo, confirmed: new Set() };
  const list = byId("chunks");
  const buttons = chunks.map((chunk, index) => {
    const button = item(`分片 ${chunk.id} · ${matches[index].length} 条候选`, chunk.text, () => {
      selectButton(list, button);
      showCandidates(index);
    });
    return button;
  });
  list.replaceChildren(...buttons);
  byId("results").hidden = !buttons.length;
  buttons[0]?.click();
}

byId("trace-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const word = byId("word").files[0];
  const source = byId("scan").files[0];
  if (word.size > maxBytes || source.size > maxBytes) {
    status.textContent = "文件超过 20 MB，请缩小后重试。";
    return;
  }
  const suffix = word.name.toLowerCase().endsWith(".docx") ? ".docx" : ".doc";
  byId("run").disabled = true;
  byId("demo").disabled = true;
  byId("results").hidden = true;
  status.textContent = "正在拆分 Word 文档…";
  try {
    const analysis = await requestJson(`../api/semantic/analyze?suffix=${suffix}`, {
      method: "POST", body: word,
    });
    if (analysis.chunks.length === 0) {
      status.textContent = "Word 中没有可匹配的正文。";
      return;
    }
    if (analysis.chunks.length > 400) {
      throw new Error("Word 分片超过 400 块，请缩小文件范围。");
    }
    const segments = [];
    let pageCount = 1;
    for (let number = 1; number <= Math.min(maxPages, pageCount); number += 1) {
      status.textContent = `正在识别扫描件第 ${number} 页…`;
      const page = await requestJson(`../api/ocr/page?page=${number}`, {
        method: "POST", body: source,
      });
      pageCount = page.page_count;
      for (const segment of page.segments) {
        if (segment.text.trim()) segments.push({ page, segment });
      }
      if (segments.length > 3000) {
        throw new Error("OCR 文本超过 3000 条，请缩小扫描范围。");
      }
    }
    status.textContent = "正在检索语义候选…";
    const matches = await requestJson("../api/provenance/match", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        queries: analysis.chunks.map((chunk) => chunk.text),
        segments: segments.map((entry) => entry.segment.text),
      }),
    });
    showReview({ filename: source.name, chunks: analysis.chunks, matches, segments });
    status.textContent = `已匹配 ${analysis.chunks.length} 个分片，扫描了 ${Math.min(maxPages, pageCount)} / ${pageCount} 页。候选需核对。`;
  } catch (error) {
    status.textContent = error.message;
  } finally {
    byId("run").disabled = false;
    byId("demo").disabled = false;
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
    page, segment: { text: line.text, line_indexes: [index] },
  }));
  showReview({
    filename: "合同示例.pdf",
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
