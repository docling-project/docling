"use strict";

const byId = (id) => document.getElementById(id);
const maxUploadBytes = 20 * 1024 * 1024;
const viewButtons = [...document.querySelectorAll("[data-view]")];
let file = null;
let analysis = null;
let view = "layout";
let busy = false;
let modelReady = false;
let legacyWord = false;

function showError(message = "") {
  byId("input-error").textContent = message;
  byId("input-error").hidden = !message;
}

function updateControls() {
  byId("analyze").disabled = busy || !file || !modelReady;
  for (const id of ["pick-file", "remove-file", "threshold", "max-chars"]) {
    byId(id).disabled = busy;
  }
}

function showState(state, label) {
  byId("result-status").dataset.state = state;
  byId("result-status").textContent = label;
  byId("result-empty").hidden = state === "running" || state === "done";
  byId("task").hidden = state !== "running";
  byId("result").hidden = state !== "done";
}

function suffix(selected) {
  return selected.name.match(/\.[^.]+$/)?.[0].toLowerCase();
}

function chooseFile(selected) {
  if (busy) return;
  showError();
  if (selected) {
    const extension = suffix(selected);
    if (extension !== ".doc" && extension !== ".docx") {
      showError("请选择 .doc 或 .docx 文件。");
      return;
    }
    if (extension === ".doc" && !legacyWord) {
      showError("此服务未启用旧版 Word 转换。请上传 .docx。");
      return;
    }
    if (!selected.size || selected.size > maxUploadBytes) {
      showError("文件必须大于 0 字节，且不超过 20 MB。");
      return;
    }
  }
  file = selected;
  analysis = null;
  byId("layout-pages").replaceChildren();
  byId("selection").hidden = !file;
  byId("file-name").textContent = file?.name ?? "";
  byId("file-size").textContent = file ? `${(file.size / 1024).toFixed(1)} KB` : "";
  showState("idle", file ? "等待处理" : "等待上传");
  updateControls();
}

async function checkService() {
  const indicator = byId("service");
  try {
    const response = await fetch("../api/semantic/status");
    if (!response.ok) throw new Error();
    const status = await response.json();
    modelReady = status.model_ready;
    legacyWord = status.legacy_word;
    byId("formats").textContent = legacyWord
      ? "或拖入 .doc、.docx 文件，最大 20 MB"
      : "或拖入 .docx 文件，最大 20 MB";
    byId("file").accept = legacyWord ? ".doc,.docx" : ".docx";
    indicator.dataset.state = modelReady ? "ready" : "offline";
    indicator.textContent = modelReady ? "本地模型可用" : "本地模型未配置";
    if (!modelReady) showError("请参照 web/README.md 配置本地语义模型。");
  } catch {
    indicator.dataset.state = "offline";
    indicator.textContent = "无法连接本地服务";
  }
  updateControls();
}

function documentElement(tag, className, text) {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

function numberRange(first, last) {
  return first === last ? String(first) : `${first}–${last}`;
}

function appendHeadings(target, path, previous) {
  let firstNew = 0;
  while (firstNew < path.length && path[firstNew] === previous[firstNew]) {
    firstNew += 1;
  }
  // A new section may have the same title as the previous one.
  firstNew = Math.max(0, Math.min(firstNew, path.length - 1));
  for (let level = firstNew; level < path.length; level += 1) {
    const tag = `h${Math.min(level + 3, 6)}`;
    target.append(documentElement(tag, "source-heading", path[level]));
  }
}

function appendText(target, sentences) {
  const first = sentences[0];
  if (first.standalone) {
    target.append(documentElement("pre", "source-table", first.text));
    return;
  }

  let paragraph = documentElement("p", "source-text", first.text);
  target.append(paragraph);
  for (const sentence of sentences.slice(1)) {
    if (sentence.separator === "\n") {
      paragraph = documentElement("p", "source-text", sentence.text);
      target.append(paragraph);
    } else {
      paragraph.append(sentence.separator + sentence.text);
    }
  }
}

function appendFrame(target, sentences, number) {
  const first = sentences[0];
  const last = sentences.at(-1);
  const range = numberRange(first.id, last.id);
  const label = view === "chunks"
    ? `分片 ${number} · 原文 ${range}`
    : `${first.standalone ? "表格" : "句子"} ${range}`;
  const frame = document.createElement("section");
  frame.className = "source-frame";
  frame.setAttribute("aria-label", label);
  frame.append(documentElement("div", "frame-label", label));
  appendText(frame, sentences);
  target.append(frame);
}

function renderLayout(pages) {
  const content = document.createDocumentFragment();
  for (const page of pages ?? []) {
    const figure = document.createElement("figure");
    figure.className = "layout-page";
    const caption = documentElement("figcaption", "layout-caption", `第 ${page.page} 页`);
    const image = document.createElement("img");
    image.alt = page.chunks.length
      ? `第 ${page.page} 页，分片 ${page.chunks.join("、")}`
      : `第 ${page.page} 页`;
    image.width = page.width;
    image.height = page.height;
    image.decoding = "async";
    if (page.page > 1) image.loading = "lazy";
    image.src = `data:image/png;base64,${page.image}`;
    figure.append(caption, image);
    content.append(figure);
  }
  byId("layout-pages").replaceChildren(content);
}

function renderResults() {
  for (const button of viewButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.view === view));
  }
  byId("chunk-count").textContent = analysis.chunks.length;
  byId("sentence-count").textContent = analysis.sentences.length;
  byId("layout-pages").hidden = view !== "layout";
  byId("text-preview").hidden = view === "layout";
  byId("layout-note").textContent = analysis.layout_error ?? "";
  byId("layout-note").hidden = !analysis.layout_error;
  if (view === "layout") return;

  const content = document.createDocumentFragment();
  const source = byId("items");
  source.dataset.view = view;
  const groups = new Map();
  for (const sentence of analysis.sentences) {
    if (!groups.has(sentence.section)) groups.set(sentence.section, []);
    groups.get(sentence.section).push(sentence);
  }
  let previousHeadings = [];
  let chunkIndex = 0;
  for (const sentences of groups.values()) {
    const first = sentences[0];
    const last = sentences.at(-1);
    appendHeadings(content, first.headings, previousHeadings);
    previousHeadings = first.headings;

    if (view === "chunks") {
      while (chunkIndex < analysis.chunks.length && analysis.chunks[chunkIndex].start <= last.id) {
        const chunk = analysis.chunks[chunkIndex];
        appendFrame(content, analysis.sentences.slice(chunk.start - 1, chunk.end), chunk.id);
        chunkIndex += 1;
      }
    } else if (view === "sentences") {
      for (const sentence of sentences) appendFrame(content, [sentence], sentence.id);
    } else {
      let start = 0;
      for (const [index, sentence] of sentences.entries()) {
        if (!sentence.standalone) continue;
        if (index > start) appendText(content, sentences.slice(start, index));
        appendText(content, [sentence]);
        start = index + 1;
      }
      if (start < sentences.length) appendText(content, sentences.slice(start));
    }
  }
  source.replaceChildren(content);
}

async function analyze(event) {
  event.preventDefault();
  if (!file || busy || !modelReady) return;
  busy = true;
  updateControls();
  showError();
  showState("running", "处理中");
  const params = new URLSearchParams({
    suffix: suffix(file),
    threshold: byId("threshold").value,
    max_chars: byId("max-chars").value,
    include_layout: "true",
  });
  try {
    const response = await fetch(`../api/semantic/analyze?${params}`, { method: "POST", body: file });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : "无法处理文档，请检查设置后重试。");
    }
    analysis = data;
    view = data.pages?.length ? "layout" : "chunks";
    viewButtons.find((button) => button.dataset.view === "layout").disabled = !data.pages?.length;
    renderLayout(data.pages);
    renderResults();
    showState("done", "已完成");
  } catch (error) {
    analysis = null;
    showError(error instanceof Error ? error.message : "处理失败，请重试。");
    showState("error", "处理失败");
  } finally {
    busy = false;
    updateControls();
  }
}

function download(format) {
  if (!analysis) return;
  const markdown = () => analysis.chunks.map((chunk) => {
    const range = numberRange(chunk.start, chunk.end);
    const path = chunk.headings.length ? ` · ${chunk.headings.join(" / ")}` : "";
    return `## 分片 ${chunk.id}\n\n原文编号 ${range}${path}\n\n${chunk.text}`;
  }).join("\n\n");
  const { pages, layout_error, ...textAnalysis } = analysis;
  const content = format === "json"
    ? JSON.stringify({ file: file.name, ...textAnalysis }, null, 2)
    : markdown();
  const type = format === "json" ? "application/json" : "text/markdown";
  const url = URL.createObjectURL(new Blob([content], { type: `${type};charset=utf-8` }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `${file.name.replace(/\.[^.]+$/, "")}-语义分片.${format}`;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

byId("pick-file").addEventListener("click", () => byId("file").click());
byId("file").addEventListener("change", (event) => {
  if (event.target.files.length) chooseFile(event.target.files[0]);
  event.target.value = "";
});
byId("remove-file").addEventListener("click", () => {
  chooseFile(null);
  byId("pick-file").focus();
});
const dropzone = byId("dropzone");
dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy) dropzone.dataset.drag = "true";
});
dropzone.addEventListener("dragleave", () => { delete dropzone.dataset.drag; });
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  delete dropzone.dataset.drag;
  if (event.dataTransfer.files.length) chooseFile(event.dataTransfer.files[0]);
});
byId("threshold").addEventListener("input", (event) => {
  byId("threshold-value").textContent = Number(event.target.value).toFixed(2);
});
byId("semantic-form").addEventListener("submit", analyze);
for (const button of viewButtons) {
  button.addEventListener("click", () => {
    view = button.dataset.view;
    renderResults();
  });
}
byId("download-json").addEventListener("click", () => download("json"));
byId("download-markdown").addEventListener("click", () => download("md"));
checkService();
