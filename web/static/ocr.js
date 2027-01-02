"use strict";

const byId = (id) => document.getElementById(id);
const maxUpload = 20 * 1024 * 1024;
const extensions = /\.(png|jpe?g|webp|pdf)$/i;
const imageScroll = byId("image-scroll");
const textScroll = byId("text-scroll");
const upload = byId("ocr-upload");
const sheet = byId("ocr-sheet");
const sourceImage = byId("ocr-image");
const regions = byId("regions");
const textLines = byId("text-lines");
const zoom = byId("zoom");
const lineDisplay = byId("line-display");
const selectionInfo = byId("selection-info");
const copyButton = byId("copy-text");
const previous = byId("prev-page");
const next = byId("next-page");
const compact = matchMedia("(max-width: 760px)");

let file = null;
let page = null;
let selected = null;
let linked = null;
let controls = [];
let shownSegments = [];
let currentRequest = null;
let dragDepth = 0;
const cachedPages = new Map();

function setError(text = "") {
  const error = byId("ocr-error");
  error.hidden = !text;
  error.textContent = text;
}

function setStatus(state, text) {
  const badge = byId("ocr-status");
  badge.dataset.state = state;
  badge.textContent = text;
}

function updateButtons() {
  const busy = Boolean(currentRequest);
  previous.disabled = busy || !page || page.page <= 1;
  next.disabled = busy || !page || page.page >= page.page_count;
  copyButton.disabled = busy || !page?.lines.length;
  zoom.disabled = !page;
  lineDisplay.disabled = busy || !page?.lines.length;
}

function retainLink(index) {
  if (linked === index) return;
  if (linked !== null) {
    for (const button of controls[linked]) delete button.dataset.linked;
  }
  linked = index;
  if (linked !== null) {
    for (const button of controls[linked]) button.dataset.linked = "true";
  }
}

function reveal(target, container) {
  const area = container.getBoundingClientRect();
  const item = target.getBoundingClientRect();
  if (item.top < area.top || item.bottom > area.bottom) {
    container.scrollTop += (item.top + item.bottom - area.top - area.bottom) / 2;
  }
  if (item.left < area.left || item.right > area.right) {
    container.scrollLeft += (item.left + item.right - area.left - area.right) / 2;
  }
  if (compact.matches) {
    const bounds = target.getBoundingClientRect();
    if (bounds.top < 0 || bounds.bottom > window.innerHeight) {
      target.scrollIntoView({ block: "center", inline: "nearest" });
    }
  }
}

function chooseLine(index, fromImage) {
  if (selected !== null) {
    for (const button of controls[selected]) button.setAttribute("aria-pressed", "false");
  }
  selected = index;
  const [line, ...regionsForLine] = controls[index];
  const region = regionsForLine[0];
  for (const button of controls[index]) button.setAttribute("aria-pressed", "true");
  selectionInfo.textContent = `已选第 ${index + 1} 条 · ${regionsForLine.length} 个识别框`;
  copyButton.textContent = "复制所选";
  reveal(fromImage ? line : region, fromImage ? textScroll : imageScroll);
}

function showPage(result) {
  page = result;
  selected = null;
  linked = null;
  controls = [];
  selectionInfo.textContent = "";
  copyButton.textContent = "复制本页";
  byId("page-info").textContent = `第 ${page.page} / ${page.page_count} 页`;
  byId("image-empty").hidden = true;
  sheet.hidden = false;
  sourceImage.width = page.width;
  sourceImage.height = page.height;
  sourceImage.alt = `第 ${page.page} 页原图`;
  sourceImage.src = `data:image/png;base64,${page.image}`;

  const boxes = document.createDocumentFragment();
  const items = document.createDocumentFragment();
  shownSegments = lineDisplay.value === "raw"
    ? page.lines.map((line, index) => ({ text: line.text, line_indexes: [index] }))
    : page.segments;

  shownSegments.forEach((segment, index) => {
    const number = index + 1;
    const item = document.createElement("li");
    const row = document.createElement("button");
    row.type = "button";
    row.className = "ocr-line";
    row.setAttribute("aria-pressed", "false");
    const count = document.createElement("span");
    count.className = "ocr-line-number";
    count.textContent = number;
    const text = document.createElement("span");
    text.textContent = segment.text;
    row.append(count, text);
    item.append(row);
    items.append(item);
    row.addEventListener("click", () => chooseLine(index, false));

    const sourceBoxes = segment.line_indexes.map((lineIndex) => {
      const line = page.lines[lineIndex];
      const region = document.createElement("button");
      region.type = "button";
      region.className = "ocr-region";
      region.style.inset = `${line.top * 100}% ${(1 - line.right) * 100}% ${(1 - line.bottom) * 100}% ${line.left * 100}%`;
      region.setAttribute("aria-label", `第 ${number} 条，${line.text}`);
      region.setAttribute("aria-pressed", "false");
      region.addEventListener("click", () => chooseLine(index, true));
      boxes.append(region);
      return region;
    });
    controls.push([row, ...sourceBoxes]);

    for (const button of controls[index]) {
      button.addEventListener("pointerenter", () => retainLink(index));
      button.addEventListener("pointerleave", () => retainLink(null));
    }
  });
  regions.replaceChildren(boxes);
  textLines.replaceChildren(items);
  byId("text-empty").textContent = "本页没有识别到文字。";
  byId("text-empty").hidden = page.lines.length > 0;
  textLines.hidden = !page.lines.length;
  imageScroll.scrollTo(0, 0);
  textScroll.scrollTo(0, 0);
  setStatus("done", `${shownSegments.length} 条`);
  updateButtons();
}

async function recognize(number) {
  setError();
  currentRequest?.abort();
  currentRequest = null;
  if (cachedPages.has(number)) {
    showPage(cachedPages.get(number));
    return;
  }
  const request = new AbortController();
  currentRequest = request;
  setStatus("running", `正在识别第 ${number} 页`);
  updateButtons();
  try {
    const response = await fetch(`../api/ocr/page?page=${number}`, {
      method: "POST", body: file, signal: request.signal,
    });
    const data = await response.json();
    if (request.signal.aborted) return;
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "无法识别这个文件。");
    if (cachedPages.size >= 3) cachedPages.delete(cachedPages.keys().next().value);
    cachedPages.set(number, data);
    showPage(data);
  } catch (error) {
    if (request.signal.aborted) return;
    setError(error.message || "本地 OCR 服务请求失败。");
    setStatus("error", "识别失败");
  } finally {
    if (currentRequest === request) {
      currentRequest = null;
      updateButtons();
    }
  }
}

function chooseFile(candidate) {
  if (!candidate) return;
  if (!extensions.test(candidate.name)) {
    setError("请选择 PNG、JPEG、WebP 或 PDF 文件。");
    return;
  }
  if (!candidate.size || candidate.size > maxUpload) {
    setError("文件必须大于 0 字节，且不超过 20 MB。");
    return;
  }

  file = candidate;
  page = null;
  selected = null;
  linked = null;
  controls = [];
  cachedPages.clear();
  regions.replaceChildren();
  textLines.replaceChildren();
  sourceImage.removeAttribute("src");
  byId("file-info").textContent = file.name;
  byId("page-info").textContent = "第 — 页";
  byId("image-empty").hidden = false;
  byId("text-empty").hidden = false;
  byId("text-empty").textContent = "正在识别文字。";
  sheet.hidden = true;
  textLines.hidden = true;
  selectionInfo.textContent = "";
  copyButton.textContent = "复制本页";
  recognize(1);
}

byId("pick-image").addEventListener("click", () => byId("ocr-file").click());
byId("ocr-file").addEventListener("change", (event) => {
  chooseFile(event.target.files[0]);
  event.target.value = "";
});

const dropTarget = byId("source-title").closest("main");
dropTarget.addEventListener("dragenter", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  dragDepth += 1;
  upload.dataset.drag = "true";
});
dropTarget.addEventListener("dragover", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
});
dropTarget.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) delete upload.dataset.drag;
});
dropTarget.addEventListener("drop", (event) => {
  if (!event.dataTransfer.files.length) return;
  event.preventDefault();
  dragDepth = 0;
  delete upload.dataset.drag;
  chooseFile(event.dataTransfer.files[0]);
});

previous.addEventListener("click", () => recognize(page.page - 1));
next.addEventListener("click", () => recognize(page.page + 1));
lineDisplay.addEventListener("change", () => showPage(page));
zoom.addEventListener("change", () => {
  sheet.style.setProperty("--preview-width", `${zoom.value}%`);
  if (selected !== null) reveal(controls[selected][1], imageScroll);
});
copyButton.addEventListener("click", async () => {
  const index = selected;
  const text = index === null ? shownSegments.map((segment) => segment.text).join("\n") : shownSegments[index].text;
  try {
    await navigator.clipboard.writeText(text);
    selectionInfo.textContent = index === null ? "已复制本页文字" : `已复制第 ${index + 1} 条`;
  } catch {
    selectionInfo.textContent = "浏览器未能写入剪贴板";
  }
});
