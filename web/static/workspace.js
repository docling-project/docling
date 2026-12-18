const byId = (id) => document.getElementById(id);
const input = byId("file");
const dropzone = byId("dropzone");
const form = byId("convert-form");
const convertButton = byId("convert");
const pickButton = byId("pick-file");
const removeButton = byId("remove-file");
const stopButton = byId("stop-waiting");
const resumeButton = byId("resume-waiting");
const formatButtons = document.querySelectorAll("[data-format]");
const ocr = byId("ocr");
const forceOcr = byId("force-ocr");
const pageRange = byId("page-range");
const previewLimit = 120_000;
const terminalStatuses = new Set(["success", "partial_success", "failure", "skipped"]);

let file = null;
let taskId = null;
let startedAt = 0;
let controller = null;
let output = null;
let format = "md";
let partial = false;
let busy = false;
let ready = false;

function setControls() {
  const pending = busy || taskId !== null;
  convertButton.disabled = !file || pending || !ready;
  pickButton.disabled = pending;
  removeButton.disabled = pending;
  ocr.disabled = pending;
  forceOcr.disabled = pending || !ocr.checked;
  byId("tables").disabled = pending;
  pageRange.disabled = pending || !file?.name.toLowerCase().endsWith(".pdf");
}

function showInputError(message = "") {
  const error = byId("input-error");
  error.textContent = message;
  error.hidden = !message;
}

function showPanel(panel, label, status) {
  byId("result-empty").hidden = panel !== "empty";
  byId("task").hidden = panel !== "task";
  byId("result").hidden = panel !== "result";
  const badge = byId("result-status");
  badge.textContent = label;
  badge.dataset.state = status;
}

function selectFile(selected) {
  file = selected;
  output = null;
  pageRange.value = "";
  byId("selection").hidden = !file;
  byId("file-name").textContent = file?.name ?? "";
  byId("file-size").textContent = file ? new Intl.NumberFormat("zh-CN", {
    style: "unit", unit: file.size < 1_000_000 ? "kilobyte" : "megabyte", maximumFractionDigits: 1,
  }).format(file.size / (file.size < 1_000_000 ? 1_000 : 1_000_000)) : "";
  byId("empty-title").textContent = "转换结果将在这里显示";
  byId("empty-hint").textContent = "可以预览和下载 Markdown 或 JSON。";
  showPanel("empty", file ? "等待转换" : "等待上传", "idle");
  showInputError();
  setControls();
}

pickButton.addEventListener("click", () => input.click());
input.addEventListener("change", () => {
  if (input.files.length > 0) selectFile(input.files[0]);
  input.value = "";
});
removeButton.addEventListener("click", () => {
  selectFile(null);
  pickButton.focus();
});
ocr.addEventListener("change", () => {
  if (!ocr.checked) forceOcr.checked = false;
  setControls();
});
dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!pickButton.disabled) dropzone.dataset.drag = "true";
});
dropzone.addEventListener("dragleave", () => { delete dropzone.dataset.drag; });
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  delete dropzone.dataset.drag;
  if (pickButton.disabled) return;
  const files = event.dataTransfer.files;
  if (files.length === 1) selectFile(files[0]);
  if (files.length > 1) showInputError("请一次上传一份文档。");
});

async function requestJson(path, options = {}) {
  const response = await fetch(path, options);
  if (response.ok) return response.json();
  const problem = await response.json().catch(() => null);
  const detail = problem?.detail;
  const message = Array.isArray(detail) ? detail.map((item) => item.msg).join("；") : detail;
  throw new Error(typeof message === "string" ? message : `请求失败（HTTP ${response.status}）`);
}

async function checkService() {
  try {
    await requestJson("/ready", { signal: AbortSignal.timeout(5000) });
    ready = true;
  } catch {
    ready = false;
  }
  const status = byId("service");
  status.dataset.state = ready ? "ready" : "offline";
  const label = ready ? "本地服务已连接" : "本地服务暂不可用";
  if (status.textContent !== label) status.textContent = label;
  setControls();
}

function updateElapsed() {
  if (controller === null) return;
  const seconds = Math.floor((Date.now() - startedAt) / 1000);
  byId("elapsed").textContent = [Math.floor(seconds / 60), seconds % 60]
    .map((part) => String(part).padStart(2, "0")).join(":");
}

function taskFeedback(title, detail) {
  const status = byId("task-status");
  if (status.textContent !== title) status.textContent = title;
  byId("task-detail").textContent = detail;
}

function showTaskStatus(status) {
  const meta = status.task_meta;
  const position = status.task_position;
  const queued = status.task_status === "pending";
  const detail = meta?.num_docs > 0
    ? `已处理 ${meta.num_processed} / ${meta.num_docs} 份文档`
    : "服务完成转换后会显示结果。";
  taskFeedback(queued ? "正在排队" : "正在转换", queued && position > 0 ? `队列位置 ${position}` : detail);
}

function readPageRange() {
  const value = pageRange.disabled ? "" : pageRange.value.trim();
  if (!value) return null;
  const match = /^(\d+)\s*-\s*(\d+)$/.exec(value);
  const numbers = match?.slice(1).map(Number);
  if (!numbers || !numbers.every(Number.isSafeInteger) || numbers[0] < 1 || numbers[1] < numbers[0]) {
    throw new Error("请输入有效的页码范围，例如 1-5。");
  }
  return numbers;
}

function showFormat(nextFormat) {
  format = nextFormat;
  for (const button of formatButtons) button.setAttribute("aria-pressed", String(button.dataset.format === format));
  const content = resultContent();
  const preview = byId("preview");
  preview.textContent = content.slice(0, previewLimit);
  preview.scrollTop = 0;
  const note = byId("result-note");
  note.textContent = [partial ? "部分内容未能转换。" : "", content.length > previewLimit ? "预览已截取，下载可查看完整内容。" : "", !content ? "当前格式没有可预览的内容。" : ""].filter(Boolean).join(" ");
  note.hidden = !note.textContent;
  byId("download").disabled = !content;
}

function resultContent() {
  if (!output) return "";
  return format === "md" ? output.md_content ?? "" : output.json_content == null ? "" : JSON.stringify(output.json_content, null, 2);
}

async function followTask(status, signal) {
  while (!terminalStatuses.has(status.task_status)) {
    showTaskStatus(status);
    await new Promise((resolve) => setTimeout(resolve, 1000));
    signal.throwIfAborted();
    status = await requestJson(`/v1/status/poll/${encodeURIComponent(taskId)}`, { signal });
  }
  if (["failure", "skipped"].includes(status.task_status)) {
    throw new Error(status.failure?.message || status.error_message || "文档转换失败，请检查文件后重试。");
  }
  taskFeedback("正在读取结果", "正在获取 Markdown 和 JSON。");
  const result = await requestJson(`/v1/result/${encodeURIComponent(taskId)}`, { signal });
  if (!result.document) throw new Error("服务没有返回文档结果。");
  output = result.document;
  partial = status.task_status === "partial_success" || result.status === "partial_success";
  showFormat(output.md_content ? "md" : "json");
  showPanel("result", partial ? "部分完成" : "已完成", "done");
}

async function runTask(data = null) {
  busy = true;
  controller = new AbortController();
  const { signal } = controller;
  setControls();
  byId("task-indicator").hidden = false;
  stopButton.hidden = false;
  stopButton.disabled = taskId === null;
  resumeButton.hidden = true;
  showPanel("task", "进行中", "running");
  updateElapsed();
  try {
    let status;
    if (data) {
      taskFeedback("正在提交任务", "正在上传文档。");
      status = await requestJson("/v1/convert/file/async", { method: "POST", body: data, signal });
      if (!status.task_id) throw new Error("服务没有返回任务编号。");
      taskId = status.task_id;
      stopButton.disabled = false;
    } else {
      status = await requestJson(`/v1/status/poll/${encodeURIComponent(taskId)}`, { signal });
    }
    await followTask(status, signal);
    taskId = null;
  } catch (error) {
    if (signal.aborted && taskId !== null) {
      showPanel("task", "暂停查看", "idle");
      taskFeedback("已停止等待", "后台任务可能仍在运行，可继续查看进度。");
      byId("task-indicator").hidden = true;
      stopButton.hidden = true;
      resumeButton.hidden = false;
      resumeButton.focus();
    } else {
      taskId = null;
      byId("empty-title").textContent = "未能获取转换结果";
      byId("empty-hint").textContent = error.message;
      showPanel("empty", "转换未完成", "error");
      showInputError(error.message);
    }
  } finally {
    controller = null;
    busy = false;
    setControls();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!file || convertButton.disabled) return;
  showInputError();
  let range;
  try {
    range = readPageRange();
  } catch (error) {
    showInputError(error.message);
    pageRange.focus();
    return;
  }
  const data = new FormData();
  data.append("files", file);
  data.append("target_type", "inbody");
  data.append("to_formats", "md");
  data.append("to_formats", "json");
  data.append("image_export_mode", "placeholder");
  data.append("do_ocr", ocr.checked);
  data.append("do_table_structure", byId("tables").checked);
  data.append("force_ocr", ocr.checked && forceOcr.checked);
  if (range !== null) {
    for (const page of range) data.append("page_range", String(page));
  }
  startedAt = Date.now();
  void runTask(data);
});

stopButton.addEventListener("click", () => controller?.abort());
resumeButton.addEventListener("click", () => {
  if (taskId !== null && !busy) void runTask();
});
for (const button of formatButtons) button.addEventListener("click", () => showFormat(button.dataset.format));
byId("download").addEventListener("click", () => {
  const content = resultContent();
  if (!content) return;
  const type = format === "md" ? "text/markdown;charset=utf-8" : "application/json";
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `${file.name.replace(/\.[^.]+$/, "")}.${format}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

setControls();
void checkService();
setInterval(checkService, 15_000);
setInterval(updateElapsed, 1000);
