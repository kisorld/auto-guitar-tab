"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

function feedback(element, message = "") {
  element.textContent = message;
  element.hidden = !message;
}

let noticeTimer;
function notify(message) {
  const notice = $("#notice");
  feedback(notice, message);
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => feedback(notice), 4500);
}

async function request(url, options = {}, asFile = false) {
  let response;
  try {
    response = await fetch(url, { signal: AbortSignal.timeout(15000), ...options });
  } catch {
    throw new Error("连接中断，请确认本地服务正在运行。");
  }
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const error = new Error(typeof data.detail === "string" ? data.detail : "操作失败，请稍后重试。");
    error.status = response.status;
    throw error;
  }
  if (asFile) return response.blob();
  if (response.status !== 204) return response.json();
}

function setupUpload(form) {
  const picker = $("#audio-file");
  const drop = $("#dropzone");
  const audio = $("#preview-audio");
  const start = $("#start");
  const sample = $("#load-sample");
  const preview = $("#preview");
  const skip = $("#skip");
  const maxMb = Number(form.dataset.maxMb);
  const maxSeconds = Number(form.dataset.maxSeconds);
  const fileError = $("#file-error");
  const submitError = $("#submit-error");
  let selected;
  let previousOptions;
  let objectUrl;
  let sampleRequest;
  let busy = false;

  function updateMode() {
    const mode = form.elements.prefer_mode.value;
    $("#mode-description").textContent = ({
      auto: skip.checked ? "跳过分离时，智能识别将按纯吉他独奏处理。" : "根据人声和吉他占比，自动选择合适的谱型。",
      lead: "按原曲伴奏律动编配和弦、呼吸分解与副歌扫弦，支持导唱同播。",
      guitar: "有人声歌曲编配主旋律+伴奏双声部指弹谱；纯吉他录音还原原版指法。",
    })[mode];
  }

  function updateFile() {
    const duration = audio.duration;
    const hasDuration = Number.isFinite(duration);
    const tooLong = hasDuration && duration > maxSeconds && !preview.checked;
    if (selected) {
      const time = hasDuration ? Math.floor(duration / 60) + ":" + String(Math.floor(duration % 60)).padStart(2, "0") : "";
      $("#file-size").textContent = [(selected.size / 1048576).toFixed(2) + " MB", time].filter(Boolean).join(" · ");
      feedback(fileError, tooLong ? "时长超过 " + maxSeconds + " 秒，请开启快速预览或更换文件。" : "");
    }
    start.disabled = busy || Boolean(sampleRequest) || Boolean(selected && tooLong);
    sample.disabled = busy || Boolean(sampleRequest);
    $("#start span").textContent = busy ? "正在上传音频…" : sampleRequest ? "正在载入示例音频…" : "开始生成吉他谱";
  }

  function resetFile() {
    sampleRequest?.abort();
    sampleRequest = undefined;
    if (previousOptions) {
      skip.checked = previousOptions.skip;
      form.elements.prefer_mode.value = previousOptions.mode;
      previousOptions = undefined;
      updateMode();
    }
    selected = null;
    picker.value = "";
    audio.pause();
    audio.removeAttribute("src");
    audio.load();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = undefined;
    drop.hidden = false;
    $("#selected-file").hidden = true;
    feedback(fileError);
    feedback(submitError);
    updateFile();
  }

  function choose(files) {
    if (busy || !files.length) return;
    const file = files[0];
    const count = files.length;
    resetFile();
    if (count !== 1) return feedback(fileError, "每次请选择一个音频文件。");
    if (!/\.(mp3|wav|flac|m4a)$/i.test(file.name)) return feedback(fileError, "请选择 MP3、WAV、FLAC 或 M4A 音频。");
    if (!file.size) return feedback(fileError, "这个文件是空的，请换一个。");
    if (file.size > maxMb * 1048576) return feedback(fileError, "音频不能超过 " + maxMb + " MB。");
    selected = file;
    $("#file-name").textContent = file.name;
    objectUrl = URL.createObjectURL(file);
    audio.src = objectUrl;
    drop.hidden = true;
    $("#selected-file").hidden = false;
    updateFile();
  }

  form.addEventListener("change", () => { updateMode(); updateFile(); });
  audio.addEventListener("loadedmetadata", updateFile);
  picker.addEventListener("change", () => choose(picker.files));
  $("#clear").onclick = () => { resetFile(); drop.focus(); };
  drop.onclick = $("#replace").onclick = () => picker.click();
  for (const name of ["dragover", "dragenter"]) {
    drop.addEventListener(name, event => {
      event.preventDefault();
      drop.classList.add("dragging");
    });
  }
  drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
  drop.addEventListener("drop", event => {
    event.preventDefault();
    drop.classList.remove("dragging");
    choose(event.dataTransfer.files);
  });
  document.addEventListener("dragover", event => event.preventDefault());
  document.addEventListener("drop", event => event.preventDefault());
  sample.onclick = async () => {
    if (busy || sampleRequest) return;
    const loading = new AbortController();
    sampleRequest = loading;
    const timer = setTimeout(() => loading.abort(), 15000);
    feedback(fileError);
    feedback(submitError);
    updateFile();
    try {
      const response = await fetch("/api/example-audio", { signal: loading.signal });
      if (!response.ok) throw new Error();
      const blob = await response.blob();
      if (sampleRequest !== loading) return;
      sampleRequest = undefined;
      choose([new File([blob], "山间晨光 · 示例录音.wav", { type: "audio/wav" })]);
      if (!selected) return;
      previousOptions = { skip: skip.checked, mode: form.elements.prefer_mode.value };
      form.elements.prefer_mode.value = "auto";
      skip.checked = true;
      updateMode();
    } catch {
      if (sampleRequest === loading) feedback(submitError, "示例音频加载失败，请稍后重试。");
    } finally {
      clearTimeout(timer);
      if (sampleRequest === loading) sampleRequest = undefined;
      updateFile();
    }
  };

  function sending(value) {
    busy = value;
    for (const control of $$("button,input,fieldset", form)) control.disabled = value;
    form.setAttribute("aria-busy", String(value));
    updateFile();
  }

  form.onsubmit = async event => {
    event.preventDefault();
    if (busy || sampleRequest) return;
    if (!selected) {
      feedback(fileError, "请先选择音频，或试用示例音频。");
      drop.focus();
      return;
    }
    feedback(submitError);
    audio.pause();
    const body = new FormData(form);
    body.set("file", selected);
    sending(true);
    try {
      const result = await request("/api/jobs", { method: "POST", body, signal: AbortSignal.timeout(120000) });
      location.assign("/jobs/" + result.job_id);
    } catch (error) {
      feedback(submitError, error.message);
      sending(false);
    }
  };
  window.addEventListener("pageshow", event => {
    if (event.persisted) { sending(false); updateMode(); }
  });
  updateMode();
}

function watchProgress(panel) {
  const url = "/api/jobs/" + panel.dataset.id;
  const alert = $("#progress-error");
  const action = $("[data-action]", panel);
  let failures = 0;
  let timer;
  let polling = false;
  let stopped = false;
  async function poll() {
    if (polling || stopped) return;
    polling = true;
    try {
      const job = await request(url + "?compact=true");
      if (["done", "error", "cancelled"].includes(job.status)) {
        stopped = true;
        location.replace(location.href);
        return;
      }
      failures = 0;
      feedback(alert);
      $("#step").textContent = job.message;
      $("#percent").textContent = job.progress + "%";
      $("#bar").value = job.progress;
      if (job.status === "cancelling") action.disabled = true;
    } catch (error) {
      if (error.status === 404) {
        stopped = true;
        location.replace(location.href);
        return;
      }
      failures += 1;
      feedback(alert, error.message + " 正在自动重连…");
    } finally {
      polling = false;
      if (!stopped) timer = setTimeout(poll, document.hidden ? 6000 : Math.min(12000, 1300 * 2 ** failures));
    }
  }
  action.onclick = async () => {
    action.disabled = true;
    try {
      await request(url + "/" + action.dataset.action, { method: "POST" });
      if (action.dataset.action === "retry") location.reload();
      else { clearTimeout(timer); poll(); }
    } catch (error) {
      action.disabled = false;
      feedback(alert, error.message);
    }
  };
  if (action.dataset.action === "cancel") {
    timer = setTimeout(poll, 700);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) { clearTimeout(timer); poll(); }
    });
  }
}

function setupLibrary() {
  const save = $("#save-recovery");
  const restore = $("#restore-library");
  const file = $("#recovery-file");
  const error = $("#recovery-error");
  if (save) save.onclick = async () => {
    save.disabled = true;
    feedback(error);
    try {
      const blob = await request("/api/library/recovery", { method: "POST" }, true);
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = "弦谱-本机恢复文件-" + Date.now() + ".txt";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      notify("请妥善保管新恢复文件，之前的文件已失效。");
    } catch (reason) { feedback(error, reason.message); }
    finally { save.disabled = false; }
  };
  if (restore) {
    restore.onclick = () => file.click();
    file.onchange = async () => {
      const selected = file.files[0];
      if (!selected) return;
      file.value = "";
      feedback(error);
      restore.disabled = true;
      try {
        if (selected.size > 128 || !/^AGT1-[A-Za-z0-9_-]{43}$/.test((await selected.text()).trim())) {
          throw new Error("请选择弦谱生成的恢复文件。");
        }
        await request("/api/library/restore", { method: "POST", body: selected });
        location.replace("/library");
      } catch (reason) {
        feedback(error, reason.message);
        restore.disabled = false;
      }
    };
  }
  for (const time of $$("time[datetime]")) {
    const date = new Date(time.dateTime);
    const pad = number => String(number).padStart(2, "0");
    time.textContent = [date.getFullYear(), pad(date.getMonth() + 1), pad(date.getDate())].join("-");
    time.title = date.toLocaleString("zh-CN");
  }
  $$("[data-favorite]").forEach(button => {
    button.onclick = async () => {
      button.disabled = true;
      const favorite = button.getAttribute("aria-pressed") !== "true";
      try {
        await request("/api/jobs/" + button.dataset.favorite, {
          method: "PATCH", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ favorite }),
        });
        button.setAttribute("aria-pressed", String(favorite));
        button.title = favorite ? "取消收藏" : "收藏";
        const title = button.closest(".job-row")?.querySelector(".card-text strong")?.textContent;
        button.setAttribute("aria-label", button.title + (title ? "《" + title + "》" : ""));
        notify(favorite ? "已加入收藏" : "已取消收藏");
        if (!favorite && new URLSearchParams(location.search).get("state") === "favorite") location.reload();
      } catch (error) { notify(error.message); }
      finally { button.disabled = false; }
    };
  });
  const dialog = $("#confirm-dialog");
  $$("[data-delete]").forEach(button => {
    button.onclick = () => {
      $("#confirm-name").textContent = button.dataset.title;
      dialog.returnValue = "cancel";
      dialog.onclose = async () => {
        if (dialog.returnValue !== "confirm") return;
        button.disabled = true;
        try {
          await request("/api/jobs/" + button.dataset.delete, { method: "DELETE" });
          const url = new URL(location.href);
          const page = Number(url.searchParams.get("p"));
          if ($$(".job-row").length === 1 && page > 1) url.searchParams.set("p", String(page - 1));
          location.replace(url.href);
        } catch (error) { notify(error.message); button.disabled = false; }
      };
      dialog.showModal();
    };
  });
  const rows = $$(".job-row").filter(row => ["running", "queued", "cancelling"].includes(row.dataset.state));
  if (rows.length) {
    const refresh = async () => {
      if (!document.hidden && !dialog.open) {
        for (const row of rows) {
          if (["done", "error", "cancelled"].includes(row.dataset.state)) continue;
          try {
            const job = await request("/api/jobs/" + row.dataset.job + "?compact=true");
            if (["done", "error", "cancelled"].includes(job.status)) {
              const search = $("#filters input[type=search]");
              if (dialog.open || $("#create-form") || search?.matches(":focus") || search?.value !== search?.defaultValue) {
                $(".status", row).textContent = ({done: "已完成", error: "失败", cancelled: "已取消"})[job.status];
                row.dataset.state = job.status;
                $(".status", row).className = "status " + job.status;
                continue;
              }
              location.reload();
              return;
            }
            if (job.status === "running") $(".status", row).textContent = "处理中 " + job.progress + "%";
          } catch (error) {
            if (error.status === 404) {
              row.dataset.state = "deleted";
              row.remove();
            }
          }
        }
      }
      if (rows.some(row => ["running", "queued", "cancelling"].includes(row.dataset.state))) setTimeout(refresh, 5000);
    };
    setTimeout(refresh, 4000);
  }
}

if ($("#create-form")) setupUpload($("#create-form"));
if ($("#progress")) watchProgress($("#progress"));
setupLibrary();
window.addEventListener("pageshow", event => {
  if (event.persisted && ($("#progress") || $("#filters"))) location.reload();
});
