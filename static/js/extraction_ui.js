/**
 * Shared UI for extraction results: JSON vs Form, Controlled vs Basic (or crop/full) columns.
 */
(function (global) {
  function escapeHtml(s) {
    if (s === null || s === undefined) return "";
    const d = document.createElement("div");
    d.textContent = String(s);
    return d.innerHTML;
  }

  function getPromptSections(data) {
    if (!data || typeof data !== "object") return null;
    if (data.controlled_prompt && data.basic_prompt) {
      return [
        { key: "controlled", label: "Controlled prompt", block: data.controlled_prompt },
        { key: "basic", label: "Basic prompt", block: data.basic_prompt },
      ];
    }
    if (data.crop_result && data.full_page_result) {
      return [
        { key: "crop", label: "Crop (primary)", block: data.crop_result },
        { key: "full", label: "Full page (comparison)", block: data.full_page_result },
      ];
    }
    return null;
  }

  function formObjectToDl(obj, maxDepth, depth) {
    depth = depth || 0;
    maxDepth = maxDepth === undefined ? 8 : maxDepth;
    if (depth > maxDepth) {
      return "<pre class=\"eval-form-fallback\">" + escapeHtml(JSON.stringify(obj, null, 2)) + "</pre>";
    }
    if (obj === null || obj === undefined) {
      return "<span class=\"eval-form-null\">null</span>";
    }
    if (typeof obj !== "object") {
      return "<span class=\"eval-form-scalar\">" + escapeHtml(String(obj)) + "</span>";
    }
    if (Array.isArray(obj)) {
      if (obj.length === 0) return "<span class=\"eval-form-null\">[]</span>";
      let html = "<ol class=\"eval-form-array\">";
      obj.forEach(function (item, i) {
        html += "<li>" + formObjectToDl(item, maxDepth, depth + 1) + "</li>";
      });
      html += "</ol>";
      return html;
    }
    let html = "<dl class=\"eval-form-dl\">";
    const keys = Object.keys(obj);
    keys.forEach(function (k) {
      if (k === "raw_response" && typeof obj[k] === "string" && obj[k].length > 2000) {
        html +=
          "<dt>" +
          escapeHtml(k) +
          "</dt><dd><details><summary>Raw response (" +
          obj[k].length +
          " chars)</summary><pre class=\"eval-json-block eval-json-tiny\">" +
          escapeHtml(obj[k].slice(0, 12000)) +
          (obj[k].length > 12000 ? "\n…" : "") +
          "</pre></details></dd>";
        return;
      }
      html += "<dt>" + escapeHtml(k) + "</dt><dd>" + formObjectToDl(obj[k], maxDepth, depth + 1) + "</dd>";
    });
    html += "</dl>";
    return html;
  }

  function blockToFormDom(block) {
    if (!block || typeof block !== "object") {
      return formObjectToDl({ value: block });
    }
    const parsed = block.parsed !== undefined ? block.parsed : block;
    const meta = {};
    if (block.json_valid !== undefined) meta.json_valid = block.json_valid;
    if (block.mode) meta.mode = block.mode;
    const body = parsed !== undefined && parsed !== null ? parsed : block;
    const wrap = document.createElement("div");
    wrap.className = "eval-form-wrap";
    if (Object.keys(meta).length) {
      const m = document.createElement("div");
      m.className = "eval-form-meta";
      m.innerHTML = formObjectToDl(meta, 2, 0);
      wrap.appendChild(m);
    }
    const main = document.createElement("div");
    main.className = "eval-form-fields";
    main.innerHTML = formObjectToDl(body, 8, 0);
    wrap.appendChild(main);
    return wrap;
  }

  function renderBlockJson(block) {
    const pre = document.createElement("pre");
    pre.className = "eval-json-block";
    try {
      pre.textContent = JSON.stringify(block, null, 2);
    } catch (e) {
      pre.textContent = String(block);
    }
    return pre;
  }

  function renderTaskData(data, viewMode) {
    const root = document.createElement("div");
    root.className = "eval-task-body-inner";

    const sections = getPromptSections(data);
    if (sections) {
      const grid = document.createElement("div");
      grid.className = "eval-prompt-split";
      sections.forEach(function (sec) {
        const col = document.createElement("div");
        col.className = "eval-prompt-col";
        const lab = document.createElement("div");
        lab.className = "eval-prompt-label";
        lab.textContent = sec.label;
        col.appendChild(lab);
        if (viewMode === "form") {
          col.appendChild(blockToFormDom(sec.block));
        } else {
          col.appendChild(renderBlockJson(sec.block));
        }
        grid.appendChild(col);
      });
      root.appendChild(grid);
      return root;
    }

    // Prefer showing the extracted parsed payload only (controlled prompt),
    // instead of the full envelope dict. This keeps the UI focused.
    if (data && typeof data === "object" && data.controlled_prompt && typeof data.controlled_prompt === "object") {
      const block = data.controlled_prompt;
      if (viewMode === "form") {
        root.appendChild(blockToFormDom(block));
      } else {
        root.appendChild(renderBlockJson(block));
      }
      return root;
    }

    if (viewMode === "form") {
      root.appendChild(blockToFormDom(data));
    } else {
      const pre = document.createElement("pre");
      pre.className = "eval-json-block";
      try {
        pre.textContent = JSON.stringify(data, null, 2);
      } catch (e) {
        pre.textContent = String(data);
      }
      root.appendChild(pre);
    }
    return root;
  }

  function buildTaskPanel(ev, taskLabels, viewMode, opts) {
    opts = opts || {};
    const tk = ev.task_key || "";
    const wrap = document.createElement("div");
    wrap.className = "eval-task-panel";
    wrap.dataset.panelKey = (ev.model_label || "") + "|" + (ev.task_file || tk);

    const h = document.createElement("button");
    h.type = "button";
    h.className = "eval-task-head eval-task-toggle";

    const arrow = document.createElement("span");
    arrow.className = "eval-task-arrow";
    arrow.textContent = "▸";
    h.appendChild(arrow);

    const title = document.createElement("span");
    title.className = "eval-task-title";
    title.textContent = (ev.model_label || "") + " — " + (taskLabels[tk] || tk);
    h.appendChild(title);

    wrap.appendChild(h);

    const body = document.createElement("div");
    body.className = "eval-task-body";
    body.hidden = true; // dropdown default: closed

    const twoCol = document.createElement("div");
    twoCol.className = "eval-task-two-col";

    const left = document.createElement("div");
    left.className = "eval-task-left";

    const right = document.createElement("div");
    right.className = "eval-task-right";

    // Left: annotated image for this task section (if available)
    const imagesBySection = opts.imagesBySection || {};
    const sectionKey = (function () {
      // UI section keys (must match annotation_overlay.js + bridge conversion)
      if (tk === "gdt") return "gdt_pmi";
      return tk;
    })();
    const imgUrl = imagesBySection[sectionKey] || null;
    if (imgUrl) {
      const a = document.createElement("a");
      a.href = imgUrl;
      a.target = "_blank";
      a.rel = "noopener";
      const img = document.createElement("img");
      img.className = "eval-task-annot-img";
      img.src = imgUrl;
      img.alt = "Annotated: " + sectionKey;
      a.appendChild(img);
      left.appendChild(a);
    } else {
      const ph = document.createElement("div");
      ph.className = "eval-task-annot-placeholder mono-sm";
      ph.textContent = "Annotated image not available yet.";
      left.appendChild(ph);
    }

    // Right: extracted output
    right.appendChild(renderTaskData(ev.data, viewMode));

    twoCol.appendChild(left);
    twoCol.appendChild(right);
    body.appendChild(twoCol);
    wrap.appendChild(body);

    function setOpen(isOpen) {
      body.hidden = !isOpen;
      wrap.classList.toggle("is-open", isOpen);
      arrow.textContent = isOpen ? "▾" : "▸";
    }

    h.addEventListener("click", function () {
      setOpen(body.hidden);
    });

    // Default closed. Allow caller to open specific panels.
    if (opts.defaultOpen === true) {
      setOpen(true);
    }
    return wrap;
  }

  function renderMerged(merged, viewMode) {
    const root = document.createElement("div");
    root.className = "eval-merged-inner";
    if (viewMode === "form") {
      const div = document.createElement("div");
      div.className = "eval-form-fields eval-merged-form";
      div.innerHTML = formObjectToDl(merged, 10, 0);
      root.appendChild(div);
    } else {
      const pre = document.createElement("pre");
      pre.className = "eval-json-block eval-merged-json";
      pre.textContent = JSON.stringify(merged, null, 2);
      root.appendChild(pre);
    }
    return root;
  }

  /**
   * Split task payload into controlled vs basic (same rules as the UI).
   * Returns explicit keys for export.
   */
  function splitPromptForExport(data) {
    if (!data || typeof data !== "object") {
      return {
        prompt_layout: "empty",
        controlled_prompt: null,
        basic_prompt: null,
        single_block: null,
      };
    }
    if (data.controlled_prompt && data.basic_prompt) {
      return {
        prompt_layout: "controlled_basic",
        controlled_prompt: data.controlled_prompt,
        basic_prompt: data.basic_prompt,
        single_block: null,
      };
    }
    if (data.crop_result && data.full_page_result) {
      return {
        prompt_layout: "crop_full",
        controlled_prompt: data.crop_result,
        basic_prompt: data.full_page_result,
        single_block: null,
        note:
          "Title block: controlled_prompt is the crop (primary); basic_prompt is full-page comparison.",
      };
    }
    return {
      prompt_layout: "single",
      controlled_prompt: null,
      basic_prompt: null,
      single_block: data,
    };
  }

  /**
   * Build structured export: section by section, controlled + basic per section when applicable.
   */
  function buildStructuredExport(snap, taskLabels, sessionMeta) {
    const sections = [];
    (snap.events || []).forEach(function (ev) {
      if (ev.type !== "task") return;
      const split = splitPromptForExport(ev.data);
      const row = {
        section_key: ev.task_key,
        section_label: taskLabels[ev.task_key] || ev.task_key,
        model_key: ev.model_key,
        model_label: ev.model_label,
        task_file: ev.task_file,
        prompt_layout: split.prompt_layout,
        controlled_prompt: split.controlled_prompt,
        basic_prompt: split.basic_prompt,
      };
      if (split.note) row.layout_note = split.note;
      if (split.single_block !== null && split.single_block !== undefined) {
        row.full_payload = split.single_block;
      }
      sections.push(row);
    });
    return {
      export_version: 1,
      format: "structured_sections",
      exported_at: new Date().toISOString(),
      session: {
        id: sessionMeta.id,
        name: sessionMeta.name,
        status: sessionMeta.status || null,
        dpi: snap.dpi,
      },
      section_analysis_table: snap.table || null,
      merged_json: snap.merged_json || null,
      extraction_error: snap.error || null,
      sections: sections,
    };
  }

  function downloadJsonFile(obj, filename) {
    const blob = new Blob([JSON.stringify(obj, null, 2)], {
      type: "application/json;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.rel = "noopener";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function exportStructuredSnapshot(snap, taskLabels, sessionMeta) {
    const structured = buildStructuredExport(snap, taskLabels, sessionMeta);
    const safe = String(sessionMeta.name || "session")
      .replace(/[^\w\-]+/g, "_")
      .slice(0, 80);
    const filename =
      "session_" + sessionMeta.id + "_" + safe + "_extraction.json";
    downloadJsonFile(structured, filename);
  }

  async function exportSessionFromApi(sessionId, taskLabels) {
    const res = await fetch("/api/sessions/" + sessionId + "/extraction-snapshot");
    if (res.status === 404) {
      throw new Error("No saved extraction for this session.");
    }
    if (!res.ok) {
      const err = await res.json().catch(function () {
        return {};
      });
      throw new Error(err.error || "Export failed");
    }
    const payload = await res.json();
    exportStructuredSnapshot(payload.snapshot, taskLabels, {
      id: payload.session_id,
      name: payload.session_name,
      status: payload.session_status,
    });
  }

  global.ExtractionUI = {
    escapeHtml: escapeHtml,
    getPromptSections: getPromptSections,
    buildTaskPanel: buildTaskPanel,
    renderMerged: renderMerged,
    renderTaskData: renderTaskData,
    splitPromptForExport: splitPromptForExport,
    buildStructuredExport: buildStructuredExport,
    downloadJsonFile: downloadJsonFile,
    exportStructuredSnapshot: exportStructuredSnapshot,
    exportSessionFromApi: exportSessionFromApi,
  };
})(typeof window !== "undefined" ? window : this);
