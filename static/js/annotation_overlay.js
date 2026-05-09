/**
 * Annotation overlay: draw colored bounding boxes on a drawing image.
 * Each box = one extracted value located in the PDF by PyMuPDF search_for().
 */
(function (global) {
  const SECTION_META = {
    title_block:        { label: "Title Block",      color: "#3b82f6" },
    dimensions:         { label: "Dimensions",        color: "#22c55e" },
    gdt_pmi:            { label: "GD&T / PMI",        color: "#f97316" },
    bom:                { label: "BOM / Parts List",   color: "#a855f7" },
    notes:              { label: "Notes",              color: "#0ea5e9" },
    full_vs_crop:       { label: "Full vs Crop",       color: "#64748b" },
    output_reliability: { label: "Reliability",        color: "#94a3b8" },
  };

  function buildAnnotationViewer(containerId, imageUrl, annotations, opts) {
    opts = opts || {};
    const container = document.getElementById(containerId);
    if (!container) return;
    container.innerHTML = "";
    container.classList.add("annot-viewer");

    // Legend
    const legend = document.createElement("div");
    legend.className = "annot-legend";
    const usedSections = new Set((annotations || []).map(a => a.section));
    usedSections.forEach(function (sec) {
      const meta = SECTION_META[sec] || { label: sec, color: "#888" };
      const item = document.createElement("label");
      item.className = "annot-legend-item";
      item.innerHTML =
        '<input type="checkbox" data-section="' + sec + '" checked />' +
        '<span class="annot-legend-swatch" style="background:' + meta.color + '"></span>' +
        '<span>' + meta.label + '</span>';
      legend.appendChild(item);
    });
    container.appendChild(legend);

    // Canvas wrap
    const wrap = document.createElement("div");
    wrap.className = "annot-canvas-wrap";
    const img = new Image();
    img.crossOrigin = "anonymous";
    const canvas = document.createElement("canvas");
    canvas.className = "annot-canvas";
    wrap.appendChild(img);
    wrap.appendChild(canvas);
    container.appendChild(wrap);

    // Tooltip
    const tip = document.createElement("div");
    tip.className = "annot-tooltip";
    tip.hidden = true;
    wrap.appendChild(tip);

    let visibleSections = new Set(usedSections);

    function draw() {
      const cw = img.naturalWidth;
      const ch = img.naturalHeight;
      canvas.width = cw;
      canvas.height = ch;
      canvas.style.width = "100%";
      canvas.style.height = "auto";
      img.style.width = "100%";
      img.style.height = "auto";
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, cw, ch);
      (annotations || []).forEach(function (a) {
        if (!visibleSections.has(a.section)) return;
        const bb = a.bbox;
        if (!bb) return;
        const x = bb.x * cw;
        const y = bb.y * ch;
        const w = bb.w * cw;
        const h = bb.h * ch;
        const strokeColor = (a.color && a.color.stroke) || (SECTION_META[a.section] || {}).color || "#888";
        const fillColor = (a.color && a.color.fill) || strokeColor.replace(")", ",0.15)").replace("rgb(", "rgba(");
        ctx.fillStyle = fillColor;
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, w, h);
      });
    }

    img.onload = draw;
    img.src = imageUrl;

    // Toggle sections
    legend.addEventListener("change", function (e) {
      const cb = e.target;
      if (!cb.dataset.section) return;
      if (cb.checked) {
        visibleSections.add(cb.dataset.section);
      } else {
        visibleSections.delete(cb.dataset.section);
      }
      draw();
    });

    // Hover tooltip
    canvas.addEventListener("mousemove", function (e) {
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;
      const mx = (e.clientX - rect.left) * scaleX;
      const my = (e.clientY - rect.top) * scaleY;
      let found = null;
      for (let i = (annotations || []).length - 1; i >= 0; i--) {
        const a = annotations[i];
        if (!visibleSections.has(a.section)) continue;
        const bb = a.bbox;
        if (!bb) continue;
        const ax = bb.x * canvas.width;
        const ay = bb.y * canvas.height;
        const aw = bb.w * canvas.width;
        const ah = bb.h * canvas.height;
        if (mx >= ax && mx <= ax + aw && my >= ay && my <= ay + ah) {
          found = a;
          break;
        }
      }
      if (found) {
        const meta = SECTION_META[found.section] || { label: found.section };
        tip.innerHTML =
          '<strong style="color:' + ((found.color && found.color.stroke) || "#333") + '">' +
          meta.label + "</strong><br>" +
          '<span class="annot-tip-field">' + (found.field || "") + "</span><br>" +
          '<span class="annot-tip-value">"' + (found.value || "") + '"</span>';
        tip.style.left = (e.clientX - rect.left + 12) + "px";
        tip.style.top = (e.clientY - rect.top - 10) + "px";
        tip.hidden = false;
      } else {
        tip.hidden = true;
      }
    });

    canvas.addEventListener("mouseleave", function () {
      tip.hidden = true;
    });

    // Click: show in side panel (if opts.onClickAnnotation)
    canvas.addEventListener("click", function (e) {
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;
      const mx = (e.clientX - rect.left) * scaleX;
      const my = (e.clientY - rect.top) * scaleY;
      const clicked = [];
      (annotations || []).forEach(function (a) {
        if (!visibleSections.has(a.section)) return;
        const bb = a.bbox;
        if (!bb) return;
        const ax = bb.x * canvas.width;
        const ay = bb.y * canvas.height;
        const aw = bb.w * canvas.width;
        const ah = bb.h * canvas.height;
        if (mx >= ax && mx <= ax + aw && my >= ay && my <= ay + ah) {
          clicked.push(a);
        }
      });
      if (opts.onClickAnnotation && clicked.length) {
        opts.onClickAnnotation(clicked);
      }
    });

    return { redraw: draw };
  }

  function renderClickedAnnotations(panelId, items) {
    const panel = document.getElementById(panelId);
    if (!panel) return;
    panel.hidden = false;
    panel.innerHTML = "";
    if (!items || !items.length) {
      panel.innerHTML = '<p class="mono-sm">Click on a highlighted box to see details.</p>';
      return;
    }
    const ul = document.createElement("ul");
    ul.className = "annot-click-list";
    items.forEach(function (a) {
      const meta = SECTION_META[a.section] || { label: a.section, color: "#888" };
      const li = document.createElement("li");
      li.innerHTML =
        '<span class="annot-legend-swatch" style="background:' + meta.color + '"></span>' +
        '<span class="annot-click-section">' + meta.label + '</span>' +
        ' &rarr; <span class="annot-click-field">' + (a.field || "") + '</span>' +
        ' = <span class="annot-click-value">"' + (a.value || "") + '"</span>';
      ul.appendChild(li);
    });
    panel.appendChild(ul);
  }

  global.AnnotationOverlay = {
    SECTION_META: SECTION_META,
    buildAnnotationViewer: buildAnnotationViewer,
    renderClickedAnnotations: renderClickedAnnotations,
  };
})(typeof window !== "undefined" ? window : this);
