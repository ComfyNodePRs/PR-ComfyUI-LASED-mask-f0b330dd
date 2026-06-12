// LASED Point Picker — frontend for the LasedPointPicker node.
//
// Renders the input image inside the node, lets the user click (or drag) to place a
// crosshair, and stores the choice in the `point` widget as normalised "fx,fy".
// The "refresh preview" button loads the background WITHOUT running the whole workflow:
//   1. if the image input traces back to a LoadImage / LoadImageMask, its file is shown
//      directly (instant, no execution);
//   2. otherwise a partial execution targeting just this node is queued (ComfyUI
//      >= 0.3.41), so only the upstream subgraph runs and the node's ui preview is used.
// Running the workflow normally also updates the preview (the node is an OUTPUT_NODE).

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_TYPE = "LasedPointPicker";

function viewURL(info) {
    const q = new URLSearchParams({
        filename: info.filename,
        subfolder: info.subfolder ?? "",
        type: info.type ?? "temp",
        t: String(Date.now()), // cache-buster
    });
    return api.apiURL(`/view?${q}`);
}

function getLink(graph, linkId) {
    return graph.links?.get?.(linkId) ?? graph.links?.[linkId];
}

// Follow the image input upstream (through reroutes); return a /view URL if it ends at a
// LoadImage-style node or at a node that already has executed preview images.
function traceUpstreamImage(node) {
    const graph = node.graph ?? app.graph;
    let linkId = node.inputs?.find((i) => i.name === "image")?.link;
    for (let depth = 0; linkId != null && depth < 16; depth++) {
        const link = getLink(graph, linkId);
        if (!link) return null;
        const src = graph.getNodeById(link.origin_id);
        if (!src) return null;
        if (src.type === "Reroute") {
            linkId = src.inputs?.[0]?.link;
            continue;
        }
        if (src.type === "LoadImage" || src.type === "LoadImageMask") {
            const w = src.widgets?.find((w) => w.name === "image");
            if (!w?.value) return null;
            let v = String(w.value);
            let type = "input";
            const ann = v.match(/^(.*?)\s*\[(input|output|temp)\]$/);
            if (ann) {
                v = ann[1];
                type = ann[2];
            }
            const slash = v.lastIndexOf("/");
            return viewURL({
                filename: slash >= 0 ? v.slice(slash + 1) : v,
                subfolder: slash >= 0 ? v.slice(0, slash) : "",
                type,
            });
        }
        // a previously executed upstream node with a stored preview
        if (src.images?.length) return viewURL(src.images[0]);
        return null;
    }
    return null;
}

// Queue only this node (partial execution); the preview arrives via onExecuted.
async function queueThisNode(node) {
    const p = await app.graphToPrompt();
    const res = await api.fetchApi("/prompt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            client_id: api.clientId,
            prompt: p.output,
            extra_data: { extra_pnginfo: { workflow: p.workflow } },
            partial_execution_targets: [String(node.id)],
        }),
    });
    if (res.status !== 200) {
        const err = await res.json().catch(() => null);
        throw new Error(err?.error?.message ?? `queue failed (${res.status})`);
    }
}

function setupPicker(node) {
    const pointWidget = node.widgets?.find((w) => w.name === "point");
    let aspect = 4 / 3;

    // ---- DOM ----------------------------------------------------------------------- //
    const container = document.createElement("div");
    container.style.cssText =
        "position:relative;width:100%;height:100%;min-height:120px;background:#181818;" +
        "border:1px solid #333;border-radius:4px;overflow:hidden;cursor:crosshair;";

    const img = document.createElement("img");
    img.style.cssText =
        "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;" +
        "pointer-events:none;user-select:none;";
    img.draggable = false;

    const hint = document.createElement("div");
    hint.style.cssText =
        "position:absolute;inset:0;display:flex;align-items:center;justify-content:center;" +
        "color:#888;font:12px sans-serif;text-align:center;padding:8px;pointer-events:none;";
    hint.textContent = "no preview — press ↻ refresh preview";

    const cross = document.createElement("div");
    cross.style.cssText = "position:absolute;width:0;height:0;pointer-events:none;display:none;";
    for (const css of [
        "position:absolute;left:-14px;top:-0.5px;width:28px;height:1px;background:#0ff;box-shadow:0 0 2px #000;",
        "position:absolute;left:-0.5px;top:-14px;width:1px;height:28px;background:#0ff;box-shadow:0 0 2px #000;",
        "position:absolute;left:-5px;top:-5px;width:10px;height:10px;border:1px solid #0ff;border-radius:50%;box-shadow:0 0 2px #000;",
    ]) {
        const d = document.createElement("div");
        d.style.cssText = css;
        cross.appendChild(d);
    }

    const label = document.createElement("div");
    label.style.cssText =
        "position:absolute;left:4px;bottom:2px;color:#0ff;font:11px monospace;" +
        "text-shadow:0 0 2px #000,0 0 2px #000;pointer-events:none;";

    container.append(img, hint, cross, label);

    // ---- geometry ------------------------------------------------------------------ //
    // displayed rect of the contain-fitted image, in container-local pixels
    function imageRect() {
        const cw = container.clientWidth, ch = container.clientHeight;
        const iw = img.naturalWidth, ih = img.naturalHeight;
        if (!iw || !ih || !cw || !ch) return null;
        const s = Math.min(cw / iw, ch / ih);
        const dw = iw * s, dh = ih * s;
        return { x: (cw - dw) / 2, y: (ch - dh) / 2, w: dw, h: dh, iw, ih };
    }

    function getNorm() {
        const m = String(pointWidget?.value ?? "").split(",");
        let fx = parseFloat(m[0]), fy = parseFloat(m[1]);
        if (!isFinite(fx) || !isFinite(fy)) return null;
        if (fx > 1 || fy > 1) { // pixel form -> normalise against the preview
            const r = imageRect();
            if (!r) return null;
            fx /= Math.max(r.iw - 1, 1);
            fy /= Math.max(r.ih - 1, 1);
        }
        return [Math.min(Math.max(fx, 0), 1), Math.min(Math.max(fy, 0), 1)];
    }

    function updateMarker() {
        const r = imageRect();
        const n = r && getNorm();
        if (!n) {
            cross.style.display = "none";
            label.textContent = "";
            return;
        }
        cross.style.display = "";
        cross.style.left = `${r.x + n[0] * r.w}px`;
        cross.style.top = `${r.y + n[1] * r.h}px`;
        const px = Math.round(n[0] * (r.iw - 1));
        const py = Math.round(n[1] * (r.ih - 1));
        label.textContent = `seed: ${px}, ${py}  (${r.iw}×${r.ih})`;
    }

    function setFromEvent(e) {
        const r = imageRect();
        if (!r) return;
        const b = container.getBoundingClientRect();
        // DOM widgets are CSS-scaled with canvas zoom; undo the scale
        const scale = b.width / container.clientWidth || 1;
        const lx = (e.clientX - b.left) / scale;
        const ly = (e.clientY - b.top) / scale;
        const fx = Math.min(Math.max((lx - r.x) / r.w, 0), 1);
        const fy = Math.min(Math.max((ly - r.y) / r.h, 0), 1);
        if (pointWidget) {
            pointWidget.value = `${fx.toFixed(4)},${fy.toFixed(4)}`;
            pointWidget.callback?.(pointWidget.value);
        }
        updateMarker();
        app.graph.setDirtyCanvas(true, false);
    }

    let dragging = false;
    container.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 || !img.src || !img.naturalWidth) return;
        dragging = true;
        try { container.setPointerCapture(e.pointerId); } catch (_) {}
        setFromEvent(e);
        e.preventDefault();
        e.stopPropagation();
    });
    container.addEventListener("pointermove", (e) => {
        if (!dragging) return;
        setFromEvent(e);
        e.preventDefault();
    });
    container.addEventListener("pointerup", (e) => {
        dragging = false;
        try { container.releasePointerCapture(e.pointerId); } catch (_) {}
    });
    new ResizeObserver(updateMarker).observe(container);

    // ---- background ------------------------------------------------------------------ //
    node.lasedSetBackground = (url) => {
        img.onload = () => {
            hint.style.display = "none";
            const iw = img.naturalWidth, ih = img.naturalHeight;
            if (iw && ih) {
                aspect = iw / ih;
                node.setSize([node.size[0], node.computeSize()[1]]);
            }
            updateMarker();
            app.graph.setDirtyCanvas(true, true);
        };
        img.onerror = () => {
            hint.textContent = "preview failed to load";
            hint.style.display = "";
        };
        img.src = url;
    };

    async function refreshPreview() {
        const direct = traceUpstreamImage(node);
        if (direct) {
            node.lasedSetBackground(direct);
            return;
        }
        hint.textContent = "running upstream nodes…";
        hint.style.display = "";
        try {
            await queueThisNode(node); // preview arrives via onExecuted
        } catch (err) {
            hint.textContent = `refresh failed: ${err?.message ?? err}`;
        }
    }

    // manual edits to the point widget move the crosshair too
    if (pointWidget) {
        const cb = pointWidget.callback;
        pointWidget.callback = function (...args) {
            const r = cb?.apply(this, args);
            updateMarker();
            return r;
        };
    }

    // ---- widgets ----------------------------------------------------------------------- //
    node.addWidget("button", "↻ refresh preview", null, refreshPreview, { serialize: false });
    const picker = node.addDOMWidget("picker", "LASED_POINT_PICKER", container, { serialize: false });
    picker.computeSize = function (width) {
        const w = width ?? node.size[0];
        return [w, Math.max(140, Math.round((node.size[0] || w) / aspect))];
    };
    node.setSize([Math.max(node.size[0], 280), node.computeSize()[1]]);
}

app.registerExtension({
    name: "LASED.PointPicker",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);
            setupPicker(this);
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            const info = message?.images?.[0];
            if (!info) return;
            this.properties.lased_preview = info;
            this.lasedSetBackground?.(viewURL(info));
            // suppress ComfyUI's default thumbnail rendering of ui images on this node
            const out = app.nodeOutputs?.[String(this.id)];
            if (out?.images) delete out.images;
            this.imgs = null;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            onConfigure?.apply(this, arguments);
            // restore the last preview after a page reload (temp files live until server restart)
            const info = this.properties?.lased_preview;
            if (info) this.lasedSetBackground?.(viewURL(info));
        };
    },
});
