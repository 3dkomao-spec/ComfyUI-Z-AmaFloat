// SPDX-License-Identifier: Apache-2.0
// ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const find = (node, name) => node.widgets?.find((w) => w.name === name);
const panels = new WeakMap();
const colors = ["#65E69C", "#76BFFF", "#FFB564"];

const shortLabels = new Map([
    ["unload_te", "TE VRAM+RAM"],
    ["unload_vae", "VAE VRAM+RAM"],
    ["free_vram_after_sampling", "Free VRAM"],
    ["cooperative_schedule", "Cooperative"],
    ["ram_cache_gb", "RAM GiB"],
    ["l1_slabs_max", "L1 max"],
    ["l2_slabs_max", "L2 max"],
]);

function allowNarrowLayout(node) {
    const compute = node.computeSize;
    const resize = node.onResize;
    const labels = node.widgets.filter(w => shortLabels.has(w.name))
        .map(w => [w, w.label, shortLabels.get(w.name)]);
    node.computeSize = function (...args) {
        const size = compute.apply(this, args);
        // LiteGraph uses this width as the drag limit. Keep its height calculation.
        size[0] = 200;
        return size;
    };
    node.onResize = function (size, ...args) {
        const result = resize?.call(this, size, ...args);
        for (const [widget, original, compact] of labels) {
            widget.label = size[0] < 280 ? compact : original;
        }
        return result;
    };
}

function attachStatus(node) {
    const row = document.createElement("div");
    row.style.cssText = "display:grid;grid-template-columns:repeat(3,minmax(0,1fr));column-gap:8px;padding:0 4px;box-sizing:border-box;align-items:center;text-align:center;background:#19212B;border-radius:5px;width:100%;height:24px;container-type:inline-size;pointer-events:none";
    row.title = "Current block counts (VRAM, RAM, disk) / 当前显存、内存、磁盘块数";
    const labels = colors.map((color, i) => {
        const label = document.createElement("span");
        label.style.cssText = "min-width:0;overflow:hidden;white-space:nowrap;font:600 clamp(9px,5.2cqw,13px) Arial,sans-serif;font-variant-numeric:tabular-nums;color:" + color;
        label.textContent = "L" + (i + 1) + " —";
        row.appendChild(label);
        return label;
    });
    const height = () => 24;
    const widget = node.addDOMWidget("l3_status", "l3_block_counts", row, {
        serialize: false, hideOnZoom: false, getValue: () => "", setValue: () => {},
        getMinHeight: height, getMaxHeight: height, getHeight: height,
    });
    widget.computeLayoutSize = () => ({ minHeight: 24, maxHeight: 24, minWidth: 0 });
    widget.serialize = false;
    panels.set(node, labels);
}

function resolveNode(id) {
    let graph = app.rootGraph ?? app.graph;
    let node;
    for (const key of String(id).split(":")) {
        node = graph?.getNodeById?.(key) ?? graph?.getNodeById?.(Number(key));
        if (!node) return;
        graph = node.subgraph;
    }
    return node;
}

api.addEventListener("z_amafloat_status", ({ detail: data }) => {
    const node = resolveNode(data.node_id);
    const labels = panels.get(node);
    if (!labels) return;
    [data.l1, data.l2, data.l3].forEach((value, i) => {
        const extra = i === 1 && (data.pending || data.parked)
            ? (data.pending ? " ↓" + data.pending : " P" + data.parked) : "";
        const text = "L" + (i + 1) + " " + value + "/" + data.total + extra;
        if (i === 1) labels[i].title = "已分配 " + value + "，填充中 " + (data.pending || 0) + "，停放 " + (data.parked || 0);
        if (labels[i].textContent !== text) labels[i].textContent = text;
    });
});

app.registerExtension({
    name: "ComfyUI-Z-L3-AmaFloat.ModelBlocks",
    beforeConfigureGraph(graph) {
        // dev15 serialized three file widgets first and a rebuild flag at 9.
        for (const node of graph.nodes ?? []) {
            const v = node.widgets_values;
            if (node.type !== "L3AmaFloat" || !Array.isArray(v)) continue;
            if (v.slice(0,3).every(x => typeof x === "string") &&
                typeof v[3] === "number" && typeof v[9] === "boolean") {
                node.widgets_values = [...v.slice(3,9), ...v.slice(10)];
            }
        }
    },
    nodeCreated(node) {
        if (node.comfyClass !== "L3AmaFloat") return;
        for (const [name, label] of [["peak_free_vram_gb", "总保底显存 (GiB)"], ["l1_slabs_max", "L1_slabs_max"], ["l2_slabs_max", "L2_slabs_max"],
            ["unload_te", "Release TE · VRAM + RAM"], ["unload_vae", "Release VAE · VRAM + RAM"]]) {
            const widget = find(node, name);
            if (widget) widget.label = label;
        }
        attachStatus(node);
        const initial = node.computeSize();
        allowNarrowLayout(node);
        node.setSize(initial);
    },
});
