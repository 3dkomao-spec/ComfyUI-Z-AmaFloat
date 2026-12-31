// SPDX-License-Identifier: Apache-2.0
// ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const find = (node, name) => node.widgets?.find((w) => w.name === name);
const panels = new WeakMap();
const colors = ["#65E69C", "#76BFFF", "#FFB564"];

const shortLabels = new Map([
    ["peak_free_vram_gb", "Reserve GiB"],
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
    row.title = "Current block counts (VRAM, RAM, disk)\n中文简注：当前显存、内存、磁盘块数";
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
        if (i === 1) labels[i].title = "Allocated " + value + ", filling " + (data.pending || 0) + ", parked " + (data.parked || 0) + "\n中文简注：已分配 " + value + "，填充中 " + (data.pending || 0) + "，停放 " + (data.parked || 0);
        if (labels[i].textContent !== text) labels[i].textContent = text;
    });
});

// Workflow JSON stores values by widget order and links by input slot.
// Remove the old selector from both layouts before LiteGraph restores them.
function migrateRamMode(graph) {
    const removed = new Set();
    for (const node of graph.nodes ?? []) {
        if (node.type !== "L3AmaFloat") continue;
        let values = node.widgets_values;
        if (Array.isArray(values)) {
            // dev15 also stored three file widgets and a rebuild flag.
            if (values.slice(0,3).every(x => typeof x === "string") &&
                typeof values[3] === "number" && typeof values[9] === "boolean") {
                values = node.widgets_values = [...values.slice(3,9), ...values.slice(10)];
            }
            const index = values.findIndex(v => ["auto", "standard", "32 GB RAM"].includes(v));
            if (index >= 0) values.splice(index, 1);
        } else if (values && typeof values === "object") {
            delete values.system_ram_mode;
        }
        const slot = node.inputs?.findIndex(i => i.name === "system_ram_mode") ?? -1;
        if (slot < 0) continue;
        node.inputs.splice(slot, 1);
        for (const link of graph.links ?? []) {
            const tuple = Array.isArray(link);
            const target = tuple ? link[3] : link.target_id;
            if (String(target) !== String(node.id)) continue;
            const key = tuple ? 4 : "target_slot";
            if (link[key] === slot) removed.add(tuple ? link[0] : link.id);
            else if (link[key] > slot) link[key]--;
        }
    }
    if (removed.size) {
        graph.links = graph.links.filter(l => !removed.has(Array.isArray(l) ? l[0] : l.id));
        for (const node of graph.nodes ?? []) {
            for (const out of node.outputs ?? []) {
                if (Array.isArray(out.links)) out.links = out.links.filter(id => !removed.has(id));
            }
        }
    }
}

app.registerExtension({
    name: "ComfyUI-Z-L3-AmaFloat.ModelBlocks",
    beforeConfigureGraph(graph) {
        migrateRamMode(graph);
        for (const sub of graph.definitions?.subgraphs ?? []) migrateRamMode(sub);
    },
    nodeCreated(node) {
        if (node.comfyClass !== "L3AmaFloat") return;
        for (const [name, label] of [["peak_free_vram_gb", "VRAM Reserve (GiB)"], ["duration_seconds", "Duration (s)"], ["l1_reuse_blocks", "L1_reuse_blocks"], ["l1_slabs_max", "L1_slabs_max"], ["l2_slabs_max", "L2_slabs_max"],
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
