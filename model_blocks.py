# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
"""Gather compressed H3 projections from the official loader's open model."""
import os
import logging
import torch


def stamp(source):
    st = os.fstat(source.reader.fileno())
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


class ModelBlocks:
    def __init__(self, blocks):
        self.verified = set()
        self.groups = []
        self.source = None
        for group in blocks:
            spans = []
            total = 0
            for entry, blob in group:
                ref = getattr(blob, "_amaf_source", None)
                if not ref:
                    raise ValueError("Model L3 requires file-backed AmaFloat blobs. Reload with host_streaming=off.")
                source, offset, size = ref
                if self.source is None:
                    self.source = source
                    self.identity = stamp(source)
                if source is not self.source:
                    raise ValueError("Mixed AmaFloat files")
                meta = source.header["amaf::" + entry.name]
                start, end = meta["data_offsets"]
                if (meta["dtype"] != "U8" or blob.dtype != torch.uint8 or
                        offset != source.base + start or size != end - start or
                        size != blob.numel() or size <= 0 or offset + size > self.identity[2]):
                    raise ValueError("Invalid AmaFloat extent for " + entry.name)
                if spans and sum(spans[-1]) == offset:
                    prev, length = spans[-1]
                    spans[-1] = (prev, length + size)
                else:
                    spans.append((offset, size))
                total += size
            if not spans:
                raise ValueError("Empty AmaFloat block")
            self.groups.append((total, tuple(spans)))
        if not self.groups:
            raise ValueError("Missing AmaFloat blocks")
        logging.info("[Z-AmaFloat] L3 model direct: %d blocks, %d spans, no L3 file",
                     len(self.groups), sum(len(s) for _, s in self.groups))

    def fill(self, i, slab, transfer=None):
        if not 0 <= i < len(self.groups):
            raise IndexError(i)
        total, spans = self.groups[i]
        if slab.dtype != torch.uint8 or slab.numel() != total or not slab.is_contiguous():
            raise ValueError("Invalid AmaFloat block destination")
        if stamp(self.source) != self.identity:
            raise OSError("AmaFloat model changed before read")
        copy_to = self.source.copy_to if transfer is None else transfer
        pos = 0
        out = slab.view(-1)
        for offset, size in spans:
            copy_to(out[pos:pos+size], offset, size)
            pos += size
        if stamp(self.source) != self.identity:
            raise OSError("AmaFloat model changed during read")
        # Worker completion marker only. No separate packed-file digest exists.
        self.verified.add(i)
