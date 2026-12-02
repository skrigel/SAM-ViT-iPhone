#!/usr/bin/env python3
"""Print row counts, field names, and example row for each exported xctrace XML."""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "profiling/raw")
for path in sorted(folder.glob("*.xml")):
    if path.name == "toc.xml":
        continue
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        print(f"\n## {path.name}: XML parse error: {e}")
        continue
    # xctrace table XML varies by schema; report structure rather than assume columns.
    rows = list(root.iter())
    table_nodes = [n for n in rows if n.tag.lower() in ("row", "event", "interval", "sample")]
    print(f"\n## {path.name}")
    print(f"Root: {root.tag}; total elements: {len(rows)}; row-like nodes: {len(table_nodes)}")
    if table_nodes:
        sample = table_nodes[0]
        print("Sample node tag:", sample.tag)
        print("Sample attributes:", sample.attrib)
        child_summary = [(c.tag, c.attrib, (c.text or "").strip()[:100]) for c in list(sample)[:20]]
        print("Sample child fields (first 20):")
        for item in child_summary:
            print("  ", item)
    else:
        print("Top-level child tags:", [c.tag for c in list(root)[:12]])
