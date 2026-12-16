"""Reproducibility pass: how many settings carry each source tag (Ours / Lit / Assume / Axis / Design / Calibrated ...),
for the frozen v1.5 settings and the v1.6 settings. First counted ad hoc on 8 Dec (chat turn 754, for a slide).
Counts one tag per setting entry (an entry = a dict with a 'source' key). Mixed tags such as "Lit + Ours" are kept as written.
Output: reports/results/repro_source_tag_counts.json
Run   : python scripts/repro_source_tag_counts.py
"""
import json, collections
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]
res = {}
for name in ["settings.yaml", "settings_v1_6.yaml"]:
    S = yaml.safe_load(open(ROOT / "bw" / "synth" / name, encoding="utf-8"))
    c = collections.Counter(); entries = []
    def walk(x, path):
        if isinstance(x, dict):
            if "source" in x:
                c[str(x["source"])] += 1; entries.append({"setting": path, "source": str(x["source"])})
            for k, v in x.items():
                if k != "source":
                    walk(v, f"{path}.{k}" if path else k)
    walk(S, "")
    res[name] = {"entries": len(entries), "by_tag": dict(c.most_common()), "list": entries}
(ROOT / "reports" / "results" / "repro_source_tag_counts.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, v["entries"], v["by_tag"])
