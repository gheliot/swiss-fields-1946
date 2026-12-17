"""Load label_mapping.yaml and map lnf_code -> group name."""
import yaml

GROUPS = ("field", "hedge", "ignore", "overlay")
SEMANTIC = {"ignore": 0, "field": 1, "hedge": 2}   # overlay is never rasterized; 255 = no data


class LabelMap:
    def __init__(self, path):
        with open(path) as f:
            m = yaml.safe_load(f)
        self.default = m["default_group"]
        self._rules = []   # (group, codes:set, ranges:list, except:set)
        for g in GROUPS:
            spec = m.get(g) or {}
            self._rules.append((g, set(spec.get("codes", [])),
                                [tuple(r) for r in spec.get("ranges", [])],
                                set(spec.get("except", []))))
        self.unmapped = set()

    def group(self, code):
        code = int(code)
        hits = [g for g, codes, ranges, exc in self._rules
                if code not in exc and (code in codes or any(lo <= code <= hi for lo, hi in ranges))]
        if len(hits) > 1:
            raise ValueError(f"lnf_code {code} matched several groups: {hits}")
        if not hits:
            self.unmapped.add(code)
            return self.default
        return hits[0]
