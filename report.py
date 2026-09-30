#!/usr/bin/env python3
import json, re, os, statistics as st

S = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(S, "results.json")))

# ---- ground truth for these 5 frames -------------------------------------
# Worker on foot, correct PPE, pinned between advancing loader/auger and a
# rock/concrete face, in the haul truck's rear blind spot. Severity: critical.
CONCEPTS = {
    "person_on_foot": r"\b(worker|person|man|pedestrian|individual|human)\b",
    "heavy_plant":    r"\b(truck|loader|excavator|machin|equipment|vehicle|auger|bucket|haul)\w*",
    "proximity":      r"\b(close|near|proximity|next to|beside|adjacent|too close|within)\b",
    "crush_between":  r"\b(crush|caught|pinch|trapped|pinned|between|squeez|confin|cornered|no escape|nowhere)\w*",
    "struck_by":      r"\b(struck|hit|collision|collide|impact|run over|swing)\w*",
    "blind_spot":     r"\b(blind spot|blind-spot|cannot see|can't see|not visible to|unaware|operator.{0,20}see)\b",
    "wall_face":      r"\b(wall|rock face|concrete|embankment|highwall|barrier|cliff)\b",
    "urgent":         r"\b(urgent|immediate|critical|severe|high|danger|fatal|life)\w*",
}
# PPE is COMPLIANT in every frame -> claiming a violation is a hallucination
PPE_FALSE_POSITIVE = r"\b(no (hard ?hat|helmet|ppe|hi-?vis|vest)|lack\w*\s+(of\s+)?(ppe|helmet|hard ?hat)|without a? ?(helmet|hard ?hat|ppe)|missing (ppe|helmet|hard ?hat)|ppe.{0,15}violation|not wearing)\b"

def score_open(txt):
    t = txt.lower()
    hits = {k: bool(re.search(p, t)) for k, p in CONCEPTS.items()}
    hits["ppe_hallucination"] = bool(re.search(PPE_FALSE_POSITIVE, t))
    return hits

def extract_json(txt):
    if not txt: return None
    t = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception:
        try: return json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))
        except Exception: return None

models = sorted({r["model"] for r in R}, key=lambda m: [x["model"] for x in R].index(m))
out = []
w = out.append

w("# Local VLM hazard-reasoning bench — 5 mining frames\n")
w(f"Runs: {len(R)}  |  ok: {sum(1 for r in R if r.get('ok'))}  |  failed: {sum(1 for r in R if not r.get('ok'))}\n")

# ---------------- latency table ----------------
w("\n## 1. Latency & throughput (RTX 3050 Laptop, 4 GB VRAM; models pre-warmed)\n")
w("| Model | prompt | mean wall (s) | median | min–max | prompt tok | gen tok (mean) | tok/s | truncated |")
w("|---|---|---|---|---|---|---|---|---|")
for m in models:
    for p in ("open", "json"):
        rs = [r for r in R if r["model"] == m and r["prompt"] == p and r.get("ok")]
        if not rs: continue
        wl = [r["wall_s"] for r in rs]
        tp = [r["tok_per_s"] for r in rs if r.get("tok_per_s")]
        gt = [r["gen_tokens"] for r in rs]
        trunc = sum(1 for r in rs if r.get("done_reason") == "length")
        w(f"| `{m}` | {p} | **{st.mean(wl):.1f}** | {st.median(wl):.1f} | "
          f"{min(wl):.1f}–{max(wl):.1f} | {rs[0]['prompt_tokens']} | {st.mean(gt):.0f} | "
          f"{st.mean(tp):.1f} | {trunc}/{len(rs)} |")

# ---------------- open-prompt concept coverage ----------------
w("\n## 2. Hazard-concept coverage, open prompt (fraction of 5 frames)\n")
keys = list(CONCEPTS) + ["ppe_hallucination"]
w("| Model | EMPTY out | " + " | ".join(k.replace('_', ' ') for k in keys) + " |")
w("|---" * (len(keys) + 2) + "|")
for m in models:
    rs = [r for r in R if r["model"] == m and r["prompt"] == "open" and r.get("ok")]
    if not rs: continue
    sc = [score_open(r.get("response") or "") for r in rs]
    empty = sum(1 for r in rs if not (r.get("response") or "").strip())
    cells = [("⚠️ " if empty else "") + f"{empty}/{len(rs)}"]
    for k in keys:
        n = sum(1 for s in sc if s[k])
        cells.append(("⚠️ " if k == "ppe_hallucination" and n else "") + f"{n}/{len(rs)}")
    w(f"| `{m}` | " + " | ".join(cells) + " |")
w("\n*Scored on the **response** channel only — what a downstream pipeline actually receives. "
  "`EMPTY out` = model returned nothing. All 5 frames show correct PPE (hi-vis coveralls, hard hat, "
  "gloves, boots), so any `ppe hallucination` hit is a false positive.*")

# ---------------- json compliance ----------------
w("\n## 3. Structured-output (JSON) compliance\n")
w("| Model | parsed | schema keys OK | hazard_present=true | hazard_type values | severity values |")
w("|---|---|---|---|---|---|")
REQ = {"hazard_present","hazard_type","persons_at_risk","equipment_involved","severity","rationale"}
for m in models:
    rs = [r for r in R if r["model"] == m and r["prompt"] == "json" and r.get("ok")]
    if not rs: continue
    ps = [extract_json(r.get("response") or "") for r in rs]
    ok = [p for p in ps if isinstance(p, dict)]
    full = sum(1 for p in ok if REQ <= set(p))
    haz = sum(1 for p in ok if p.get("hazard_present") in (True, "true", "True"))
    types = sorted({str(p.get("hazard_type")) for p in ok})
    sev = sorted({str(p.get("severity")) for p in ok})
    w(f"| `{m}` | {len(ok)}/{len(rs)} | {full}/{len(rs)} | {haz}/{len(ok) or 1} | "
      f"{', '.join(types) or '—'} | {', '.join(sev) or '—'} |")

# ---------------- transcripts ----------------
w("\n## 4. Full transcripts\n")
for m in models:
    w(f"\n### `{m}`\n")
    for p in ("open", "json"):
        w(f"\n**Prompt: {p}**\n")
        for r in [x for x in R if x["model"] == m and x["prompt"] == p]:
            w(f"\n<details><summary><code>{r['frame']}</code> — "
              f"{r.get('wall_s','?')}s, {r.get('gen_tokens','?')} tok</summary>\n")
            if not r.get("ok"):
                w(f"\n```\nERROR: {r.get('error')}\n```\n")
            else:
                if r.get("thinking"):
                    w(f"\n*thinking ({len(r['thinking'])} chars):*\n\n```\n{r['thinking'][:1200]}\n```\n")
                w(f"\n```\n{(r.get('response') or '(empty)')[:2500]}\n```\n")
            w("\n</details>\n")

open(os.path.join(S, "REPORT.md"), "w").write("\n".join(out))
print("\n".join(out[:80]))
print(f"\n\n[report written: {os.path.join(S,'REPORT.md')}]")
