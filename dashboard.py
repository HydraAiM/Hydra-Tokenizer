#!/usr/bin/env python3
"""
Hydra Tokenizer Factory — localhost dashboard.
View-only. Stdlib http.server, zero extra deps (runs under the project .venv so that
the playground can import `transformers` lazily).

    ./.venv/bin/python dashboard.py            # then open http://localhost:8765

It tails the live build (logs/run_<tag>_orchestrator.log + per-stage logs), reads every
dictionary_out/quality_*.json for results, auto-detects vocab-sweep families (any set of
builds tagged <prefix>_<N>k sharing a prefix), and exposes a tokenizer playground against
any hf_* export directory. It never launches a build — run run_build.sh yourself.
"""
import html
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.abspath(os.path.dirname(__file__))
LOGS = os.path.join(ROOT, "logs")
OUT = os.path.join(ROOT, "dictionary_out")
VENV_PY = os.path.join(ROOT, ".venv", "bin", "python")
HOST, PORT = "127.0.0.1", 8765

# ---------------------------------------------------------------------------
# log parsing
# ---------------------------------------------------------------------------

def _tail(path, n=400):
    try:
        with open(path, "rb") as f:
            data = f.read()
        text = data.decode("utf-8", "replace")
        return "\n".join(text.splitlines()[-n:])
    except FileNotFoundError:
        return None
    except OSError:
        return None


def _list_logs():
    try:
        return sorted(os.listdir(LOGS))
    except OSError:
        return []


def latest_orchestrator():
    """The most recently modified run_<tag>_orchestrator.log, or None."""
    try:
        cands = (f for f in os.listdir(LOGS)
                 if re.fullmatch(r"run_.+_orchestrator\.log", f))
    except OSError:
        return None
    best = None
    for f in cands:
        p = os.path.join(LOGS, f)
        try:
            m = os.path.getmtime(p)
        except OSError:
            continue
        if best is None or m > best[1]:
            best = (f, m, p)
    return best


# stage markers we look for in the orchestrator log
STAGE_RE = re.compile(r"^===\s*(.+?)\s+===\s*$")
STAGE_TS = re.compile(r"(\d{4}-\d{2}-\d{2}T[0-9:+-]+)")
RUN_START_RE = re.compile(r"=== run_build\s+(\S+)\s+start\s+(\S+)\s+train_gb=(\S+)\s+vocab=(\S+)")
DONE_RE = re.compile(r"=== ALL DONE")


def _now_iso():
    import datetime
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def parse_orchestrator(path):
    """Return {tag, train_gb, vocab, start, stages:[{name,ts}], done, current_stage,
    selection:{domains, langs}, predicted_peak, actual_peak, exit_codes, verdict_line, errors}."""
    out = {"path": os.path.basename(path) if path else None,
           "raw": None, "tag": None, "train_gb": None, "vocab": None,
           "start": None, "stages": [], "done": False,
           "current_stage": None, "selection": None,
           "predicted_peak": None, "actual_peak": None,
           "errors": [], "verdict_line": None, "aborted": False}
    if not path:
        return out
    raw = _tail(path, n=20000) or ""
    out["raw"] = raw
    lines = raw.splitlines()
    # The orchestrator log APPENDS across re-runs (and, for a shared TAG like a vocab
    # sweep, across every point in the sweep). Take only the slice from the LAST
    # '=== run_build ... start' line onward, so the stage list reflects the current
    # build, not every previous attempt/sweep-point.
    last_start_idx = -1
    for i, ln in enumerate(lines):
        if RUN_START_RE.search(ln):
            last_start_idx = i
    cur = lines if last_start_idx < 0 else lines[last_start_idx:]
    for ln in cur:
        m = RUN_START_RE.search(ln)
        if m:
            out["tag"] = m.group(1)
            out["start"] = m.group(2)
            out["train_gb"] = m.group(3)
            out["vocab"] = m.group(4)
        if ln.startswith("ABORT") or "PREFLIGHT FAILED" in ln:
            out["aborted"] = True
            out["errors"].append(ln)
        elif ln.startswith("BENCH") and "FAILED" in ln:
            out["errors"].append(ln)
        elif ln.startswith("TRAIN FAILED"):
            out["errors"].append(ln)
        elif ln.startswith("!!!"):
            out["errors"].append(ln)
        elif ln.startswith("Verdict:"):
            out["verdict_line"] = ln[len("Verdict:"):].strip()
    for ln in cur:
        if ln.startswith("=== STAGE "):
            inner = ln[len("=== STAGE "):].rstrip(" =").rstrip()
            ts = None
            tm = STAGE_TS.search(inner)
            if tm:
                ts = tm.group(1)
                inner = inner[: tm.start()].rstrip()
            out["stages"].append({"name": inner, "ts": ts})
        elif DONE_RE.match(ln):
            out["stages"].append({"name": "ALL DONE", "ts": None})
            out["done"] = True
    if out["stages"] and not out["done"]:
        out["current_stage"] = out["stages"][-1]["name"]
    elif out["done"]:
        out["current_stage"] = "ALL DONE"
    sel = {"domains": [], "langs": [], "total_gb": None, "shards": None}
    in_sel = False
    for ln in cur:
        m = re.match(r"\s*selection @ ([\d.]+)GB: (\d+) shards / ([\d.]+)GB", ln)
        if m:
            sel["total_gb"] = float(m.group(1))
            sel["shards"] = int(m.group(2))
            in_sel = True
            continue
        if in_sel:
            m = re.match(r"\s*(\w[\w_]*)\s+([\d.]+)GB\s+\(\s*([\d.]+)%\)", ln)
            if m:
                sel["domains"].append({"name": m.group(1), "gb": float(m.group(2)),
                                       "pct": float(m.group(3))})
                continue
            m = re.match(r"\s*multiling:\s*(.+)", ln)
            if m:
                seen = {x["lang"]: i for i, x in enumerate(sel["langs"])}
                for lm in re.finditer(r"(\w+)=([\d.]+)MB", m.group(1)):
                    lang, mb = lm.group(1), float(lm.group(2))
                    if lang in seen:
                        sel["langs"][seen[lang]]["mb"] = mb
                    else:
                        sel["langs"].append({"lang": lang, "mb": mb})
                        seen[lang] = len(sel["langs"]) - 1
                continue
            if re.match(r"\s*predicted trainer peak", ln):
                in_sel = False
    if sel["domains"]:
        out["selection"] = sel
    m = re.search(r"predicted trainer peak\s+~?([\d.]+)G", raw)
    if m:
        out["predicted_peak"] = float(m.group(1))
    return out


def heavy_running():
    """Mirror run_build.sh's guard: is a heavy python job currently running?"""
    pids = []
    try:
        out = subprocess.run(
            ["pgrep", "-f", "gather_corpus_big.py|train_dictionary.py|benchmark_rigorous.py"],
            capture_output=True, text=True)
        for pid in out.stdout.split():
            if not pid.isdigit():
                continue
            try:
                comm = open(f"/proc/{pid}/comm").read().strip()
            except OSError:
                continue
            if comm.startswith("python"):
                pids.append(int(pid))
    except Exception:
        pass
    return pids


# ---------------------------------------------------------------------------
# quality json
# ---------------------------------------------------------------------------

METRICS = [
    ("tok1k_total", "tok/1k (ALL)", "lo"),
    ("tok1k", "tok/1k (content)", "lo"),
    ("bpt", "bytes/token", "hi"),
    ("fert", "fertility", "lo"),
    ("subtok_word", "subtok/word", "lo"),
    ("whole_word", "whole-word%", "hi"),
    ("integrity", "integrity", "hi"),
    ("renyi_eff", "Rényi-eff", "hi"),
    ("renyi_eff_content", "Rényi-eff (content)", "hi"),
    ("vocab_used", "vocab_used%", "hi"),
    ("lang_gini", "language Gini", "lo"),
    ("lang_worst_ratio", "worst/best lang", "lo"),
]

LANG_ORDER = ["zh", "ja", "ko", "ar", "ru", "hi", "de", "fr", "pt", "es"]

_SWEEP_TAG_RE = re.compile(r"^(.*)_(\d+)k$")


def _quality_files():
    res = []
    if not os.path.isdir(OUT):
        return res
    try:
        for f in sorted(os.listdir(OUT)):
            if f.startswith("quality_") and f.endswith(".json"):
                res.append(f)
    except OSError:
        pass
    return res


def _load_quality(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def _hydra_row(d):
    """Extract the Hydra entry from a quality blob (key starts with 'Hydra')."""
    if not d:
        return None
    for k, v in d.items():
        if k.lower().startswith("hydra"):
            return k, v
    return None


def builds_summary():
    """One entry per dictionary_<tag> build with its primary quality blob + per-eval variants."""
    out = {}
    for qf in _quality_files():
        m = re.match(r"quality_(.+)\.json$", qf)
        if not m:
            continue
        full = m.group(1)
        base = full
        variant = "primary"
        for suf, label in [("_on_v3eval", "english(v3)"), ("_on_webeval", "web"),
                           ("_expanded", "primary (expanded field)"), ("_new", "primary")]:
            if full.endswith(suf):
                base = full[: -len(suf)]
                variant = label
                break
        if base not in out:
            out[base] = {"build": base, "dict": f"dictionary_{base}.json", "evals": {},
                         "_mtime": 0.0}
        blob = _load_quality(os.path.join(OUT, qf))
        h = _hydra_row(blob)
        if h:
            ev = blob.get("_eval") or {}
            out[base]["evals"][variant] = {"file": qf, "name": h[0],
                                            "eval_dir": ev.get("dir"), **h[1]}
        try:
            mt = os.path.getmtime(os.path.join(OUT, qf))
        except OSError:
            mt = 0.0
        out[base]["_mtime"] = max(out[base]["_mtime"], mt)
    builds = []
    # CHANGED 2026-07-20: sorting used to rank any "vN"-tagged build ahead of every
    # non-versioned tag regardless of actual recency (_build_sort_key), so a vocab-sweep
    # tag (e.g. sweep_90k) always lost to an old v11_120k build in "newest first" --
    # the dashboard defaulted to showing a stale build's field standing even though a
    # newer, more relevant one existed on disk. Sort by the quality json's own mtime
    # (when it was ACTUALLY produced) instead of parsing a naming convention.
    for base, info in sorted(out.items(), key=lambda kv: kv[1]["_mtime"], reverse=True):
        dpath = os.path.join(OUT, info["dict"])
        info["has_dict"] = os.path.isfile(dpath)
        if info["has_dict"]:
            info["dict_size_mb"] = round(os.path.getsize(dpath) / 1e6, 2)
        info["evals"] = dict(sorted(info["evals"].items()))
        info["built_at"] = info.pop("_mtime")
        builds.append(info)
    return builds


def sweep_groups(builds):
    """Auto-detect vocab-sweep families: any set of >=2 builds tagged '<prefix>_<N>k'
    sharing the same prefix (run_vocab_sweep.sh's own naming convention, but this makes
    no assumption about a specific tag string so any future sweep is picked up too).
    Sorted by the ACTUAL vocab recorded in each build's own quality json, not by
    parsing the tag string, so a mislabeled tag can never silently misorder the trend."""
    groups = {}
    for b in builds:
        m = _SWEEP_TAG_RE.match(b["build"])
        if not m:
            continue
        ev = b["evals"].get("primary")
        if not ev or ev.get("vocab") is None:
            continue
        groups.setdefault(m.group(1), []).append({
            "build": b["build"], "vocab": ev["vocab"],
            "tok1k": ev.get("tok1k_total"), "whole_word": ev.get("whole_word"),
            "vocab_used": ev.get("vocab_used"), "integrity": ev.get("integrity"),
            "fert": ev.get("fert"), "bootstrap_tok1k": ev.get("_bootstrap_tok1k"),
        })
    out = []
    for prefix, rows in groups.items():
        if len(rows) < 2:
            continue
        rows.sort(key=lambda r: r["vocab"])
        winner = min(rows, key=lambda r: r["tok1k"]) if all(r["tok1k"] is not None for r in rows) else None
        out.append({"prefix": prefix, "points": rows,
                     "winner": winner["build"] if winner else None})
    out.sort(key=lambda g: -len(g["points"]))
    return out


def field_table(field_blob):
    """All tokenizers for ONE build+eval's quality json, for the field-standing view."""
    if not field_blob:
        return {}
    rows = []
    for tk, v in field_blob.items():
        if tk.startswith("_"):
            continue
        rows.append({
            "name": tk,
            "vocab": v.get("vocab"),
            "tok1k": v.get("tok1k"),
            "whole_word": v.get("whole_word"),
            "lang_gini": v.get("lang_gini"),
            "lang_worst_ratio": v.get("lang_worst_ratio"),
            "bootstrap_tok1k": v.get("_bootstrap_tok1k"),
            "is_hydra": tk.lower().startswith("hydra"),
        })
    rows.sort(key=lambda r: (r.get("tok1k") or 9e9))
    ev = field_blob.get("_eval") or {}
    meta = field_blob.get("_meta") or {}
    provenance = {
        "eval_dir": ev.get("dir"), "eval_fingerprint": ev.get("fingerprint"),
        "eval_docs": ev.get("docs"), "eval_chars": ev.get("chars"),
        "duration_s": meta.get("duration_s"),
        "tokenizer_count": meta.get("tokenizer_count", len(rows)),
        "worker_processes": meta.get("worker_processes"), "cpu_count": meta.get("cpu_count"),
        "word_sample_n": meta.get("word_sample_n"),
        "bootstrap_n": meta.get("bootstrap_n"),
    }
    return {"rows": rows, "by_compression": rows, "provenance": provenance}


def _field_blob_for(builds, build, variant):
    b = next((x for x in builds if x["build"] == build), None)
    if not b:
        return None, None
    ev = b["evals"].get(variant)
    if not ev:
        return None, None
    return _load_quality(os.path.join(OUT, ev["file"])), ev["file"]


def history(builds):
    """One row per build-with-a-dict, primary eval, newest first."""
    rows = []
    for b in builds:
        if not b["has_dict"]:
            continue
        e = b["evals"].get("primary")
        if not e:
            continue
        rows.append({
            "build": b["build"], "dict_size_mb": b.get("dict_size_mb"),
            "vocab": e.get("vocab"),
            "tok1k_total": e.get("tok1k_total"), "whole_word": e.get("whole_word"),
            "integrity": e.get("integrity"), "lang_gini": e.get("lang_gini"),
            "lang_worst_ratio": e.get("lang_worst_ratio"),
        })
    return rows


def headline(builds):
    """Answers 'how is Hydra doing right now' in one glance."""
    ship = next((b for b in builds if b["has_dict"] and b["evals"].get("primary")), None)
    if not ship:
        return None
    blob, _ = _field_blob_for(builds, ship["build"], "primary")
    if not blob:
        return None
    field = field_table(blob)
    rows = field.get("by_compression") or []
    idx = next((i for i, r in enumerate(rows) if r["is_hydra"]), None)
    out = {"build": ship["build"], "dict_size_mb": ship.get("dict_size_mb"),
           "rank": None, "field_n": len(rows), "tok1k": None, "runner_up": None,
           "best_whole_word": None, "whole_word": None, "bootstrap_tok1k": None}
    if idx is not None:
        me = rows[idx]
        out["tok1k"] = me["tok1k"]
        out["whole_word"] = me["whole_word"]
        out["rank"] = idx + 1
        out["bootstrap_tok1k"] = me.get("bootstrap_tok1k")
        others = [r for r in rows if not r["is_hydra"] and r.get("tok1k") is not None]
        if others:
            out["runner_up"] = min(others, key=lambda r: r["tok1k"])
        best_ww = max((r for r in rows if r.get("whole_word") is not None),
                      key=lambda r: r["whole_word"], default=None)
        if best_ww and not best_ww["is_hydra"]:
            out["best_whole_word"] = best_ww
    return out


# ---------------------------------------------------------------------------
# tokenizer playground
# ---------------------------------------------------------------------------

def _hf_export_dirs():
    """Enumerate every hf_* export directory, newest-mtime first. CHANGED 2026-07-20:
    train_dictionary.py used to export every build to one fixed 'hf_hydra_dictionary'
    path, so this dashboard just pointed the playground at that single constant --
    which silently went stale the moment a build ran under a different tag (the
    50k-90k vocab sweep overwrote it 5 times in a row). Exports are now per-tag
    (hf_<name>/), so the playground has to discover what actually exists on disk."""
    out = []
    if not os.path.isdir(OUT):
        return out
    try:
        entries = os.listdir(OUT)
    except OSError:
        return out
    cands = []
    for d in entries:
        full = os.path.join(OUT, d)
        if d.startswith("hf_") and os.path.isdir(full) and \
           os.path.isfile(os.path.join(full, "tokenizer.json")):
            try:
                mt = os.path.getmtime(os.path.join(full, "tokenizer.json"))
            except OSError:
                mt = 0
            cands.append((mt, d))
    cands.sort(reverse=True)
    return [d for _, d in cands]


def playground(tokenizer_path, text):
    """Encode `text` with the tokenizer at tokenizer_path. Subprocess to venv python."""
    if not tokenizer_path or not text:
        return {"error": "need tokenizer_path and text"}
    script = (
        "import json,os,sys\n"
        "from tokenizers import Tokenizer\n"
        "p=sys.argv[1]; s=sys.argv[2]\n"
        "try:\n"
        "    path=os.path.join(p,'tokenizer.json') if os.path.isdir(p) else p\n"
        "    t=Tokenizer.from_file(path)\n"
        "    enc=t.encode(s)\n"
        "    ids=enc.ids\n"
        "    toks=[t.id_to_token(i) for i in ids]\n"
        "    out={'ids':ids,'toks':toks,'decoded':t.decode(ids),'n_ids':len(ids),'n_chars':len(s)}\n"
        "    sys.stdout.write(json.dumps(out))\n"
        "except Exception as e:\n"
        "    sys.stdout.write(json.dumps({'error':str(e)}))\n"
    )
    try:
        r = subprocess.run([VENV_PY, "-c", script, tokenizer_path, text],
                           capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired:
        return {"error": "tokenizer load timed out (>90s)"}
    except Exception as e:
        return {"error": f"spawn failed: {e}"}
    out = r.stdout.strip()
    if not out:
        return {"error": r.stderr[-500:] or "no output"}
    try:
        d = json.loads(out)
    except json.JSONDecodeError:
        return {"error": "bad json: " + out[:200]}
    if "n_ids" in d and d["n_chars"]:
        d["tok_per_1k"] = round(d["n_ids"] / d["n_chars"] * 1000, 2)
        d["avg_bytes_per_tok"] = round(d["n_chars"] / max(d["n_ids"], 1), 3)
    return d


# ---------------------------------------------------------------------------
# API: assemble everything
# ---------------------------------------------------------------------------

def snapshot():
    orch = latest_orchestrator()
    parsed = parse_orchestrator(orch[2] if orch else None)
    builds = builds_summary()
    default_build = next((b["build"] for b in builds if b["evals"].get("primary")), None)
    default_eval = "primary"
    field_blob, field_file = (None, None)
    if default_build:
        field_blob, field_file = _field_blob_for(builds, default_build, default_eval)
    field = field_table(field_blob)
    # surface tail of current-stage log if there is one.
    # CHANGED 2026-07-20: build_name used to hardcode "_120k" regardless of the run's
    # actual vocab -- broke on every non-120k build (e.g. the 50k-90k sweep), always
    # missing its stage log. Derived from the vocab this run actually reported, same
    # `vocab // 1024` convention run_build.sh's own NAME uses.
    stage_log_tail = None
    stage_log_name = None
    if parsed.get("tag"):
        name = (parsed.get("current_stage") or "").lower()
        tag = parsed["tag"]
        kk = None
        try:
            if parsed.get("vocab"):
                kk = int(float(parsed["vocab"])) // 1024
        except ValueError:
            kk = None
        build_name = f"{tag}_{kk}k" if kk is not None else tag
        cand = None
        if name.startswith("train"):
            cand = f"train_{build_name}.log"
        elif "web" in name and "bench" in name:
            cand = f"bench_{build_name}_on_webeval.log"
        elif "english" in name and "bench" in name:
            cand = f"bench_{build_name}_on_v3eval.log"
        elif "bench" in name:
            cand = f"bench_{build_name}.log"
        elif "validate" in name or name == "all done":
            cand = f"validate_{build_name}.log"
        if cand:
            p = os.path.join(LOGS, cand)
            stage_log_name = cand
            stage_log_tail = _tail(p, n=200)
    return {
        "ts": _now_iso(),
        "orchestrator": parsed,
        "orchestrator_tail": parsed.get("raw", "")[-4000:] if parsed.get("raw") else None,
        "stage_log_name": stage_log_name,
        "stage_log_tail": stage_log_tail,
        "heavy_running": heavy_running(),
        "builds": builds,
        "sweep_groups": sweep_groups(builds),
        "field": field,
        "field_build": default_build,
        "field_eval": default_eval,
        "field_file": field_file,
        "history": history(builds),
        "headline": headline(builds),
        "metric_defs": METRICS,
        "lang_order": LANG_ORDER,
        "hf_exports": _hf_export_dirs(),
        "logs_available": _list_logs(),
    }


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

INDEX_HTML = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><title>Hydra Tokenizer Factory — dashboard</title>
<style>
  :root{ --bg:#0b0e13; --panel:#131822; --panel2:#1a2130; --ink:#e8edf4; --dim:#8892a0;
         --acc:#5b9dff; --good:#3fd47a; --bad:#ff6b6b; --warn:#e2b13c;
         --rule:#232b3a; --rule2:#2b3446; --chip:#1a2130; --shadow:0 1px 2px rgba(0,0,0,.3); }
  *{box-sizing:border-box}
  body{margin:0;background:radial-gradient(1200px 600px at 20% -10%,#141b28 0%,var(--bg) 60%);
       color:var(--ink);font:13px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
       min-height:100vh}
  a{color:var(--acc);text-decoration:none}
  h1,h2,h3{margin:0 0 .5em;font-weight:600;letter-spacing:.01em}
  h1{font-size:18px}
  h2{font-size:12.5px;color:var(--dim);text-transform:uppercase;letter-spacing:.09em;
     display:flex;align-items:center;gap:8px}
  h2 .cnt{font-size:10px;color:var(--dim);background:var(--chip);border:1px solid var(--rule);
          border-radius:20px;padding:1px 8px;text-transform:none;letter-spacing:0}
  .wrap{max-width:1240px;margin:0 auto;padding:20px 22px 90px}
  header{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:16px}
  header .sub{color:var(--dim);font-size:11.5px}
  .pill{display:inline-block;padding:2px 10px;border-radius:20px;font-size:11px;
        border:1px solid var(--rule);background:var(--panel2)}
  .pill.run{color:var(--good);border-color:#3fd47a44;background:#3fd47a14}
  .pill.idle{color:var(--dim)}
  .pill.abort{color:var(--bad);border-color:#ff6b6b55;background:#ff6b6b14}
  .pill.done{color:var(--acc);border-color:#5b9dff55;background:#5b9dff14}
  .grid{display:grid;gap:14px;grid-template-columns:1fr 1fr}
  @media(max-width:920px){.grid{grid-template-columns:1fr}}
  .panel{background:linear-gradient(180deg,var(--panel),#10141c);border:1px solid var(--rule);
         border-radius:12px;padding:16px;box-shadow:var(--shadow)}
  .panel h2{margin-top:0}
  .panel + .panel, section.panel{margin-top:14px}
  .kv{display:grid;grid-template-columns:130px 1fr;gap:4px 10px;font-size:12px}
  .kv .k{color:var(--dim)}
  .stages{display:flex;flex-direction:column;gap:5px}
  .stage{display:flex;justify-content:space-between;gap:10px;padding:4px 8px;border-radius:6px;
         background:var(--panel2);border:1px solid var(--rule)}
  .stage .t{color:var(--dim);font-size:11px}
  .barwrap{position:relative;height:8px;background:#080b10;border-radius:5px;overflow:hidden}
  .bar{position:absolute;left:0;top:0;bottom:0;background:linear-gradient(90deg,#3a7bd5,#5b9dff);
       border-radius:5px}
  .bar.lang{background:linear-gradient(90deg,#8b5cf6,#b794f6)}
  .bar.good{background:linear-gradient(90deg,#1f9d5c,#3fd47a)}
  table{border-collapse:collapse;width:100%;font-size:12px}
  th,td{text-align:right;padding:4px 8px;border-bottom:1px solid var(--rule);white-space:nowrap}
  th:first-child,td:first-child{text-align:left}
  th{color:var(--dim);font-weight:500;position:sticky;top:0;background:var(--panel);
     user-select:none}
  th.sortable{cursor:pointer}
  th.sortable:hover{color:var(--ink)}
  th.sorted::after{content:' ▾';color:var(--acc)}
  th.sorted.asc::after{content:' ▴'}
  tbody tr:hover{background:#ffffff06}
  tr.sel{background:#5b9dff17}
  tr.sel td:first-child{border-left:2px solid var(--acc)}
  tr.win-row td:first-child{border-left:2px solid var(--good)}
  .win{color:var(--good)} .lose{color:var(--bad)}
  .log{background:#080b10;border:1px solid var(--rule);border-radius:8px;padding:10px;
       height:260px;overflow:auto;font-size:11.5px;white-space:pre-wrap;word-break:break-word}
  .err{color:var(--bad)} .ok{color:var(--good)} .dim{color:var(--dim)}
  input,textarea,select,button{font:inherit;color:var(--ink);background:var(--panel2);
       border:1px solid var(--rule);border-radius:7px;padding:6px 9px}
  textarea{width:100%;min-height:70px;resize:vertical}
  button{cursor:pointer;background:#1f9d5c;border-color:#3fd47a;color:#fff;font-weight:600}
  button:hover{background:#26b56b}
  .tok{background:var(--panel2);border:1px solid var(--rule);border-radius:4px;
       padding:1px 4px;margin:1px;display:inline-block;font-size:11.5px}
  .tok.ws{color:var(--dim)}
  .scrollx{overflow:auto}
  .meta{color:var(--dim);font-size:11px}
  hr{border:none;border-top:1px solid var(--rule);margin:10px 0}
  .grow{flex:1} label{color:var(--dim);font-size:11.5px}
  .tiles{display:grid;gap:12px;grid-template-columns:repeat(4,1fr);margin-bottom:14px}
  @media(max-width:920px){.tiles{grid-template-columns:repeat(2,1fr)}}
  .tile{background:linear-gradient(180deg,var(--panel),#10141c);border:1px solid var(--rule);
        border-radius:12px;padding:14px 16px;box-shadow:var(--shadow)}
  .tile .lbl{color:var(--dim);font-size:10.5px;text-transform:uppercase;letter-spacing:.06em}
  .tile .val{font-size:23px;font-weight:700;margin-top:4px;letter-spacing:-.01em}
  .tile .sub{color:var(--dim);font-size:11px;margin-top:3px}
  .tile .val.win{color:var(--good)} .tile .val.lose{color:var(--bad)}
  .flexrow{display:flex;gap:10px;align-items:flex-end;flex-wrap:wrap;margin-bottom:10px}
  details.panel{padding:0}
  details.panel>summary{list-style:none;cursor:pointer;padding:16px;display:flex;
       align-items:center;gap:8px}
  details.panel>summary::-webkit-details-marker{display:none}
  details.panel>summary::before{content:'▸';color:var(--dim);transition:transform .12s}
  details.panel[open]>summary::before{transform:rotate(90deg)}
  details.panel>.inner{padding:0 16px 16px}
  .chartrow{display:grid;gap:16px;grid-template-columns:1fr 1fr}
  @media(max-width:920px){.chartrow{grid-template-columns:1fr}}
  .chart-cap{font-size:11px;color:var(--dim);margin-top:4px;text-align:center}
  .badge-win{display:inline-block;background:#1f9d5c22;color:var(--good);border:1px solid #3fd47a55;
       border-radius:20px;padding:1px 8px;font-size:10.5px;margin-left:6px}
  .empty{color:var(--dim);font-size:12px;padding:8px 0}
</style></head>
<body>
<div class="wrap">
  <header>
    <h1>🧬 Hydra Tokenizer Factory</h1>
    <span class="sub" id="sub">view-only · localhost</span>
    <span class="grow"></span>
    <span id="status" class="pill idle">— idle —</span>
    <span id="ts" class="meta"></span>
  </header>

  <div class="tiles" id="tiles"></div>

  <section class="panel" id="sweepPanel" style="display:none">
    <h2>Vocab sweep <span class="cnt" id="sweepCnt"></span></h2>
    <div id="sweepBody"></div>
  </section>

  <div class="grid">
    <section class="panel">
      <h2>Live build</h2>
      <div id="live"></div>
    </section>
    <section class="panel">
      <h2>Corpus selection (preflight)</h2>
      <div id="selection"><span class="empty">no active build</span></div>
    </section>
  </div>

  <details class="panel" style="margin-top:14px">
    <summary><h2 style="display:inline-flex;margin:0">Stage log <span class="meta" id="stage_log_name"></span></h2></summary>
    <div class="inner">
      <div class="log" id="stage_log"></div>
      <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px">
        <span class="meta">expand to watch the current stage live</span>
        <span class="meta" id="auto">auto-refresh 2.5s</span>
      </div>
    </div>
  </details>

  <section class="panel" style="margin-top:14px">
    <h2>Results — quality per build &amp; eval</h2>
    <div class="flexrow">
      <label>build<br><select id="buildSel" onchange="renderResults()"></select></label>
      <label>eval<br><select id="evalSel" onchange="renderResults()"></select></label>
      <span class="meta" id="dictmeta"></span>
    </div>
    <div style="display:grid;gap:14px;grid-template-columns:1fr 1fr" id="resultGrid"></div>
  </section>

  <section class="panel" style="margin-top:14px">
    <h2>Build history <span class="cnt">newest first</span></h2>
    <div class="scrollx"><table id="historyTable"></table></div>
  </section>

  <section class="panel" style="margin-top:14px">
    <h2>Field standing <span class="cnt">click a column to sort</span></h2>
    <div class="meta" id="fieldMeta" style="margin-bottom:2px"></div>
    <div class="meta" style="margin-bottom:6px" id="fieldCaption"></div>
    <div class="scrollx"><table id="fieldTable"></table></div>
  </section>

  <section class="panel" style="margin-top:14px">
    <h2>Tokenizer playground <span class="cnt">live encode/decode</span></h2>
    <div class="flexrow">
      <label>tokenizer<br><select id="tkSel" onchange="runPlay()"></select></label>
      <button onclick="runPlay()">encode</button>
      <span class="meta" id="playMeta"></span>
    </div>
    <textarea id="playText" placeholder="paste text — try multilingual: 你好世界 こんにちは 안녕하세요">The quick brown fox jumps over the lazy dog. def solve(x): return x * 2</textarea>
    <div id="playOut" style="margin-top:10px"></div>
  </section>

  <details class="panel" style="margin-top:14px">
    <summary><h2 style="display:inline-flex;margin:0">Raw orchestrator tail</h2></summary>
    <div class="inner"><div class="log" id="orchLog"></div></div>
  </details>

  <div class="meta" style="margin-top:14px">
    Hydra Tokenizer Factory dashboard · stdlib http.server · view-only (launch builds with
    <code>./run_build.sh --tag &lt;name&gt; --train-gb 3.3</code> in your terminal)</div>
</div>

<script>
let SNAP=null; let lastFieldKey=null;
let fieldSort={key:'tok1k',dir:1};
function el(id){return document.getElementById(id)}
function esc(s){return (s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function fmt(x,d){d=d??(Math.abs(x)<1?4:2);return (x===null||x===undefined)?'—':Number(x).toFixed(d)}
function fmtVocab(v){return v?Math.round(v/1024)+'k':'—'}
const VARIANT_LABEL={'primary':'primary','web':'web','english(v3)':'english (v3, legacy)',
  'primary (expanded field)':'primary (expanded field)'};

// CHANGED 2026-07-20: each render step used to run in one shared try/catch -- if ANY of
// them threw (e.g. a bad field selection), every render call listed AFTER it silently never
// ran for that poll cycle, including renderBuildSelect()/renderResults() -- which would look
// exactly like "the page froze" on whatever those sections last showed, even though polling
// itself kept succeeding. Each step is now isolated so one failure can't stall the rest.
function safe(name, fn){ try{ fn(); }catch(e){ console.error('render step failed:', name, e); } }
async function poll(){
  try{
    const r=await fetch('/api/snapshot'); SNAP=await r.json();
  }catch(e){ el('status').textContent='fetch err'; el('status').className='pill abort'; return; }
  if(lastFieldKey===null){
    lastFieldKey=SNAP.field_build+'|'+SNAP.field_eval;
    safe('renderField', ()=>renderField(SNAP.field, SNAP.field_build, SNAP.field_eval));
  }
  safe('renderHead', renderHead); safe('renderTiles', renderTiles); safe('renderSweep', renderSweep);
  safe('renderLive', renderLive); safe('renderSelection', renderSelection);
  safe('renderStageLog', renderStageLog); safe('renderBuildSelect', renderBuildSelect);
  safe('renderResults', renderResults); safe('renderHistory', renderHistory);
  safe('renderTkSelect', renderTkSelect);
  safe('orchLog', ()=>{ el('orchLog').textContent=SNAP.orchestrator_tail||'(no orchestrator log yet)'; });
}

function renderTiles(){
  const h=SNAP.headline; const n=el('tiles');
  if(!h){n.innerHTML='<div class="tile"><div class="lbl">ship candidate</div><div class="val">—</div><div class="sub">no scored build yet</div></div>';return;}
  const tiles=[];
  tiles.push(`<div class="tile"><div class="lbl">ship candidate</div><div class="val">${esc(h.build)}</div><div class="sub">${h.dict_size_mb?h.dict_size_mb+' MB dict':'—'}</div></div>`);
  if(h.rank){
    let sub = `tok/1k = ${fmt(h.tok1k,1)}`;
    if(h.bootstrap_tok1k){ sub += ` [${fmt(h.bootstrap_tok1k.lo,1)}, ${fmt(h.bootstrap_tok1k.hi,1)}]`; }
    tiles.push(`<div class="tile"><div class="lbl">field rank (compression)</div><div class="val">#${h.rank}<span class="dim" style="font-size:14px">/${h.field_n}</span></div><div class="sub">${sub}</div></div>`);
  }
  if(h.runner_up){
    const delta=(h.tok1k-h.runner_up.tok1k)/h.runner_up.tok1k*100;
    const win=delta<=0;
    tiles.push(`<div class="tile"><div class="lbl">vs best competitor (${esc(h.runner_up.name)})</div><div class="val ${win?'win':'lose'}">${delta>0?'+':''}${fmt(delta,1)}%</div><div class="sub">tok/1k, ${win?'Hydra ahead':'Hydra behind'}</div></div>`);
  } else {
    tiles.push(`<div class="tile"><div class="lbl">vs best competitor</div><div class="val">—</div><div class="sub">no field data</div></div>`);
  }
  if(h.whole_word!==null && h.whole_word!==undefined){
    let sub='no competitor beats us here'; let cls='win';
    if(h.best_whole_word){
      const d=(h.whole_word-h.best_whole_word.whole_word)*100;
      cls=d>=0?'win':'lose';
      sub=`${d>=0?'+':''}${fmt(d,1)}pp vs ${esc(h.best_whole_word.name)}`;
    }
    tiles.push(`<div class="tile"><div class="lbl">whole-word%</div><div class="val ${cls}">${fmt(h.whole_word*100,1)}%</div><div class="sub">${sub}</div></div>`);
  }
  n.innerHTML=tiles.join('');
}

// --- Vocab sweep: auto-detected from any >=2 builds tagged '<prefix>_<N>k' ---
function sparkline(points,key,opts){
  opts=opts||{};
  const W=280,H=110,PAD=28;
  const xs=points.map(p=>p.vocab), ys=points.map(p=>p[key]);
  const xmin=Math.min(...xs), xmax=Math.max(...xs);
  const ymin=Math.min(...ys), ymax=Math.max(...ys);
  const yr=(ymax-ymin)||1;
  const X=v=>PAD+(v-xmin)/((xmax-xmin)||1)*(W-2*PAD);
  const Y=v=>H-PAD+ (opts.higherBetter? -1:1)*0 + (H-2*PAD) - (v-ymin)/yr*(H-2*PAD);
  let path=''; let dots='';
  points.forEach((p,i)=>{
    const x=X(p.vocab), y=Y(p[key]);
    path += (i===0?'M':'L')+x.toFixed(1)+','+y.toFixed(1)+' ';
    const isWinner = opts.winnerBuild && p.build===opts.winnerBuild;
    dots += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${isWinner?4.5:3}" `+
            `fill="${isWinner?'var(--good)':'var(--acc)'}" stroke="${isWinner?'#0b0e13':'none'}" stroke-width="1.5">`+
            `<title>${esc(p.build)}: ${fmt(p[key], p[key]<1?4:2)}</title></circle>`;
  });
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">`;
  svg += `<line x1="${PAD}" y1="${H-PAD}" x2="${W-PAD}" y2="${H-PAD}" stroke="var(--rule2)"/>`;
  svg += `<path d="${path}" fill="none" stroke="var(--acc)" stroke-width="2"/>`;
  svg += dots;
  points.forEach(p=>{
    const x=X(p.vocab);
    svg += `<text x="${x.toFixed(1)}" y="${H-8}" font-size="8.5" fill="var(--dim)" text-anchor="middle">${fmtVocab(p.vocab)}</text>`;
  });
  svg += '</svg>';
  return svg;
}
function renderSweep(){
  const groups=SNAP.sweep_groups||[];
  const panel=el('sweepPanel');
  if(!groups.length){ panel.style.display='none'; return; }
  panel.style.display='';
  el('sweepCnt').textContent=groups.length+(groups.length===1?' family':' families');
  let h='';
  for(const g of groups){
    const pts=g.points;
    h+=`<div style="margin-bottom:18px">`;
    h+=`<div style="display:flex;align-items:baseline;gap:8px;margin-bottom:8px">`+
       `<strong>${esc(g.prefix)}</strong><span class="meta">${pts.length} vocab points tested`+
       (g.winner?` · winner <span class="badge-win">${esc(g.winner)}</span>`:'')+`</span></div>`;
    h+=`<div class="chartrow">`;
    h+=`<div>${sparkline(pts,'tok1k',{winnerBuild:g.winner})}<div class="chart-cap">tok/1k (ALL) vs vocab — lower is better</div></div>`;
    h+=`<div>${sparkline(pts,'whole_word',{winnerBuild:g.winner,higherBetter:true})}<div class="chart-cap">whole-word% vs vocab — higher is better</div></div>`;
    h+=`</div>`;
    h+=`<div class="scrollx" style="margin-top:10px"><table><tr><th>build</th><th>vocab</th><th>tok/1k</th><th>90% CI</th><th>whole-word</th><th>vocab used</th><th>integrity</th></tr>`;
    for(const p of pts){
      const ci=p.bootstrap_tok1k?`[${fmt(p.bootstrap_tok1k.lo,1)}, ${fmt(p.bootstrap_tok1k.hi,1)}]`:'—';
      h+=`<tr class="${p.build===g.winner?'win-row':''}"><td>${esc(p.build)}</td><td>${fmtVocab(p.vocab)}</td>`+
         `<td>${fmt(p.tok1k,1)}</td><td>${ci}</td><td>${fmt(p.whole_word*100,1)}%</td>`+
         `<td>${fmt(p.vocab_used*100,1)}%</td><td>${fmt(p.integrity,4)}</td></tr>`;
    }
    h+='</table></div></div>';
  }
  el('sweepBody').innerHTML=h;
}

function renderHead(){
  const b=SNAP.orchestrator;
  el('ts').textContent=SNAP.ts;
  const heavy=SNAP.heavy_running.length>0;
  let cls='idle', txt='— idle —';
  if(b&&b.aborted){cls='abort';txt='⚠ aborted';}
  else if(b&&b.done){cls='done';txt='✓ build done';}
  else if(heavy){cls='run';txt='● running ('+SNAP.heavy_running.length+' heavy)';}
  else if(b){cls='idle';txt='idle (last: '+(b.tag||'?')+')';}
  const st=el('status');st.className='pill '+cls;st.textContent=txt;
}
function renderLive(){
  const b=SNAP.orchestrator; const n=el('live');
  if(!b||!b.tag){n.innerHTML='<span class="empty">no orchestrator log yet. launch a build to populate it.</span>';return;}
  let h='<div class="kv">';
  h+=`<span class="k">build tag</span><span>${esc(b.tag)}</span>`;
  h+=`<span class="k">train_gb</span><span>${esc(b.train_gb??'—')}</span>`;
  h+=`<span class="k">vocab</span><span>${b.vocab?fmtVocab(Number(b.vocab))+' ('+b.vocab+')':'—'}</span>`;
  h+=`<span class="k">start</span><span>${esc(b.start??'—')}</span>`;
  h+=`<span class="k">current</span><span>${b.current_stage?esc(b.current_stage):'—'}</span>`;
  h+=`<span class="k">predicted peak</span><span>${b.predicted_peak?fmt(b.predicted_peak,1)+'G':'—'}</span>`;
  h+=`<span class="k">verdict cmd</span><span class="meta">${b.verdict_line?esc(b.verdict_line):'—'}</span>`;
  if(b.aborted)h+=`<span class="k">⚠ aborted</span><span class="err"></span>`;
  h+='</div>';
  if(b.stages.length){
    h+='<div class="stages" style="margin-top:8px">';
    for(const s of b.stages){ h+=`<div class="stage"><span>${esc(s.name)}</span><span class="t">${esc(s.ts||'')}</span></div>`; }
    h+='</div>';
  }
  if(b.errors.length){ h+='<div class="err" style="margin-top:8px">'+b.errors.map(esc).join('<br>')+'</div>'; }
  n.innerHTML=h;
}
function renderSelection(){
  const b=SNAP.orchestrator; const n=el('selection');
  const s=b&&b.selection;
  if(!s){n.innerHTML='<span class="empty">no preflight selection in the orchestrator log.</span>';return;}
  let h=`<div class="meta">${s.shards} shards / ${fmt(s.total_gb,2)}GB target</div>`;
  h+='<table style="margin-top:6px"><tr><th>domain</th><th>GB</th><th>%</th><th style="width:40%"></th></tr>';
  let dm=Math.max(...s.domains.map(d=>d.gb));
  for(const d of s.domains){ h+=`<tr><td>${esc(d.name)}</td><td>${fmt(d.gb,2)}</td><td>${fmt(d.pct,1)}</td><td><div class="barwrap"><div class="bar" style="width:${(d.gb/dm*100).toFixed(0)}%"></div></div></td></tr>`; }
  h+='</table>';
  if(s.langs.length){
    h+=`<div class="meta" style="margin-top:10px">multilingual allocation (HYDRA_MULTILING=1 only)</div><table style="margin-top:6px"><tr><th>lang</th><th>MB</th><th style="width:45%"></th></tr>`;
    let lm=Math.max(...s.langs.map(l=>l.mb));
    for(const l of s.langs.sort((a,b)=>b.mb-a.mb)){ h+=`<tr><td>${esc(l.lang)}</td><td>${fmt(l.mb,0)}</td><td><div class="barwrap"><div class="bar lang" style="width:${(l.mb/lm*100).toFixed(0)}%"></div></div></td></tr>`; }
    h+='</table>';
  }
  n.innerHTML=h;
}
function renderStageLog(){
  el('stage_log_name').textContent=SNAP.stage_log_name?('— '+SNAP.stage_log_name):'';
  const n=el('stage_log');
  const t=SNAP.stage_log_tail;
  if(!t){n.innerHTML='<span class="empty">no per-stage log for the current stage yet.</span>';return;}
  const atBottom=n.scrollTop+n.clientHeight>n.scrollHeight-30;
  n.innerHTML=esc(t).replace(/\b(DONE|OK|PASS)\b/g,'<span class="ok">$1</span>')
                  .replace(/\b(ABORT|FAIL|ERROR|FAILED|OOM|killed)\b/g,'<span class="err">$1</span>');
  if(atBottom)n.scrollTop=n.scrollHeight;
}
function renderBuildSelect(){
  const sel=el('buildSel');
  const cur=sel.value;
  sel.innerHTML=SNAP.builds.map(b=>`<option value="${b.build}">${b.build}${b.has_dict?'':' (no dict)'}</option>`).join('');
  if(cur && SNAP.builds.some(b=>b.build===cur))sel.value=cur;
  const es=el('evalSel');
  const ev=es.value;
  const b=SNAP.builds.find(x=>x.build===sel.value)||{};
  const evs=Object.keys(b.evals||{});
  es.innerHTML=evs.map(e=>`<option value="${e}">${VARIANT_LABEL[e]||e}</option>`).join('');
  if(ev && evs.includes(ev))es.value=ev;
  else if(evs.includes('primary'))es.value='primary';
}
function renderResults(){
  try { renderResults_(); }
  catch(e) { el('resultGrid').innerHTML = `<span class="empty err">render error: ${esc(e.message||String(e))} (see browser console)</span>`; console.error(e); }
}
function renderResults_(){
  const b=SNAP.builds.find(x=>x.build===el('buildSel').value);
  const ev=el('evalSel').value;
  const n=el('resultGrid'); el('dictmeta').textContent='';
  if(!b){n.innerHTML='<span class="empty">no builds with quality json on disk.</span>';return;}
  el('dictmeta').textContent=b.has_dict?`${b.dict} (${b.dict_size_mb} MB) · ${Object.keys(b.evals).length} eval(s)`:`no dict file on disk`;
  const e=b.evals[ev];
  if(!e){n.innerHTML='<span class="empty">no quality json for this eval.</span>';return;}
  maybeLoadField(b.build, ev);
  let left='<table><tr><th>metric</th><th>value</th></tr>';
  for(const [k,lbl,dir] of SNAP.metric_defs){ const v=e[k]; left+=`<tr><td>${lbl}</td><td>${v===null||v===undefined?'—':Number(v).toFixed(v<1?4:2)}</td></tr>`; }
  left+=`<tr><td>vocab</td><td>${e.vocab?fmtVocab(e.vocab)+' ('+e.vocab+')':'—'}</td></tr>`;
  if(e.eval_dir) left+=`<tr><td>eval dir</td><td>${esc(e.eval_dir)}</td></tr>`;
  left+='</table>';
  let right='<div class="meta">per-domain tok/1k</div><table style="margin-top:6px"><tr><th>domain</th><th>tok/1k</th></tr>';
  const pd=e.per_dom||{}; const dpair=Object.entries(pd).sort((a,b)=>a[1].tok1k-b[1].tok1k);
  for(const [d,v] of dpair){ right+=`<tr><td>${d}</td><td>${fmt(v.tok1k,1)}</td></tr>`; }
  right+='</table>';
  const pl=e.per_lang||{};
  if(Object.keys(pl).length){
    right+='<div class="meta" style="margin-top:10px">per-language tok/1k</div><table style="margin-top:6px"><tr><th>lang</th><th>tok/1k</th><th style="width:30%"></th></tr>';
    const lmax=Math.max(...Object.values(pl),1);
    for(const lang of SNAP.lang_order){ const v=pl[lang]; if(v===undefined)continue; right+=`<tr><td>${lang}</td><td>${fmt(v,1)}</td><td><div class="barwrap"><div class="bar lang" style="width:${(v/lmax*100).toFixed(0)}%"></div></div></td></tr>`; }
    right+='</table>';
  } else {
    right+='<div class="meta" style="margin-top:10px">no per-language data (English-only build, HYDRA_MULTILING=0)</div>';
  }
  n.innerHTML=`<div>${left}</div><div>${right}</div>`;
}
function renderHistory(){
  const t=el('historyTable');
  const rows=SNAP.history||[];
  const ship=SNAP.headline&&SNAP.headline.build;
  if(!rows.length){t.innerHTML='<tr><td class="empty">no build with both a dict and a scored primary eval yet.</td></tr>';return;}
  let h='<tr><th>build</th><th>vocab</th><th>dict MB</th><th>tok/1k (ALL)</th><th>whole-word</th><th>integrity</th><th>gini</th><th>worst/best</th></tr>';
  for(const r of rows){ h+=`<tr class="${r.build===ship?'sel':''}"><td>${esc(r.build)}</td><td>${fmtVocab(r.vocab)}</td><td>${fmt(r.dict_size_mb,2)}</td><td>${fmt(r.tok1k_total,1)}</td><td>${fmt(r.whole_word,4)}</td><td>${fmt(r.integrity,4)}</td><td>${fmt(r.lang_gini,4)}</td><td>${fmt(r.lang_worst_ratio,3)}</td></tr>`; }
  t.innerHTML=h;
}
async function maybeLoadField(build, ev){
  const key=build+'|'+ev;
  if(key===lastFieldKey)return;
  lastFieldKey=key;
  try{
    const r=await fetch('/api/field?'+new URLSearchParams({build,eval:ev}));
    const d=await r.json();
    renderField(d, d.build, d.eval);
  }catch(e){ /* leave last-good table in place */ }
}
const FIELD_COLS=[['#','',null],['tokenizer','name',null],['vocab','vocab',null],
  ['tok/1k','tok1k',null],['90% CI','',null],['whole-word','whole_word',null],
  ['gini','lang_gini',null],['worst/best','lang_worst_ratio',null]];
let lastFieldData=null;
function renderField(data, build, ev){
  lastFieldData=data;
  const meta=el('fieldMeta');
  const p=(data&&data.provenance)||{};
  let metaBits = build ? [`showing ${esc(build)} · ${VARIANT_LABEL[ev]||ev}`] : ['no data'];
  if(p.tokenizer_count) metaBits.push(`${p.tokenizer_count} tokenizers`);
  if(p.duration_s!=null) metaBits.push(`run took ${fmt(p.duration_s,1)}s`);
  if(p.worker_processes) metaBits.push(`${p.worker_processes}/${p.cpu_count||'?'} cores`);
  if(p.eval_docs) metaBits.push(`${p.eval_docs} eval docs (${p.eval_chars?p.eval_chars.toLocaleString():'?'} chars)`);
  if(p.word_sample_n) metaBits.push(`${p.word_sample_n.toLocaleString()} words sampled`);
  if(p.bootstrap_n) metaBits.push(`bootstrap CI: ${p.bootstrap_n} resamples`);
  if(p.eval_fingerprint) metaBits.push(`fp ${p.eval_fingerprint.slice(0,8)}`);
  meta.innerHTML = metaBits.map(esc).join(' · ');
  el('fieldCaption').textContent = 'gini / worst-best are only computed when the build includes '+
    'multilingual training data (HYDRA_MULTILING=1) — a dash on an English-only build is expected.';
  drawFieldTable();
}
function drawFieldTable(){
  const t=el('fieldTable');
  const data=lastFieldData;
  let rows=((data&&data.by_compression)||[]).slice();
  if(!rows.length){t.innerHTML='';return;}
  const {key,dir}=fieldSort;
  if(key){
    rows.sort((a,b)=>{
      let av=a[key], bv=b[key];
      if(av===null||av===undefined)av=dir>0?Infinity:-Infinity;
      if(bv===null||bv===undefined)bv=dir>0?Infinity:-Infinity;
      if(typeof av==='string')return av.localeCompare(bv)*dir;
      return (av-bv)*dir;
    });
  }
  let h='<tr>';
  h+=`<th>#</th>`;
  h+=`<th class="sortable${key==='name'?' sorted'+(dir<0?' asc':''):''}" onclick="sortField('name')">tokenizer</th>`;
  h+=`<th class="sortable${key==='vocab'?' sorted'+(dir<0?' asc':''):''}" onclick="sortField('vocab')">vocab</th>`;
  h+=`<th class="sortable${key==='tok1k'?' sorted'+(dir<0?' asc':''):''}" onclick="sortField('tok1k')">tok/1k</th>`;
  h+=`<th>90% CI</th>`;
  h+=`<th class="sortable${key==='whole_word'?' sorted'+(dir<0?' asc':''):''}" onclick="sortField('whole_word')">whole-word</th>`;
  h+=`<th class="sortable${key==='lang_gini'?' sorted'+(dir<0?' asc':''):''}" onclick="sortField('lang_gini')">gini</th>`;
  h+=`<th class="sortable${key==='lang_worst_ratio'?' sorted'+(dir<0?' asc':''):''}" onclick="sortField('lang_worst_ratio')">worst/best</th>`;
  h+='</tr>';
  rows.forEach((r,i)=>{
    const ci = r.bootstrap_tok1k ? `[${fmt(r.bootstrap_tok1k.lo,1)}, ${fmt(r.bootstrap_tok1k.hi,1)}]` : '—';
    h+=`<tr class="${r.is_hydra?'sel':''}"><td>${i+1}</td><td>${esc(r.name)}</td><td>${r.vocab?fmtVocab(r.vocab):'—'}</td><td>${r.tok1k?fmt(r.tok1k,1):'—'}</td><td>${ci}</td><td>${r.whole_word?fmt(r.whole_word,3):'—'}</td><td>${r.lang_gini?fmt(r.lang_gini,4):'—'}</td><td>${r.lang_worst_ratio?fmt(r.lang_worst_ratio,3):'—'}</td></tr>`;
  });
  t.innerHTML=h;
}
function sortField(key){
  try {
    if(fieldSort.key===key) fieldSort.dir*=-1;
    else fieldSort={key, dir: (key==='whole_word'?-1:1)};
    drawFieldTable();
  } catch(e) { console.error(e); }
}
function renderTkSelect(){
  const sel=el('tkSel'); const cur=sel.value;
  const opts=[];
  for(const d of (SNAP.hf_exports||[])){ opts.push(['HF export: '+d, OUT_DIR+'/'+d]); }
  for(const b of SNAP.builds){ if(b.has_dict){ opts.push([b.dict, OUT_DIR+'/'+b.dict]); } }
  if(!opts.length){ sel.innerHTML='<option value="">no tokenizer available</option>'; return; }
  sel.innerHTML=opts.map(([l,v])=>`<option value="${v}">${esc(l)}</option>`).join('');
  if(cur)sel.value=cur;
}
var OUT_DIR='__OUT__';
async function runPlay(){
  const sel=el('tkSel').value; const text=el('playText').value;
  if(!sel){ el('playMeta').textContent='no tokenizer available'; return; }
  el('playMeta').textContent='encoding…'; el('playOut').innerHTML='';
  try{
    const r=await fetch('/api/encode?'+new URLSearchParams({tokenizer:sel,text}));
    const d=await r.json();
    if(d.error){el('playMeta').textContent='error: '+d.error;el('playOut').innerHTML='';return;}
    el('playMeta').textContent=`${d.n_ids} ids · ${d.n_chars} chars · ${d.tok_per_1k} tok/1k · ${d.avg_bytes_per_tok} bytes/tok`;
    let h='<div style="margin-top:6px">';
    for(const t of d.toks){ const ws=/^\s|^ /.test(t)||/^\s*$/.test(t)||/Ġ/.test(t); h+=`<span class="tok${ws?' ws':''}">${esc(t)||'·'}</span>`; }
    const roundtrip=d.decoded===text?'<span class="ok">✓ lossless</span>':'<span class="err">✗ MISMATCH</span>';
    h+=`</div><div class="meta" style="margin-top:8px">decode check ${roundtrip}: ${esc(d.decoded)}</div>`;
    el('playOut').innerHTML=h;
  }catch(e){el('playMeta').textContent='err';}
}
poll(); setInterval(poll,2500);
</script>
</body></html>
"""

def _index():
    html_out = INDEX_HTML.replace("__OUT__", json.dumps(OUT))
    return html_out.encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a, **k):
        pass  # silence stdlib access log

    def _send(self, body, ctype="application/json", code=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/" or u.path == "/index.html":
            return self._send(_index(), "text/html; charset=utf-8")
        if u.path == "/api/snapshot":
            return self._send(snapshot())
        if u.path == "/api/encode":
            q = parse_qs(u.query)
            tok = (q.get("tokenizer") or [None])[0]
            text = (q.get("text") or [""])[0]
            return self._send(playground(tok, text))
        if u.path == "/api/field":
            q = parse_qs(u.query)
            build = (q.get("build") or [None])[0]
            variant = (q.get("eval") or ["primary"])[0]
            builds = builds_summary()
            blob, fname = _field_blob_for(builds, build, variant)
            return self._send({"build": build, "eval": variant, "file": fname,
                                **field_table(blob)})
        if u.path == "/api/log":
            q = parse_qs(u.query)
            name = (q.get("name") or [""])[0]
            safe = os.path.basename(name)
            if not safe:
                return self._send({"error": "name required"})
            p = os.path.join(LOGS, safe)
            return self._send({"name": safe, "tail": _tail(p, n=400)})
        return self._send({"error": "not found"}, code=404)

    def do_POST(self):
        return self._send({"error": "view-only dashboard"}, code=405)


def main():
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print(f"Hydra dashboard → {url}")
    print(f"  project root : {ROOT}")
    print(f"  venv python  : {VENV_PY}")
    print(f"  view-only — launch builds yourself with ./run_build.sh")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
        srv.shutdown()


if __name__ == "__main__":
    main()
