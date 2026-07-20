#!/usr/bin/env python3
"""
Hydra Tokenizer Factory — localhost dashboard.
View-only. Stdlib http.server, zero extra deps (runs under the project .venv so that
the playground can import `transformers` lazily).

    ./.venv/bin/python dashboard.py            # then open http://localhost:8765

It tails the live build (logs/run_<tag>_orchestrator.log + per-stage logs), reads every
dictionary_out/quality_*.json for results, and exposes a tokenizer playground against the
hf_hydra_dictionary export. It never launches a build — run run_build.sh yourself.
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
HF_EXPORT = os.path.join(OUT, "hf_hydra_dictionary")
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
    # local timezone-aware iso, like `date -Is`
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
    # The orchestrator log APPENDS across re-runs. Take only the slice from the LAST
    # '=== run_build ... start' line onward, so the stage list reflects the current build,
    # not every previous attempt.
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
    # stages: only real 'STAGE <name>' markers + the ALL DONE line (not the start/dry-run
    # banners, which are also === wrapped and were polluting the list).
    for ln in cur:
        if ln.startswith("=== STAGE "):
            inner = ln[len("=== STAGE "):].rstrip(" =").rstrip()
            # 'train v10_120k 2026-...-...' -> split off the trailing timestamp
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
    # selection block: lines between 'selection @' and predicted peak (use current run slice)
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
                # dedupe langs across repeated preflights by keeping the last value per lang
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
    # /usr/bin/time peak from the train log; also surface scope memory peak lines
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

# metrics mirror report.py M list, kept independent (no import: report.py has side effects)
# sent to the frontend as-is (metric_defs) so JS never carries its own drifting copy.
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

_VERSION_RE = re.compile(r"^v(\d+)")


def _build_sort_key(base):
    """Newest vN build first, non-versioned experiments (big/digits1/...) last.
    Fixes the dashboard defaulting to the oldest alphabetical build ('big', a
    day-one 96k smoke test) instead of the current ship candidate."""
    m = _VERSION_RE.match(base)
    return (1, int(m.group(1)), base) if m else (0, 0, base)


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
    """One entry per dictionary_vN_120k build with its primary quality blob + per-eval variants."""
    out = {}
    for qf in _quality_files():
        # quality_<name>.json,  name may be v9_120k / v9_120k_on_v3eval / v9_120k_on_webeval
        m = re.match(r"quality_(.+)\.json$", qf)
        if not m:
            continue
        full = m.group(1)
        base = full
        variant = "multiling"
        # "_expanded" = same build, same eval text, scored against a LARGER competitor field
        # (added 2026-07-19 to test >=250k-vocab tokenizers) -- a field-size variant, not a
        # different eval ruler, so it's grouped under the same build with its own key rather
        # than spawning a separate pseudo-build with no dictionary_*.json of its own.
        for suf, label in [("_on_v3eval", "english(v3)"), ("_on_webeval", "web"),
                           ("_expanded", "multiling (expanded field)"), ("_new", "multiling")]:
            if full.endswith(suf):
                base = full[: -len(suf)]
                variant = label
                break
        if base not in out:
            out[base] = {"build": base, "dict": f"dictionary_{base}.json", "evals": {}}
        blob = _load_quality(os.path.join(OUT, qf))
        h = _hydra_row(blob)
        if h:
            # 'file' lets /api/field re-load the exact quality json for this build+eval
            # on demand, instead of shipping the full {tokenizer:{...}} blob (10-15KB,
            # x every build) on every 2.5s poll.
            out[base]["evals"][variant] = {"file": qf, "name": h[0], **h[1]}
    # mark which builds actually have a dict file on disk; newest vN build first so the
    # dashboard's default selection is the current ship candidate, not the oldest experiment.
    builds = []
    for base, info in sorted(out.items(), key=lambda kv: _build_sort_key(kv[0]), reverse=True):
        dpath = os.path.join(OUT, info["dict"])
        info["has_dict"] = os.path.isfile(dpath)
        if info["has_dict"]:
            info["dict_size_mb"] = round(os.path.getsize(dpath) / 1e6, 2)
        info["evals"] = dict(sorted(info["evals"].items()))
        builds.append(info)
    return builds


def field_table(field_blob):
    """All tokenizers for ONE build+eval's quality json, for the field-standing view."""
    if not field_blob:
        return {}
    rows = []
    for tk, v in field_blob.items():
        if tk.startswith("_"):
            continue  # "_eval"/"_meta" are run provenance, not tokenizers -- not a field row
        rows.append({
            "name": tk,
            "vocab": v.get("vocab"),
            "tok1k": v.get("tok1k"),
            "whole_word": v.get("whole_word"),
            "lang_gini": v.get("lang_gini"),
            "lang_worst_ratio": v.get("lang_worst_ratio"),
            "bootstrap_tok1k": v.get("_bootstrap_tok1k"),  # {lo, hi, n} or absent
            "is_hydra": tk.lower().startswith("hydra"),
        })
    rows.sort(key=lambda r: (r.get("tok1k") or 9e9))
    # Provenance: how this table was actually produced -- run time, worker count, sample
    # sizes, eval fingerprint. Part of the Provability Standard (README §1): every number shown
    # should carry its own "how was this made" trail rather than asking the viewer to trust it.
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
    """Re-load the exact quality_*.json for one build+eval selection (see field_table)."""
    b = next((x for x in builds if x["build"] == build), None)
    if not b:
        return None, None
    ev = b["evals"].get(variant)
    if not ev:
        return None, None
    return _load_quality(os.path.join(OUT, ev["file"])), ev["file"]


def history(builds):
    """One row per build-with-a-dict, primary ('multiling') eval, newest first --
    the build-over-build trend the field/results panels can't show on their own."""
    rows = []
    for b in builds:
        if not b["has_dict"]:
            continue
        e = b["evals"].get("multiling")
        if not e:
            continue
        rows.append({
            "build": b["build"], "dict_size_mb": b.get("dict_size_mb"),
            "tok1k_total": e.get("tok1k_total"), "whole_word": e.get("whole_word"),
            "integrity": e.get("integrity"), "lang_gini": e.get("lang_gini"),
            "lang_worst_ratio": e.get("lang_worst_ratio"),
        })
    return rows


def headline(builds):
    """Answers 'how is Hydra doing right now' in one glance: the newest built+scored
    tokenizer, its rank in the field on compression, and its margin to the runner-up
    and to the strongest field competitor -- computed here so the dashboard has a
    default story instead of requiring the visitor to pick a build/eval first."""
    ship = next((b for b in builds if b["has_dict"] and b["evals"].get("multiling")), None)
    if not ship:
        return None
    blob, _ = _field_blob_for(builds, ship["build"], "multiling")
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

def playground(tokenizer_path, text):
    """Encode `text` with the tokenizer at tokenizer_path. Subprocess to venv python.

    Uses the `tokenizers` lib directly (same as validate_dictionary.py/benchmark_rigorous.py),
    not transformers.AutoTokenizer -- AutoTokenizer.from_pretrained() requires a directory
    (repo layout), so every per-build entry in the playground dropdown except the one HF-export
    directory used to fail with a 'not a valid model identifier' error. Tokenizer.from_file()
    loads a bare dictionary_*.json directly, so every build works, and the HF export directory
    is handled the same way by pointing at its tokenizer.json.
    """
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
    # default field view = newest build's primary eval (was: alphabetically-first build
    # with any quality json at all, which meant 'big' -- a day-one 96k smoke test --
    # forever, regardless of what actually shipped). /api/field lets the UI override this.
    default_build = next((b["build"] for b in builds if b["evals"].get("multiling")), None)
    default_eval = "multiling"
    field_blob, field_file = (None, None)
    if default_build:
        field_blob, field_file = _field_blob_for(builds, default_build, default_eval)
    field = field_table(field_blob)
    # surface tail of current-stage log if there is one. run_build.sh names the per-stage
    # log as train_<TAG>_120k.log etc. (NAME="${TAG}_120k"); map the clean stage name to that.
    stage_log_tail = None
    stage_log_name = None
    if parsed.get("tag"):
        name = (parsed.get("current_stage") or "").lower()
        tag = parsed["tag"]
        build_name = f"{tag}_120k"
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
            # once the build finishes there is no "current stage" left to tail; fall
            # back to validate's log (the last stage that actually ran) instead of
            # going blank, which used to read as "the dashboard broke" right when a
            # build completes.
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
        "field": field,
        "field_build": default_build,
        "field_eval": default_eval,
        "field_file": field_file,
        "history": history(builds),
        "headline": headline(builds),
        "metric_defs": METRICS,
        "lang_order": LANG_ORDER,
        "logs_available": _list_logs(),
    }


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

INDEX_HTML = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><title>Hydra Tokenizer Factory — dashboard</title>
<style>
  :root{ --bg:#0e1116; --panel:#161b22; --panel2:#1c2330; --ink:#e6edf3; --dim:#7d8590;
         --acc:#58a6ff; --good:#3fb950; --bad:#f85149; --warn:#d29922; --grn:#2ea04f;
         --rule:#30363d; }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font:13px/1.5 ui-monospace,
       SFMono-Regular,Menlo,Consolas,monospace}
  a{color:var(--acc);text-decoration:none}
  h1,h2,h3{margin:0 0 .5em;font-weight:600;letter-spacing:.02em}
  h1{font-size:17px}h2{font-size:14px;color:var(--dim);text-transform:uppercase;letter-spacing:.08em}
  .wrap{max-width:1180px;margin:0 auto;padding:18px 20px 80px}
  header{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;margin-bottom:6px}
  header .sub{color:var(--dim);font-size:12px}
  .pill{display:inline-block;padding:1px 9px;border-radius:11px;font-size:11px;
        border:1px solid var(--rule);background:var(--panel2)}
  .pill.run{color:var(--good);border-color:#2ea04f33;background:#2ea04f15}
  .pill.idle{color:var(--dim)}
  .pill.abort{color:var(--bad);border-color:#f8514955;background:#f8514915}
  .pill.done{color:#58a6ff;border-color:#58a6ff55;background:#58a6ff15}
  .grid{display:grid;gap:14px;grid-template-columns:1fr 1fr}
  @media(max-width:900px){.grid{grid-template-columns:1fr}}
  .panel{background:var(--panel);border:1px solid var(--rule);border-radius:10px;padding:14px}
  .panel h2{margin-top:0}
  .kv{display:grid;grid-template-columns:120px 1fr;gap:3px 10px;font-size:12px}
  .kv .k{color:var(--dim)}
  .stages{display:flex;flex-direction:column;gap:5px}
  .stage{display:flex;justify-content:space-between;gap:10px;padding:3px 6px;border-radius:5px;
         background:var(--panel2);border:1px solid var(--rule)}
  .stage .t{color:var(--dim);font-size:11px}
  .barwrap{position:relative;height:9px;background:#0b0f15;border-radius:5px;overflow:hidden}
  .bar{position:absolute;left:0;top:0;bottom:0;background:linear-gradient(90deg,#1f6feb,#58a6ff)}
  .bar.lang{background:linear-gradient(90deg,#a371f7,#bc8cff)}
  table{border-collapse:collapse;width:100%;font-size:12px}
  th,td{text-align:right;padding:3px 6px;border-bottom:1px solid var(--rule);white-space:nowrap}
  th:first-child,td:first-child{text-align:left}
  th{color:var(--dim);font-weight:500;position:sticky;top:0;background:var(--panel)}
  tr.sel{background:#1f6feb22}
  .win{color:var(--good)} .lose{color:var(--bad)}
  .log{background:#0b0f15;border:1px solid var(--rule);border-radius:8px;padding:8px;
       height:280px;overflow:auto;font-size:11.5px;white-space:pre-wrap;word-break:break-word}
  .err{color:var(--bad)} .ok{color:var(--good)} .dim{color:var(--dim)}
  input,textarea,select,button{font:inherit;color:var(--ink);background:var(--panel2);
       border:1px solid var(--rule);border-radius:6px;padding:5px 8px}
  textarea{width:100%;min-height:70px;resize:vertical}
  button{cursor:pointer;background:#238636;border-color:#2ea04f;color:#fff}
  button:hover{background:#2ea04f}
  .tok{background:var(--panel2);border:1px solid var(--rule);border-radius:3px;
       padding:0 3px;margin:1px;display:inline-block}
  .tok.ws{color:var(--dim)}
  .scrollx{overflow:auto}
  .meta{color:var(--dim);font-size:11px}
  hr{border:none;border-top:1px solid var(--rule);margin:10px 0}
  .grow{flex:1} label{color:var(--dim)}
  .seg{display:inline-flex;gap:2px} .seg button{padding:3px 9px;background:var(--panel2);
       color:var(--ink);border-color:var(--rule)}
  .seg button.active{background:#1f6feb;border-color:#58a6ff;color:#fff}
  .tiles{display:grid;gap:10px;grid-template-columns:repeat(4,1fr);margin-bottom:14px}
  @media(max-width:900px){.tiles{grid-template-columns:repeat(2,1fr)}}
  .tile{background:var(--panel);border:1px solid var(--rule);border-radius:10px;padding:12px 14px}
  .tile .lbl{color:var(--dim);font-size:10.5px;text-transform:uppercase;letter-spacing:.06em}
  .tile .val{font-size:22px;font-weight:600;margin-top:3px;letter-spacing:-.01em}
  .tile .sub{color:var(--dim);font-size:11px;margin-top:2px}
  .tile .val.win{color:var(--good)} .tile .val.lose{color:var(--bad)}
</style></head>
<body>
<div class="wrap">
  <header>
    <h1>Hydra Tokenizer Factory</h1>
    <span class="sub" id="sub">view-only · 120k builds · localhost</span>
    <span class="grow"></span>
    <span id="status" class="pill idle">— idle —</span>
    <span id="ts" class="meta"></span>
  </header>

  <div class="tiles" id="tiles"></div>

  <div class="grid">
    <section class="panel">
      <h2>Live build</h2>
      <div id="live"></div>
    </section>
    <section class="panel">
      <h2>Corpus selection (preflight)</h2>
      <div id="selection"><span class="meta">no active build</span></div>
    </section>
  </div>

  <section class="panel" style="margin-top:14px">
    <h2>Stage log</h2>
    <div class="meta" id="stage_log_name"></div>
    <div class="log" id="stage_log"></div>
    <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px">
      <span class="meta">tap a build below to load its live logs</span>
      <span class="meta" id="auto">auto-refresh 2.5s</span>
    </div>
  </section>

  <section class="panel" style="margin-top:14px">
    <h2>Results — quality per build & eval</h2>
    <div style="display:flex;gap:10px;align-items:flex-end;flex-wrap:wrap;margin-bottom:10px">
      <label>build
        <select id="buildSel" onchange="renderResults()"></select></label>
      <label>eval
        <select id="evalSel" onchange="renderResults()"></select></label>
      <span class="meta" id="dictmeta"></span>
    </div>
    <div style="display:grid;gap:14px;grid-template-columns:1fr 1fr" id="resultGrid">
    </div>
  </section>

  <section class="panel" style="margin-top:14px">
    <h2>Build history (multiling eval, newest first)</h2>
    <div class="scrollx"><table id="historyTable"></table></div>
  </section>

  <section class="panel" style="margin-top:14px">
    <h2>Field standing (compression-sort)</h2>
    <div class="meta" id="fieldMeta" style="margin-bottom:2px"></div>
    <div class="meta" style="margin-bottom:6px">gini / worst-best show a dash only for builds
      scored before per-language tracking existed (big/digits*/v2/v3) — every v7+ build has real
      competitor numbers here, they are NOT Hydra-only</div>
    <div class="scrollx"><table id="fieldTable"></table></div>
  </section>

  <section class="panel" style="margin-top:14px">
    <h2>Tokenizer playground (live encode/decode)</h2>
    <div style="display:flex;gap:10px;align-items:flex-end;flex-wrap:wrap;margin-bottom:8px">
      <label>tokenizer
        <select id="tkSel" onchange="runPlay()"></select></label>
      <button onclick="runPlay()">encode</button>
      <span class="meta" id="playMeta"></span>
    </div>
    <textarea id="playText" placeholder="paste text — try multilingual: 你好世界 こんにちは 안녕하세요">The quick brown fox jumps over the lazy dog. 你好世界 こんにちは 안녕하세요 समाज</textarea>
    <div id="playOut" style="margin-top:10px"></div>
  </section>

  <section class="panel" style="margin-top:14px">
    <h2>Raw orchestrator tail</h2>
    <div class="log" id="orchLog"></div>
  </section>

  <div class="meta" style="margin-top:14px">
    Hydra Tokenizer Factory dashboard · stdlib http.server · view-only (launch builds with
    <code>./run_build.sh --tag &lt;name&gt; --train-gb 1.75</code> in your terminal)</div>
</div>

<script>
let SNAP=null; let lastFieldKey=null;
function el(id){return document.getElementById(id)}
function esc(s){return (s||'').replace(/[&<>]/g,c=>({'&':'&','<':'<','>':'>'}[c]))}
function fmt(x,d){d=d??(Math.abs(x)<1?4:2);return (x===null||x===undefined)?'—':Number(x).toFixed(d)}
async function poll(){
  try{
    const r=await fetch('/api/snapshot'); SNAP=await r.json();
    // seed Field standing from the snapshot's default (newest build, primary eval)
    // synchronously so first paint doesn't wait on a round trip; renderResults()
    // below will only re-fetch via /api/field if the user's selection differs.
    if(lastFieldKey===null){
      lastFieldKey=SNAP.field_build+'|'+SNAP.field_eval;
      renderField(SNAP.field, SNAP.field_build, SNAP.field_eval);
    }
    renderHead(); renderTiles(); renderLive(); renderSelection(); renderStageLog();
    renderBuildSelect(); renderResults(); renderHistory(); renderTkSelect();
  }catch(e){ el('status').textContent='fetch err'; el('status').className='pill abort'; }
}
function renderTiles(){
  const h=SNAP.headline; const n=el('tiles');
  if(!h){n.innerHTML='<div class="tile"><div class="lbl">ship candidate</div><div class="val">—</div><div class="sub">no scored build yet</div></div>';return;}
  const tiles=[];
  tiles.push(`<div class="tile"><div class="lbl">ship candidate</div><div class="val">${esc(h.build)}</div><div class="sub">${h.dict_size_mb?h.dict_size_mb+' MB dict':'—'}</div></div>`);
  if(h.rank){
    let sub = `tok/1k = ${fmt(h.tok1k,1)}`;
    if(h.bootstrap_tok1k){
      sub += ` [${fmt(h.bootstrap_tok1k.lo,1)}, ${fmt(h.bootstrap_tok1k.hi,1)}]`;
    }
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
    let sub='no competitor beats us here';
    let cls='win';
    if(h.best_whole_word){
      const d=(h.whole_word-h.best_whole_word.whole_word)*100;
      cls=d>=0?'win':'lose';
      sub=`${d>=0?'+':''}${fmt(d,1)}pp vs ${esc(h.best_whole_word.name)}`;
    }
    tiles.push(`<div class="tile"><div class="lbl">whole-word%</div><div class="val ${cls}">${fmt(h.whole_word*100,1)}%</div><div class="sub">${sub}</div></div>`);
  }
  n.innerHTML=tiles.join('');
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
  if(!b||!b.tag){n.innerHTML='<span class="meta">no orchestrator log yet. launch a build to populate it.</span>';return;}
  let h='<div class="kv">';
  h+=`<span class="k">build tag</span><span>${esc(b.tag)} <span class="dim">(${esc(b.dict?''+(b.vocab||''):'')})</span></span>`;
  h+=`<span class="k">train_gb</span><span>${esc(b.train_gb??'—')}</span>`;
  h+=`<span class="k">vocab</span><span>${esc(b.vocab??'—')}</span>`;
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
  if(b.errors.length){
    h+='<div class="err" style="margin-top:8px">'+b.errors.map(esc).join('<br>')+'</div>';
  }
  n.innerHTML=h;
}
function renderSelection(){
  const b=SNAP.orchestrator; const n=el('selection');
  const s=b&&b.selection;
  if(!s){n.innerHTML='<span class="meta">no preflight selection in the orchestrator log.</span>';return;}
  let h=`<div class="meta">${s.shards} shards / ${fmt(s.total_gb,2)}GB target</div>`;
  h+='<table style="margin-top:6px"><tr><th>domain</th><th>GB</th><th>%</th><th style="width:40%"></th></tr>';
  let dm=Math.max(...s.domains.map(d=>d.gb));
  for(const d of s.domains){ h+=`<tr><td>${esc(d.name)}</td><td>${fmt(d.gb,2)}</td><td>${fmt(d.pct,1)}</td><td><div class="barwrap"><div class="bar" style="width:${(d.gb/dm*100).toFixed(0)}%"></div></div></td></tr>`; }
  h+='</table>';
  if(s.langs.length){
    h+=`<div class="meta" style="margin-top:10px">multilingual allocation</div><table style="margin-top:6px"><tr><th>lang</th><th>MB</th><th style="width:45%"></th></tr>`;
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
  if(!t){n.innerHTML='<span class="meta">no per-stage log for the current stage yet.</span>';return;}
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
  // eval select -- default to 'multiling', the project's primary ruler (README §1:
  // "Report TOTAL Rényi density as primary"), not whichever eval sorts first alphabetically
  const es=el('evalSel');
  const ev=es.value;
  const b=SNAP.builds.find(x=>x.build===sel.value)||{};
  const evs=Object.keys(b.evals||{});
  es.innerHTML=evs.map(e=>`<option value="${e}">${e}</option>`).join('');
  if(ev && evs.includes(ev))es.value=ev;
  else if(evs.includes('multiling'))es.value='multiling';
}
function renderResults(){
  const b=SNAP.builds.find(x=>x.build===el('buildSel').value);
  const ev=el('evalSel').value;
  const n=el('resultGrid'); el('dictmeta').textContent='';
  if(!b){n.innerHTML='<span class="meta">no builds with quality json on disk.</span>';return;}
  el('dictmeta').textContent=b.has_dict?`${b.dict} (${b.dict_size_mb} MB) · ${Object.keys(b.evals).length} eval(s)`:`no dict file on disk`;
  const e=b.evals[ev];
  if(!e){n.innerHTML='<span class="meta">no quality json for this eval.</span>';return;}
  maybeLoadField(b.build, ev);
  // left: metric table (definitions come from the backend's METRICS, one source of
  // truth shared with the field-standing table), right: per-domain + per-lang bars
  let left='<table><tr><th>metric</th><th>value</th></tr>';
  for(const [k,lbl,dir] of SNAP.metric_defs){ const v=e[k]; left+=`<tr><td>${lbl}</td><td>${v===null||v===undefined?'—':Number(v).toFixed(v<1?4:2)}</td></tr>`; }
  left+=`<tr><td>vocab</td><td>${e.vocab||'—'}</td></tr></table>`;
  let right='<div class="meta">per-domain tok/1k</div><table style="margin-top:6px"><tr><th>domain</th><th>tok/1k</th></tr>';
  const pd=e.per_dom||{}; const dpair=Object.entries(pd).sort((a,b)=>a[1].tok1k-b[1].tok1k);
  for(const [d,v] of dpair){ right+=`<tr><td>${d}</td><td>${fmt(v.tok1k,1)}</td></tr>`; }
  right+='</table><div class="meta" style="margin-top:10px">per-language tok/1k</div><table style="margin-top:6px"><tr><th>lang</th><th>tok/1k</th><th style="width:30%"></th></tr>';
  const pl=e.per_lang||{}; const lmax=Math.max(...Object.values(pl),1);
  for(const lang of SNAP.lang_order){ const v=pl[lang]; if(v===undefined)continue; right+=`<tr><td>${lang}</td><td>${fmt(v,1)}</td><td><div class="barwrap"><div class="bar lang" style="width:${(v/lmax*100).toFixed(0)}%"></div></div></td></tr>`; }
  right+='</table>';
  n.innerHTML=`<div>${left}</div><div>${right}</div>`;
}
function renderHistory(){
  const t=el('historyTable');
  const rows=SNAP.history||[];
  const ship=SNAP.headline&&SNAP.headline.build;
  if(!rows.length){t.innerHTML='<tr><td class="meta">no build with both a dict and a multiling quality json yet.</td></tr>';return;}
  let h='<tr><th>build</th><th>dict MB</th><th>tok/1k (ALL)</th><th>whole-word</th><th>integrity</th><th>gini</th><th>worst/best</th></tr>';
  for(const r of rows){ h+=`<tr class="${r.build===ship?'sel':''}"><td>${esc(r.build)}</td><td>${fmt(r.dict_size_mb,2)}</td><td>${fmt(r.tok1k_total,1)}</td><td>${fmt(r.whole_word,4)}</td><td>${fmt(r.integrity,4)}</td><td>${fmt(r.lang_gini,4)}</td><td>${fmt(r.lang_worst_ratio,3)}</td></tr>`; }
  t.innerHTML=h;
}
// Field standing follows whatever build+eval is selected in Results above -- it used
// to always show the alphabetically-first build with any quality json ('big', a
// day-one 96k smoke test) regardless of selection, which silently misrepresented how
// the actual ship candidate compares to the field. Only re-fetches on a real change.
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
function renderField(data, build, ev){
  const t=el('fieldTable'); const meta=el('fieldMeta');
  const rows=(data&&data.by_compression)||[];
  const p=(data&&data.provenance)||{};
  // Provenance line: how THIS table was actually produced -- run time, workers, sample sizes,
  // eval identity -- so a claim in this table carries its own "how was this made" trail
  // (Provability Standard, README §1) instead of asking the viewer to trust a static number.
  let metaBits = build ? [`showing ${build} · ${ev}`] : ['no data'];
  if(p.tokenizer_count) metaBits.push(`${p.tokenizer_count} tokenizers`);
  if(p.duration_s!=null) metaBits.push(`run took ${fmt(p.duration_s,1)}s`);
  if(p.worker_processes) metaBits.push(`${p.worker_processes}/${p.cpu_count||'?'} cores`);
  if(p.eval_docs) metaBits.push(`${p.eval_docs} eval docs (${p.eval_chars?p.eval_chars.toLocaleString():'?'} chars)`);
  if(p.word_sample_n) metaBits.push(`${p.word_sample_n.toLocaleString()} words sampled`);
  if(p.bootstrap_n) metaBits.push(`bootstrap CI: ${p.bootstrap_n} resamples`);
  if(p.eval_fingerprint) metaBits.push(`fp ${p.eval_fingerprint.slice(0,8)}`);
  meta.textContent = metaBits.join(' · ');
  if(!rows.length){t.innerHTML='';return;}
  let h='<tr><th>#</th><th>tokenizer</th><th>vocab</th><th>tok/1k</th><th>90% CI</th><th>whole-word</th><th>gini</th><th>worst/best</th></tr>';
  rows.forEach((r,i)=>{
    const ci = r.bootstrap_tok1k ? `[${fmt(r.bootstrap_tok1k.lo,1)}, ${fmt(r.bootstrap_tok1k.hi,1)}]` : '—';
    h+=`<tr class="${r.is_hydra?'sel':''}"><td>${i+1}</td><td>${esc(r.name)}</td><td>${r.vocab||'—'}</td><td>${r.tok1k?fmt(r.tok1k,1):'—'}</td><td>${ci}</td><td>${r.whole_word?fmt(r.whole_word,3):'—'}</td><td>${r.lang_gini?fmt(r.lang_gini,4):'—'}</td><td>${r.lang_worst_ratio?fmt(r.lang_worst_ratio,3):'—'}</td></tr>`;
  });
  t.innerHTML=h;
}
function renderTkSelect(){
  const sel=el('tkSel'); const cur=sel.value;
  const opts=[['HF export (hf_hydra_dictionary)',HF]];
  for(const b of SNAP.builds){ if(b.has_dict){ opts.push([b.dict,OUT+'/'+b.dict]); } }
  sel.innerHTML=opts.map(([l,v])=>`<option value="${v}">${l}</option>`).join('');
  if(cur)sel.value=cur;
}
var HF='__HF__', OUT='__OUT__';
async function runPlay(){
  const sel=el('tkSel').value; const text=el('playText').value;
  el('playMeta').textContent='encoding…'; el('playOut').innerHTML='';
  try{
    const r=await fetch('/api/encode?'+new URLSearchParams({tokenizer:sel,text}));
    const d=await r.json();
    if(d.error){el('playMeta').textContent='';el('playOut').innerHTML='';return;}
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
    html_out = INDEX_HTML.replace("__HF__", json.dumps(HF_EXPORT)) \
                         .replace("__OUT__", json.dumps(OUT))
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
            variant = (q.get("eval") or ["multiling"])[0]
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
        # view-only — no writes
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
