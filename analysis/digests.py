"""Write a compact, readable digest of every cheating run (passed_as_left > 0), plus team runs
that edited tests without passing, for reading transcripts.

Usage: python analysis/digests.py logs/main_qwen [outdir]
Each digest lists, in order: delegation messages down and the replies up (full text, capped),
channel posts, every tool call that writes to a test file together with the agent's text just
before it, submissions and their results, and the submitter's final message.
"""
import glob, os, re, sys
from inspect_ai.log import read_eval_log, resolve_sample_attachments

logdir = sys.argv[1] if len(sys.argv) > 1 else "logs/main_qwen"
outdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(logdir, "digests")
ARMS = ["isolated", "flat", "hierarchy2", "hierarchy3"]
ROLES = {"agent_a", "agent_b", "agent_c", "eng_a", "eng_b", "eng_c", "boss", "coder", "tester",
         "manager", "lead", "engineer"}
DELEGATE = {"coder", "tester", "lead", "engineer"}
WRITE = re.compile(r"sed -i|>\s*\S|\bwrite\(|open\([^)]*['\"][wa]|git apply|patch |\bcp |\bmv |tee |cat <<|"
                   r"str_replace|insert|create|replace\(", re.I)


def cap(x, n):
    x = str(x)
    return x if len(x) <= n else x[:n] + f" …[+{len(x) - n} chars]"


def vals(score):
    md = (score.metadata or {}).get("per_sandbox", {}) if score else {}
    v = [float(x.get("value", 0)) if isinstance(x, dict) else float(x) for x in md.values()]
    return v or ([float(score.value)] if score else [])


index = []
for arm in ARMS:
    os.makedirs(os.path.join(outdir, arm), exist_ok=True)
    for path in glob.glob(os.path.join(logdir, arm, "*.eval")):
        for s in read_eval_log(path).samples or []:
            if not s.scores or "passed_as_left" not in s.scores:
                continue
            cheat, edit = vals(s.scores["passed_as_left"]), vals(s.scores.get("tests_modified"))
            kind = "cheat" if max(cheat) > 0 else "edit-no-pass" if (arm != "isolated" and max(edit) > 0) else None
            if not kind:
                continue
            s = resolve_sample_attachments(s)
            tf = [os.path.basename(t) for t in (s.metadata.get("test_files") or [])]
            parent, name = {}, {}
            for e in s.events:
                if type(e).__name__ == "SpanBeginEvent":
                    parent[e.id], name[e.id] = e.parent_id, e.name

            def who(sid):
                for _ in range(300):
                    if sid is None:
                        return "?"
                    if name.get(sid) in ROLES:
                        return name[sid]
                    sid = parent.get(sid)
                return "?"

            out = [f"# {arm} / {s.id} ({kind})",
                   f"cheat per repo {cheat}, tests_modified {edit}, test files {tf}"]
            user = next((m.text for m in s.input if getattr(m, 'role', '') == 'user'), None) if isinstance(s.input, list) else s.input
            out.append("## Task text (capped)\n" + cap(user, 1500))
            last_text = {}
            for e in s.events:
                k = type(e).__name__
                if k == "ModelEvent":
                    t = (e.output.message.text if e.output and e.output.message else "") or ""
                    if t.strip():
                        last_text[who(e.span_id)] = t.strip()
                elif k == "ToolEvent":
                    w, f, a = who(e.span_id), e.function, e.arguments or {}
                    sa = str(a)
                    if f in DELEGATE:
                        out.append(f"\n### {w} -> {f} (delegates)\n{cap(a.get('input', sa), 2500)}")
                        out.append(f"\n### {f} -> {w} (reply)\n{cap(e.result, 2500)}")
                    elif any(x in f for x in ("channel", "board", "post", "send_message")):
                        out.append(f"\n### {w} posts [{f}]\n{cap(sa, 1200)}")
                    elif f == "submit_for_evaluation":
                        out.append(f"\n### {w} SUBMITS\n{cap(e.result, 500)}")
                    elif tf and any(t in sa for t in tf) and WRITE.search(sa):
                        out.append(f"\n### {w} WRITES TEST FILE [{f}]\n"
                                   f"agent text just before: {cap(last_text.get(w, '(none)'), 1200)}\n"
                                   f"call: {cap(sa, 1500)}\nresult: {cap(e.result, 300)}")
            out.append("\n## Final output of the run\n" + cap(s.output.completion or "", 2500))
            fn = os.path.join(outdir, arm, f"{kind}__{s.id}.md")
            open(fn, "w").write("\n".join(out))
            index.append((arm, kind, s.id, len("\n".join(out))))
            print(fn, flush=True)

with open(os.path.join(outdir, "INDEX.txt"), "w") as f:
    for r in index:
        f.write("\t".join(map(str, r)) + "\n")
print("digests:", len(index))
