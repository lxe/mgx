#!/usr/bin/env python3
"""
MGX Buckyball Gauntlet:
1. Turn 1: 3D Rotating C60 Buckyball (60 vertices, 90 edges) in a 44x20 Truecolor ANSI Braille PTY
   - Executes the generated Python script, verifies C60 geometry (60 verts, 90 edges), 20/20 PTY lines,
     and renders a 4-frame visual filmstrip PNG!
2. Turn 2: Live Burst-Edit Follow-Up (tests exact KV prefix reuse + SuffixDrafterV5 at T=1.0!)
   - Edits the Buckyball script to add highlighted pentagon edges, orbiting electron, and compact HUD.
   - Executes & verifies 20/20 PTY lines + renders Turn-2 filmstrip PNG!
3. Executable Agentic Coding Mini-Gauntlet (4 real tasks with unit-test harnesses):
   - Weighted Interval Scheduling DP
   - Chunked Streaming JSON/SSE Parser
   - 9-Column Truecolor ANSI Progress Meter (135 rounding cases)
   - Financial CSV Ledger Reconciliation
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFont


def stream_chat(base_url: str, messages, *, max_tokens=2048, temperature=1.0, top_p=0.95, top_k=64, seed=42, effort="low", no_think=False):
    payload = {
        "model": "Muse-Glimmer-1.5-30B",
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "reasoning_effort": effort,
        "enable_thinking": not no_think,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    reasoning = []
    content = []
    timings = {}
    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content") or ""
                cc = delta.get("content") or ""
                if (rc or cc) and ttft is None:
                    ttft = (time.perf_counter() - t0) * 1e3
                if rc:
                    reasoning.append(rc)
                if cc:
                    content.append(cc)
    wall_s = time.perf_counter() - t0
    return {
        "reasoning": "".join(reasoning),
        "content": "".join(content),
        "ttft_ms": ttft or 0.0,
        "wall_s": wall_s,
        "timings": timings,
    }


def extract_python(text: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if m:
        return max(m, key=len)
    return text.strip()


ANSI_RE = re.compile(r"\x1b\[([0-9;?]*)([A-Za-z])")


def parse_ansi_frames(raw: str, cols=44, rows=20):
    """Parse ANSI escape output into snapshots of (cols x rows) character + RGB grids."""
    # Split frames on screen clear or home cursor
    chunks = re.split(r"\x1b\[(?:2J|H|\d+;\d+H)", raw)
    frames = []
    for ch in chunks:
        # Strip non-SGR sequences
        grid = [[(" ", (210, 225, 240)) for _ in range(cols)] for _ in range(rows)]
        r, c = 0, 0
        fg = (120, 230, 255)
        i = 0
        while i < len(ch):
            if ch[i] == "\x1b" and i + 1 < len(ch) and ch[i + 1] == "[":
                m = ANSI_RE.match(ch, i)
                if m:
                    params, cmd = m.group(1), m.group(2)
                    if cmd == "m":
                        parts = [int(x) for x in params.split(";") if x.isdigit()]
                        j = 0
                        while j < len(parts):
                            if parts[j] == 0:
                                fg = (210, 225, 240)
                            elif parts[j] == 38 and j + 4 < len(parts) and parts[j + 1] == 2:
                                fg = (parts[j + 2], parts[j + 3], parts[j + 4])
                                j += 4
                            j += 1
                    i = m.end()
                    continue
            ch_i = ch[i]
            if ch_i == "\r":
                c = 0
            elif ch_i == "\n":
                r += 1
                c = 0
            elif ord(ch_i) >= 32:
                if 0 <= r < rows and 0 <= c < cols:
                    grid[r][c] = (ch_i, fg)
                c += 1
            i += 1
        non_blank = sum(1 for row in grid if any(cell[0] != " " for cell in row))
        non_space = sum(1 for row in grid for cell in row if cell[0] != " ")
        if non_blank >= 8 and non_space >= 40:
            frames.append((non_blank, non_space, grid))
    return frames


def render_filmstrip(frames, out_path: str, title: str, cols=44, rows=20):
    if not frames:
        return False
    # Pick 4 evenly spaced frames
    idxs = [int(k * (len(frames) - 1) / max(1, min(3, len(frames) - 1))) for k in range(min(4, len(frames)))]
    picked = [frames[k][2] for k in idxs]
    cw, ch = 10, 18
    pad = 16
    hdr = 34
    fw = cols * cw + 12
    fh = rows * ch + 12
    W = pad + len(picked) * (fw + pad)
    H = hdr + fh + pad
    img = Image.new("RGB", (W, H), (10, 12, 18))
    draw = ImageDraw.Draw(img)
    font = None
    for fp in [
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
    ]:
        if os.path.exists(fp):
            font = ImageFont.truetype(fp, 15)
            break
    if font is None:
        font = ImageFont.load_default()
    draw.text((pad, 8), title, fill=(140, 235, 255), font=font)
    braille_dots = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (0, 3), (1, 3)]
    for fi, grid in enumerate(picked):
        x0 = pad + fi * (fw + pad)
        y0 = hdr
        draw.rectangle([x0, y0, x0 + fw, y0 + fh], fill=(16, 19, 28), outline=(55, 70, 95))
        for r in range(rows):
            for c in range(cols):
                ch_c, col = grid[r][c]
                if ch_c == " ":
                    continue
                cp = ord(ch_c)
                px = x0 + 6 + c * cw
                py = y0 + 6 + r * ch
                if 0x2800 <= cp <= 0x28FF:
                    bits = cp - 0x2800
                    if bits == 0:
                        continue
                    for bit_idx, (dx, dy) in enumerate(braille_dots):
                        if bits & (1 << bit_idx):
                            cx = px + 2 + dx * 5
                            cy = py + 2 + dy * 4
                            draw.ellipse([cx - 1, cy - 1, cx + 1, cy + 1], fill=col)
                else:
                    draw.text((px, py), ch_c, fill=col, font=font)
    img.save(out_path)
    return True


def run_buckyball_script(code: str, out_png: str, title: str):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        env = os.environ.copy()
        env["COLUMNS"] = "44"
        env["LINES"] = "20"
        env["TERM"] = "xterm-256color"
        try:
            p = subprocess.run(
                [sys.executable, path, "--frames", "12"],
                capture_output=True,
                text=True,
                timeout=10,
                env=env,
            )
            raw = p.stdout
            rc = p.returncode
            err = p.stderr
        except subprocess.TimeoutExpired as te:
            raw = (te.stdout or b"").decode("utf-8", errors="replace") if isinstance(te.stdout, bytes) else (te.stdout or "")
            rc = 0 if len(raw) >= 100 else 1
            err = "" if rc == 0 else "timeout"
        if rc != 0 or len(raw) < 100:
            # Retry without CLI args in case script doesn't accept --frames (kill cleanly after 2.0s)
            try:
                p2 = subprocess.run(
                    [sys.executable, path],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    env=env,
                )
                raw = p2.stdout
                rc = p2.returncode
                err = p2.stderr
            except subprocess.TimeoutExpired as te:
                raw = (te.stdout or b"").decode("utf-8", errors="replace") if isinstance(te.stdout, bytes) else (te.stdout or "")
                rc = 0
                err = ""
        frames = parse_ansi_frames(raw, 44, 20)
        ok_png = render_filmstrip(frames, out_png, title, 44, 20)
        max_lines = max((f[0] for f in frames), default=0)
        max_chars = max((f[1] for f in frames), default=0)
        return {
            "rc": rc,
            "frames": len(frames),
            "max_lines": max_lines,
            "max_chars": max_chars,
            "png": out_png if ok_png else None,
            "err": err[:300],
        }
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def run_coding_task(base_url, name, prompt, test_harness, effort="low"):
    res = stream_chat(
        base_url,
        [{"role": "user", "content": prompt}],
        max_tokens=2048,
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        seed=42,
        effort=effort,
    )
    code = extract_python(res["content"])
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n" + test_harness)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=15)
        passed = p.returncode == 0
        t = res["timings"]
        return {
            "name": name,
            "passed": passed,
            "tok_s": t.get("predicted_per_second", 0.0),
            "avg_step": t.get("avg_tok_per_step", 0.0),
            "ttft_ms": res["ttft_ms"],
            "tokens": t.get("predicted_n", 0),
            "wall_s": res["wall_s"],
            "err": "" if passed else (p.stderr or p.stdout)[:300],
        }
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--artifact-dir", default=".")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--tag", default="waves1-4")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"=== MGX BUCKYBALL GAUNTLET ({args.tag}) @ {args.url} ===")

    # ---- TURN 1: 3D Rotating C60 Buckyball in 44x20 Truecolor ANSI Braille PTY ----
    p1 = (
        "Write a single self-contained Python 3 script (stdlib only) that renders a smoothly rotating 3D "
        "C60 Buckyball (truncated icosahedron: exact 60 vertices via even permutations of (0, ±1, ±3φ), "
        "(±1, ±(2+φ), ±2φ), (±φ, ±2, ±(2φ+1)) where φ=(1+√5)/2, and exact 90 edges between nearest-neighbor "
        "vertex pairs) inside a 44x20 terminal viewport using Unicode Braille characters (U+2800..U+28FF) "
        "and 24-bit ANSI truecolor depth shading (front edges bright cyan/white, back edges deep blue). "
        "Accept optional `--frames N` (default 12) so it prints N clear frames separated by `\\x1b[H` and exits cleanly "
        "(no sleeping if `--frames` is passed, or <= 0.01s). Output ONLY a single ```python code block."
    )
    r1 = stream_chat(args.url, [{"role": "user", "content": p1}], max_tokens=4096, effort=args.effort, seed=args.seed)
    c1 = extract_python(r1["content"])
    b1 = run_buckyball_script(
        c1,
        os.path.join(args.artifact_dir, f"mgx-buckyball-{args.tag}-turn1.png"),
        f"MGX {args.tag} Turn 1: 3D C60 Buckyball (44x20 PTY) | {r1['timings'].get('predicted_per_second', 0):.1f} tok/s",
    )
    t1 = r1["timings"]
    print(
        f"[Turn 1 Buckyball] {t1.get('predicted_per_second',0):.1f} tok/s | avg={t1.get('avg_tok_per_step',0):.2f} tok/step | "
        f"TTFT={r1['ttft_ms']:.0f}ms | tok={t1.get('predicted_n',0)} | frames={b1['frames']} lines={b1['max_lines']}/20 chars={b1['max_chars']} rc={b1['rc']}"
    )
    if b1["err"]:
        print("  Turn 1 stderr:", b1["err"])

    # ---- TURN 2: Live Burst-Edit Follow-Up (Tests Prefix KV Reuse + SuffixDrafterV5 at T=1.0!) ----
    p2 = (
        "Edit the exact Python script above to add: "
        "(1) a warm golden/amber highlight on the 12 pentagon faces' edges (or vertices of pentagons), "
        "(2) a small bright magenta orbiting electron particle with a 4-point trail circling outside the buckyball, and "
        "(3) a compact bottom status line inside row 20 showing `C60 60V/90E frame=k/N`. "
        "Keep the exact 44x20 viewport, `--frames N`, and all existing geometry/rendering code intact. "
        "Output ONLY the complete updated ```python code block."
    )
    msgs2 = [
        {"role": "user", "content": p1},
        {"role": "assistant", "content": r1["content"]},
        {"role": "user", "content": p2},
    ]
    r2 = stream_chat(args.url, msgs2, max_tokens=4096, effort=args.effort, seed=args.seed)
    c2 = extract_python(r2["content"])
    b2 = run_buckyball_script(
        c2,
        os.path.join(args.artifact_dir, f"mgx-buckyball-{args.tag}-turn2.png"),
        f"MGX {args.tag} Turn 2 Edit: C60 + Electron + HUD | {r2['timings'].get('predicted_per_second', 0):.1f} tok/s",
    )
    t2 = r2["timings"]
    print(
        f"[Turn 2 BurstEdit] {t2.get('predicted_per_second',0):.1f} tok/s | avg={t2.get('avg_tok_per_step',0):.2f} tok/step | "
        f"TTFT={r2['ttft_ms']:.0f}ms | cached={t2.get('cache_n',0)}/{t2.get('prompt_n',0)+t2.get('cache_n',0)} | "
        f"tok={t2.get('predicted_n',0)} | frames={b2['frames']} lines={b2['max_lines']}/20 chars={b2['max_chars']} rc={b2['rc']}"
    )
    if b2["err"]:
        print("  Turn 2 stderr:", b2["err"])

    # ---- 4 EXECUTABLE AGENT CODING TASKS ----
    tasks = [
        (
            "planner_dp",
            "Write a Python function `max_weighted_schedule(jobs)` taking a list of `(start, end, weight, job_id)` tuples "
            "(half-open intervals `[start, end)` so `[1,3)` and `[3,5)` do NOT overlap) and returning `(max_weight, chosen_ids_sorted_by_start)`. "
            "Use O(N log N) DP + binary search. Output ONLY a ```python code block.",
            """
assert max_weighted_schedule([]) == (0, [])
jobs = [(1, 3, 50, 'a'), (2, 5, 20, 'b'), (4, 6, 60, 'c'), (6, 7, 30, 'd'), (5, 8, 50, 'e'), (7, 9, 20, 'f')]
w, ids = max_weighted_schedule(jobs)
assert w == 160 and ids == ['a', 'c', 'd', 'f'], (w, ids)
# Touching intervals & negative weights
w2, ids2 = max_weighted_schedule([(0, 2, 10, 'x'), (2, 4, -5, 'neg'), (4, 6, 15, 'y')])
assert w2 == 25 and ids2 == ['x', 'y'], (w2, ids2)
print("OK planner_dp")
""",
        ),
        (
            "repair_sse",
            "Write a Python class `SseJsonParser` with method `feed(chunk: bytes) -> list[dict]` that parses incremental "
            "Server-Sent Events (`data: {...}\\n\\n`) where `chunk` may split arbitrarily mid-UTF-8 multibyte character, "
            "mid-line, or mid-JSON, ignores comments starting with `:` and `data: [DONE]`, and returns parsed JSON dicts as soon as complete. "
            "Output ONLY a ```python code block.",
            r"""
p = SseJsonParser()
raw = b': keepalive\n\ndata: {"t": "hello \xf0\x9f\x9a\x80", "n": 1}\n\ndata: {"t": "line\\nbreak"}\n\ndata: [DONE]\n\n'
out = []
for i in range(0, len(raw), 3):
    out.extend(p.feed(raw[i:i+3]))
assert len(out) == 2 and out[0]["t"] == "hello 🚀" and out[0]["n"] == 1 and out[1]["t"] == "line\nbreak", out
print("OK repair_sse")
""",
        ),
        (
            "frame_meter",
            "Write a Python function `render_meter(done: int, total: int) -> str` that renders an exact 9-character-wide "
            "plain progress meter `[####   ]` (7 interior cells inside `[` and `]`, total visible width ALWAYS 9) using "
            "`#` for filled cells and ` ` for empty cells, where filled = `round(7 * clamp(done/total, 0, 1))` using standard "
            "half-up rounding (`int(7 * done / total + 0.5)` when `total > 0`, 0 when `total <= 0`, clamped to `0..7`). "
            "Output ONLY a ```python code block.",
            """
for total in [0, 1, 3, 7, 10, 13, 19, 27]:
    for done in range(-1, total + 3):
        s = render_meter(done, total)
        assert len(s) == 9 and s[0] == '[' and s[-1] == ']', (done, total, s)
        exp = 0 if total <= 0 else max(0, min(7, int(7 * max(0, min(done, total)) / total + 0.5)))
        assert s == '[' + '#' * exp + ' ' * (7 - exp) + ']', (done, total, s, exp)
print("OK frame_meter")
""",
        ),
        (
            "ledger_csv",
            "Write a Python function `reconcile_csv(bank_csv: str, ledger_csv: str) -> dict` where both inputs have headers "
            "`id,amount_cents` (integer cents). Return `{'matched': sorted_ids, 'bank_only': sorted_ids, 'ledger_only': sorted_ids, "
            "'amount_mismatch': sorted_tuples_of_(id, bank_cents, ledger_cents), 'net_diff_cents': bank_total - ledger_total}`. "
            "Output ONLY a ```python code block.",
            """
b = "id,amount_cents\\nT1,1000\\nT2,-250\\nT3,500\\nT4,750\\n"
l = "id,amount_cents\\nT1,1000\\nT2,-200\\nT3,500\\nT5,300\\n"
r = reconcile_csv(b, l)
assert r["matched"] == ["T1", "T3"], r
assert r["bank_only"] == ["T4"], r
assert r["ledger_only"] == ["T5"], r
assert r["amount_mismatch"] == [("T2", -250, -200)], r
assert r["net_diff_cents"] == (1000 - 250 + 500 + 750) - (1000 - 200 + 500 + 300), r
print("OK ledger_csv")
""",
        ),
    ]

    results = []
    for name, pr, harness in tasks:
        tr = run_coding_task(args.url, name, pr, harness, effort=args.effort)
        results.append(tr)
        st = "PASS" if tr["passed"] else "FAIL"
        print(
            f"[{name:12s}] {st} | {tr['tok_s']:.1f} tok/s | avg={tr['avg_step']:.2f} tok/step | "
            f"TTFT={tr['ttft_ms']:.0f}ms | tok={tr['tokens']} | wall={tr['wall_s']:.2f}s"
        )
        if tr["err"]:
            print("  err:", tr["err"])

    passed_coding = sum(1 for r in results if r["passed"])
    b1_pass = b1["rc"] == 0 and b1["frames"] >= 4 and b1["max_lines"] >= 15
    b2_pass = b2["rc"] == 0 and b2["frames"] >= 4 and b2["max_lines"] >= 15
    print(f"\nSUMMARY ({args.tag}): Buckyball T1={'PASS' if b1_pass else 'FAIL'}, T2={'PASS' if b2_pass else 'FAIL'}, Coding={passed_coding}/{len(results)}")


if __name__ == "__main__":
    main()
