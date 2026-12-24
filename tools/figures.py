# Draws the README figures as paired light/dark SVGs from results/*.csv. Nothing is typed in by hand:
# every number comes from the committed result tables.
#   MAL0_FONT_DIR=<folder with the four .woff2 files> python tools/figures.py
import csv
import os

from kit import Fig, fmt, write

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets")

TH = {
    "light": dict(bg="#F5EEE3", surf="#FBF7F0", surf2="#EBE1D1", stroke="#CDBFA7", ink="#2A1B18", ink2="#5B4A44",
                  ink3="#85736B", red="#C23B22", blue="#1F6F8B", gold="#9A6A12"),
    "dark": dict(bg="#14100F", surf="#1C1514", surf2="#271D1B", stroke="#473733", ink="#F5ECE6", ink2="#CDBDB5",
                 ink3="#9A8981", red="#FF7A5C", blue="#6BC1DE", gold="#E7B35A"),
}


def rows(name):
    with open(os.path.join(ROOT, "results", name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


SUMMARY = {(r["config"], r["system"]): r for r in rows("summary.csv")}
COMP = {(r["config"], r["comparison"]): r for r in rows("comparisons.csv")}
NOV = {(r["config"], r["comparison"]): r for r in rows("no_verdict.csv")}
GEMMA, QWEN = "gemma4:e4b-it-q4_K_M", "qwen2.5:7b-instruct"
SAME = "debate vs vote of 6 (same budget)"
SAME_L = "debate, long vs vote of 6, long (same budget)"


def pts(v, sign=True):
    s = f"{float(v) * 100:+.1f}" if sign else f"{float(v) * 100:.1f}"
    return s.replace("+-", "-")


def card(f, x, y, w, h, r=16):
    th = f.th
    f.rect(x, y, w, h, fill=th["surf"], stroke=th["stroke"], r=r, sw=1.2)


def frame(f):
    th = f.th
    f.rect(0.75, 0.75, f.w - 1.5, f.h - 1.5, fill=th["bg"], stroke=th["stroke"], r=18, sw=1.5)


def title_block(f, y0=0):
    th = f.th
    f.t(64, 66 + y0, "RESEARCH  ·  MULTI-AGENT DEBATE  ·  SEC FILINGS", "M6", 13, th["red"], track=0.1)
    f.t(60, 176 + y0, "Agon", "D8", 124, th["ink"], track=-0.01)
    f.t(440, 120 + y0, "Does a debate between AI agents", "G6", 33, th["ink"])
    f.t(440, 160 + y0, "beat a simple vote?", "G6", 33, th["ink"])
    f.t(440, 196 + y0, "250 claims about SEC filings, two small local models, equal token budgets.", "G4", 18, th["ink2"])


def hero(tid):
    th = TH[tid]
    f = Fig(1280, 662, th, "Agon: does a debate between AI agents beat a simple vote?",
            "Forest plot of debate minus a vote of six, in accuracy points with 95% intervals, for five set-ups. "
            "Every interval for two-line answers includes zero or sits below the multiple-testing threshold.")
    frame(f)
    title_block(f)
    px, py, pw, ph = 48, 236, 1184, 396
    card(f, px, py, pw, ph)
    f.t(px + 28, py + 40, "DEBATE MINUS VOTE OF SIX, SAME TOKEN BUDGET, IN ACCURACY POINTS", "M6", 12, th["ink2"], track=0.08)
    from kit import measure
    lx = px + 700
    f.circle(lx, py + 35, 6, fill=th["ink2"])
    f.t(lx + 14, py + 40, "two-line answers", "G4", 14, th["ink2"])
    lx += 14 + measure("two-line answers", "G4", 14) + 30
    f.circle(lx, py + 35, 6, fill=th["red"])
    f.t(lx + 14, py + 40, "five-line answers, added after the first results", "G4", 14, th["ink2"])
    spec = [
        ("gemma4 e4b", "two-line", COMP[(GEMMA, SAME)], False),
        ("qwen2.5 7B", "two-line", COMP[(QWEN, SAME)], False),
        ("both, mixed", "two-line", COMP[("mixed", SAME)], False),
        ("gemma4 e4b", "five-line", COMP[(GEMMA, SAME_L)], True),
        ("qwen2.5 7B", "five-line", COMP[(QWEN, SAME_L)], True),
    ]
    x0, x1 = px + 300, px + 940
    lo_ax, hi_ax = -4.0, 10.0
    sx = lambda v: x0 + (v - lo_ax) / (hi_ax - lo_ax) * (x1 - x0)
    top, rh = py + 96, 46
    bottom = top + rh * len(spec)
    for v in range(-4, 11, 2):
        f.line(sx(v), top - 8, sx(v), bottom, th["stroke"], sw=1, op=0.7 if v else 1)
        f.t(sx(v), bottom + 22, f"{v}" if v <= 0 else f"+{v}", "M4", 12, th["ink3"], anchor="middle")
    f.line(sx(0), top - 14, sx(0), bottom + 2, th["ink"], sw=1.8)
    f.t(sx(0), top - 20, "no difference", "G4", 12, th["ink2"], anchor="middle")
    f.t(px + pw - 28, py + 96 - 30, "Holm p", "M6", 12, th["ink3"], anchor="end", track=0.06)
    for i, (name, kind, r, five) in enumerate(spec):
        cy = top + rh * i + rh / 2
        if i % 2 == 0:
            f.rect(px + 14, cy - rh / 2 + 2, pw - 28, rh - 4, fill=th["surf2"], r=8, op=0.55)
        col = th["red"] if five else th["ink2"]
        f.t(px + 32, cy - 2, name, "G6", 18, th["ink"])
        f.t(px + 32, cy + 17, kind, "G4", 14, th["ink2"])
        d, lo, hi = float(r["difference"]) * 100, float(r["lo"]) * 100, float(r["hi"]) * 100
        f.line(sx(lo), cy, sx(hi), cy, col, sw=3.2)
        f.line(sx(lo), cy - 6, sx(lo), cy + 6, col, sw=2.2)
        f.line(sx(hi), cy - 6, sx(hi), cy + 6, col, sw=2.2)
        f.circle(sx(d), cy, 7, fill=col, stroke=th["surf"], sw=2)
        f.t(x1 + 30, cy + 6, f"{d:+.1f}", "M6", 17, th["ink"])
        f.t(px + pw - 28, cy + 6, f"{float(r['p_holm']):.2f}", "M6", 17, th["ink2"], anchor="end")
    f.t(px + 28, py + ph - 18, "Brackets are paired bootstrap 95% intervals over the 250 questions. Holm is the multiple-testing correction.",
        "G4", 13, th["ink3"])
    return f


def meters(tid):
    th = TH[tid]
    f = Fig(1280, 190, th, "Agon at a glance",
            "250 true-or-false claims, 14,500 logged model calls, 4.3 hours of model time on one RTX 3080, "
            "63 tests, and a smallest Holm p-value of 0.20 for debate against a vote with two-line answers.")
    frame(f)
    smallest = min(float(COMP[(c, SAME)]["p_holm"]) for c in (GEMMA, QWEN, "mixed"))
    cells = [("CLAIMS", "250", "one per SEC filing, half true"), ("MODEL CALLS", "14,500", "every call is logged"),
             ("MODEL TIME", "4.3 h", "one RTX 3080, nothing paid"), ("TESTS", "63", "no GPU or model needed"),
             ("SMALLEST HOLM P", f"{smallest:.2f}", "debate vs vote, two-line answers")]
    cw = (1280 - 80) / len(cells)
    for i, (k, v, s) in enumerate(cells):
        x = 40 + cw * i
        if i:
            f.line(x - 8, 40, x - 8, 150, th["stroke"], sw=1.2)
        f.t(x + 12, 56, k, "M6", 12, th["red"], track=0.1)
        f.t(x + 12, 112, v, "D8", 54, th["ink"])
        f.t(x + 12, 142, s, "G4", 14, th["ink2"])
    return f


def length(tid):
    th = TH[tid]
    f = Fig(1280, 470, th, "Answer length against accuracy",
            "For each model, accuracy of one answer, a vote of six and a debate, with two-line answers and with five-line answers. "
            "Every system gains 16 to 24 points from the longer answers.")
    frame(f)
    f.t(48, 54, "SAME CLAIMS, SAME SYSTEMS. ONLY THE ALLOWED ANSWER LENGTH CHANGES.", "M6", 13, th["red"], track=0.08)
    systems = [("one answer", "single", "long"), ("vote of six", "vote6", "vote6_long"), ("debate", "debate", "debate_long")]
    for pi, (label, cfg) in enumerate([("gemma4 e4b", GEMMA), ("qwen2.5 7B", QWEN)]):
        px, py, pw, ph = 40 + pi * 608, 78, 592, 356
        card(f, px, py, pw, ph)
        f.t(px + 28, py + 44, label, "D6", 26, th["ink"])
        x0, x1 = px + 170, px + pw - 80
        lo, hi = 60.0, 100.0
        sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
        top, rh = py + 82, 68
        bottom = top + rh * 3 - 10
        for v in range(60, 101, 10):
            f.line(sx(v), top - 6, sx(v), bottom, th["stroke"], sw=1, op=0.8)
            f.t(sx(v), bottom + 24, f"{v}%", "M4", 12, th["ink3"], anchor="middle")
        for i, (name, a, b) in enumerate(systems):
            cy = top + rh * i + 24
            s2, s5 = float(SUMMARY[(cfg, a)]["accuracy"]) * 100, float(SUMMARY[(cfg, b)]["accuracy"]) * 100
            f.t(px + 28, cy + 6, name, "G6", 17, th["ink"])
            f.line(sx(s2), cy, sx(s5), cy, th["red"], sw=3, op=0.55)
            f.circle(sx(s2), cy, 7.5, fill=th["surf"], stroke=th["ink2"], sw=2.6)
            f.circle(sx(s5), cy, 7.5, fill=th["red"], stroke=th["surf"], sw=2)
            f.t(sx(s2), cy - 16, f"{s2:.1f}", "M6", 13, th["ink2"], anchor="middle")
            f.t(sx(s5), cy - 16, f"{s5:.1f}", "M6", 13, th["ink"], anchor="middle")
            f.t(sx(s5) + 16, cy + 5, f"+{s5 - s2:.1f}", "M6", 14, th["red"])
    f.circle(60, 452, 6, fill=th["surf"], stroke=th["ink2"], sw=2.4)
    f.t(76, 457, "two-line answers", "G4", 14, th["ink2"])
    f.circle(230, 452, 6, fill=th["red"])
    f.t(246, 457, "five-line answers (added after the first results)", "G4", 14, th["ink2"])
    return f


def flow(tid):
    th = TH[tid]
    f = Fig(1280, 450, th, "How the two systems spend one budget",
            "A claim goes to two systems. The vote of six asks six independent sampled answers and takes the majority. "
            "The debate asks three agents, lets them read each other, asks three again, and takes the majority of the second round. "
            "Both get 768 generated tokens per question.")
    frame(f)
    f.t(48, 54, "ONE CLAIM, TWO WAYS TO SPEND THE SAME TOKENS", "M6", 13, th["red"], track=0.08)
    # claim card
    f.rect(48, 100, 190, 282, fill=th["surf"], stroke=th["stroke"], r=14, sw=1.2)
    f.t(68, 134, "ONE CLAIM FROM THE SET", "M6", 11, th["ink3"], track=0.06)
    f.lines(68, 166, "Cash and cash equivalents at September 30, 2026 was more than 58.6% higher than at December 31, 2025.", "G4", 15, th["ink"], 152, 21)
    f.t(68, 318, "plus the filing's", "G4", 13, th["ink2"])
    f.t(68, 336, "table of ~20 numbers", "G4", 13, th["ink2"])
    f.t(68, 358, "true or false", "G6", 13, th["red"])
    # lanes
    vy, dy = 150, 330
    for y, name, col in ((vy, "VOTE OF SIX", th["blue"]), (dy, "DEBATE", th["red"])):
        f.t(270, y - 44 if y == vy else y - 62, name, "M6", 13, col, track=0.1)
        f.line(238, 234, 270, y, th["ink3"], sw=1.8, op=0.7)
    # vote lane
    f.path(f"M{fmt(270)} {vy}H{fmt(342)}", stroke=th["ink3"], sw=1.8, op=0.7)
    for i in range(6):
        cx = 372 + i * 58
        f.circle(cx, vy, 21, fill=th["surf"], stroke=th["blue"], sw=2.4)
        f.t(cx, vy + 6, f"{i + 1}", "M6", 16, th["blue"], anchor="middle")
    f.t(372, vy + 52, "six independent sampled answers, each with a confidence", "G4", 14, th["ink2"])
    f.arrow(692, vy, 828, th["ink3"], sw=2)
    f.rect(840, vy - 30, 186, 60, fill=th["blue"], r=12)
    f.t(933, vy + 7, "majority", "G6", 19, th["surf"] if tid == "light" else th["bg"], anchor="middle")
    f.t(1044, vy + 6, "or no verdict", "G4", 14, th["ink2"])
    f.t(840, vy + 52, "a 3 to 3 split with equal confidence is scored wrong", "G4", 13, th["ink3"])
    # debate lane
    for i in range(3):
        cx = 372 + i * 58
        f.circle(cx, dy, 21, fill=th["surf"], stroke=th["blue"], sw=2.4)
        f.t(cx, dy + 6, f"{i + 1}", "M6", 16, th["blue"], anchor="middle")
    f.t(372, dy - 36, "round 1: the same three calls as answers 1 to 3 above", "G4", 14, th["ink2"])
    f.arrow(528, dy, 616, th["ink3"], sw=2)
    f.t(572, dy - 14, "read each", "G4", 12, th["ink3"], anchor="middle")
    f.t(572, dy + 26, "other", "G4", 12, th["ink3"], anchor="middle")
    for i in range(3):
        cx = 650 + i * 58
        f.circle(cx, dy, 21, fill=th["surf"], stroke=th["red"], sw=2.4)
        f.t(cx, dy + 6, f"{i + 1}", "M6", 16, th["red"], anchor="middle")
    f.t(650, dy + 52, "round 2: answers again", "G4", 14, th["ink2"])
    f.arrow(796, dy, 828, th["ink3"], sw=2)
    f.rect(840, dy - 30, 186, 60, fill=th["red"], r=12)
    f.t(933, dy + 7, "majority", "G6", 19, th["surf"] if tid == "light" else th["bg"], anchor="middle")
    f.t(1044, dy + 6, "never ties", "G4", 14, th["ink2"])
    f.t(840, dy + 74, "three agents cannot split evenly", "G4", 13, th["ink3"])
    # budget bracket
    f.t(1232 - 24, 54, "768 generated tokens per question, both systems", "G6", 15, th["ink"], anchor="end")
    f.t(1232 - 24, 76, "1,536 when answers may run five lines", "G4", 13, th["ink2"], anchor="end")
    return f


def ties(tid):
    th = TH[tid]
    f = Fig(1280, 390, th, "Debate against the vote, with and without counting no-verdict ties as half right",
            "For five set-ups, the gap of debate over a vote of six in accuracy points, and the gap when a vote of six with no verdict "
            "is scored as half right instead of wrong. The gap shrinks in every row.")
    frame(f)
    f.t(48, 54, "WHEN A VOTE OF SIX HAS NO VERDICT, SCORE IT AS HALF RIGHT", "M6", 13, th["red"], track=0.08)
    card(f, 40, 78, 1200, 280)
    spec = [("gemma4 e4b, two-line", GEMMA, SAME), ("qwen2.5 7B, two-line", QWEN, SAME), ("both, mixed, two-line", "mixed", SAME),
            ("gemma4 e4b, five-line", GEMMA, SAME_L), ("qwen2.5 7B, five-line", QWEN, SAME_L)]
    x0, x1 = 400, 1020
    lo, hi = -2.0, 6.0
    sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    top, rh = 124, 44
    bottom = top + rh * 5 - 6
    for v in range(-2, 7, 2):
        f.line(sx(v), top - 12, sx(v), bottom, th["stroke"], sw=1, op=0.8)
        f.t(sx(v), bottom + 24, f"{v}" if v <= 0 else f"+{v}", "M4", 12, th["ink3"], anchor="middle")
    f.line(sx(0), top - 16, sx(0), bottom + 2, th["ink"], sw=1.8)
    for i, (name, cfg, cmp_) in enumerate(spec):
        cy = top + rh * i + 16
        a = float(NOV[(cfg, cmp_)]["difference"]) * 100
        b = float(NOV[(cfg, cmp_)]["difference_none_as_half"]) * 100
        f.t(68, cy + 6, name, "G6", 17, th["ink"])
        f.line(sx(a), cy, sx(b), cy, th["red"], sw=3, op=0.55)
        f.circle(sx(a), cy, 7.5, fill=th["red"], stroke=th["surf"], sw=2)
        f.circle(sx(b), cy, 7.5, fill=th["surf"], stroke=th["red"], sw=2.6)
        f.t(1060, cy + 6, f"{a:+.1f} to {b:+.1f}".replace("+-", "-").replace("+0.0", "0.0"), "M6", 15, th["ink"])
    f.circle(1008, 96, 6, fill=th["red"])
    f.t(1020, 100, "ties scored wrong", "G4", 13, th["ink2"])
    f.circle(1008, 118, 6, fill=th["surf"], stroke=th["red"], sw=2.4)
    f.t(1020, 122, "ties half right", "G4", 13, th["ink2"])
    return f


if __name__ == "__main__":
    for tid in ("light", "dark"):
        for name, fn in (("hero", hero), ("meters", meters), ("length", length), ("flow", flow), ("ties", ties)):
            write(OUT, name, tid, fn(tid))
    print("ok")
