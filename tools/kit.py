# Small drawing kit shared by the figure scripts. Every letter is an outline made by engine.py,
# so the pictures look the same on every machine and need no font on the reader's side.
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from engine import Doc, fmt, measure  # noqa: E402,F401


class Fig:
    def __init__(self, w, h, th, title, desc):
        self.d = Doc(w, h, title, desc)
        self.th, self.w, self.h = th, w, h
        self.n = 0

    def uid(self, p):
        self.n += 1
        return f"{p}{self.n}"

    def add(self, s):
        self.d.add(s)

    def t(self, x, y, s, face, size, fill, anchor="start", track=0.0, op=None):
        self.d.add(self.d.text(x, y, s, face, size, fill, anchor=anchor, track=track, opacity=op))

    def lines(self, x, y, text, face, size, fill, maxw, lh, anchor="start"):
        """greedy word wrap, returns the y after the last line"""
        words, cur, out = text.split(" "), "", []
        for w in words:
            t = (cur + " " + w).strip()
            if measure(t, face, size) <= maxw or not cur:
                cur = t
            else:
                out.append(cur)
                cur = w
        out.append(cur)
        for i, ln in enumerate(out):
            self.t(x, y + i * lh, ln, face, size, fill, anchor=anchor)
        return y + len(out) * lh

    def rect(self, x, y, w, h, fill="none", stroke=None, r=0, sw=1.5, op=None, dash=None):
        s = f'<rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}" rx="{r}" fill="{fill}"'
        if stroke:
            s += f' stroke="{stroke}" stroke-width="{sw}"'
        if dash:
            s += f' stroke-dasharray="{dash}"'
        if op is not None:
            s += f' opacity="{op}"'
        self.add(s + "/>")

    def circle(self, cx, cy, r, fill="none", stroke=None, sw=1.5, op=None):
        s = f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="{fmt(r)}" fill="{fill}"'
        if stroke:
            s += f' stroke="{stroke}" stroke-width="{sw}"'
        if op is not None:
            s += f' opacity="{op}"'
        self.add(s + "/>")

    def path(self, d, fill="none", stroke=None, sw=1.5, cap="round", op=None, dash=None):
        s = f'<path d="{d}" fill="{fill}"'
        if stroke:
            s += f' stroke="{stroke}" stroke-width="{sw}" stroke-linecap="{cap}" stroke-linejoin="round"'
        if dash:
            s += f' stroke-dasharray="{dash}"'
        if op is not None:
            s += f' opacity="{op}"'
        self.add(s + "/>")

    def line(self, x1, y1, x2, y2, stroke, sw=1.5, op=None, dash=None, cap="round"):
        self.path(f"M{fmt(x1)} {fmt(y1)}L{fmt(x2)} {fmt(y2)}", stroke=stroke, sw=sw, op=op, dash=dash, cap=cap)

    def arrow(self, x1, y, x2, color, sw=2.2, head=8):
        self.path(f"M{fmt(x1)} {fmt(y)}H{fmt(x2 - 2)}", stroke=color, sw=sw)
        self.path(f"M{fmt(x2 - head)} {fmt(y - head * 0.7)}L{fmt(x2)} {fmt(y)}L{fmt(x2 - head)} {fmt(y + head * 0.7)}", stroke=color, sw=sw)

    def svg(self):
        return self.d.render()


def write(out_dir, name, tid, fig):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}-{tid}.svg"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(fig.svg())
