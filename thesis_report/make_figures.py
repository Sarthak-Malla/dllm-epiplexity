"""Draw the summary figures of the thesis report with Pillow only (light enough for the login node).

Run: python /home/juan.guevara/naruto/dllm-crosscheck/thesis_report/make_figures.py
Every number is typed in from the runs named in the figure footers.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "figures"
FONTS = "/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
S = 2  # pixel density


def font(size, bold=False):
    return ImageFont.truetype(FONTS % ("-Bold" if bold else ""), size * S)


class Canvas:
    def __init__(self, width, height):
        self.image = Image.new("RGB", (width * S, height * S), SURFACE)
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, value, size=13, color=INK, bold=False, anchor="la"):
        self.draw.text((x * S, y * S), value, font=font(size, bold), fill=color, anchor=anchor)

    def width(self, value, size=13, bold=False):
        return self.draw.textlength(value, font=font(size, bold)) / S

    def bar(self, x0, y0, x1, y1, color, round_right=True):
        if x1 - x0 < 1:
            return
        corners = (False, round_right, round_right, False) if round_right else (True, False, False, True)
        self.draw.rounded_rectangle([x0 * S, y0 * S, x1 * S - 1, y1 * S - 1], radius=4 * S, fill=color, corners=corners)

    def line(self, x0, y0, x1, y1, color=GRID, width=1):
        self.draw.line([x0 * S, y0 * S, x1 * S, y1 * S], fill=color, width=width * S)

    def save(self, name):
        OUT.mkdir(exist_ok=True)
        self.image.save(OUT / name)


def header(c, title, subtitle):
    c.text(24, 18, title, 17, bold=True)
    c.text(24, 44, subtitle, 12, MUTED)


def legend(c, items, y=68):
    x = 24
    for label, color in items:
        c.bar(x, y + 2, x + 12, y + 14, color)
        c.text(x + 18, y, label, 12)
        x += 18 + c.width(label, 12) + 24


def bars(name, title, subtitle, items, legend_items, xmax, footer, left=330, fmt="{:.1f}%", ticks=(0, 20, 40, 60, 80, 100)):
    """Horizontal bars. items: (label, value, color)."""
    row, top, width = 36, 104, 960
    height = top + row * len(items) + 34 + 20 * len(footer) + 14
    c = Canvas(width, height)
    header(c, title, subtitle)
    legend(c, legend_items)
    scale = (width - left - 90) / xmax
    bottom = top + row * len(items)
    for tick in [t for t in ticks if t <= xmax]:
        c.line(left + tick * scale, top - 4, left + tick * scale, bottom)
        c.text(left + tick * scale, bottom + 6, f"{tick:,}", 11, MUTED, anchor="ma")
    for i, (label, value, color) in enumerate(items):
        y = top + i * row
        c.text(left - 12, y + row / 2, label, 13, anchor="rm")
        c.bar(left, y + 7, left + value * scale, y + row - 7, color)
        c.text(left + value * scale + 8, y + row / 2, fmt.format(value), 13, anchor="lm")
    for i, line in enumerate(footer):
        c.text(24, bottom + 34 + 20 * i, line, 11, MUTED)
    c.save(name)


def fixes_breaks(name, title, subtitle, groups, footer, xmax):
    """Diverging bars. groups: (heading, [(label, fixes, breaks, p text)])."""
    row, head, top, width, mid = 30, 30, 104, 1080, 690
    rows = sum(head + row * len(items) for _, items in groups)
    height = top + rows + 20 * len(footer) + 40
    c = Canvas(width, height)
    header(c, title, subtitle)
    legend(c, [("Breaks: right before, wrong after", ORANGE), ("Fixes: wrong before, right after", BLUE)])
    scale = 215 / xmax
    y = top
    for heading, items in groups:
        c.text(24, y + 8, heading, 12, MUTED, bold=True)
        y += head
        for label, fixes, breaks, note in items:
            c.text(mid - 280, y + row / 2, label, 12, anchor="rm")
            c.bar(mid - 1 - breaks * scale, y + 6, mid - 1, y + row - 6, ORANGE, round_right=False)
            c.bar(mid + 1, y + 6, mid + 1 + fixes * scale, y + row - 6, BLUE)
            c.text(mid - 7 - breaks * scale, y + row / 2, f"{breaks}", 12, anchor="rm")
            c.text(mid + 7 + fixes * scale, y + row / 2, f"{fixes}", 12, anchor="lm")
            c.text(width - 24, y + row / 2, note, 11, MUTED, anchor="rm")
            y += row
    c.line(mid, top + head, mid, y, MUTED)
    for i, line in enumerate(footer):
        c.text(24, y + 16 + 20 * i, line, 11, MUTED)
    c.save(name)


def main():
    kinds = [("One model", GRAY), ("Probability fusion (ours)", BLUE)]
    bars(
        "gsm8k_matched_256.png",
        "At the strong GSM8K setting, fusion scores below both of its members",
        "Accuracy on 1,319 test questions. Zero examples, 256 tokens, 256 steps, block 16.",
        [
            ("Dream alone", 82.56, GRAY),
            ("TIE (published method, our run)", 79.08, AQUA),
            ("LLaDA alone", 78.24, GRAY),
            ("CTCA projection, LLaDA-led", 76.50, BLUE),
            ("CTCA projection, Dream-led", 75.59, BLUE),
        ],
        kinds + [("TIE", AQUA)],
        100,
        ["Runs: g96obahi, cfaec236d61878de, c7jdn52s, jobs 486451 and 486188. Harness flexible-extract score.",
         "Fusion and TIE use two models, so about twice the model passes. TIE uses its own prompt."],
    )
    bars(
        "humaneval_suppression.png",
        "The HumanEval gain disappears once LLaDA's early stop is fixed",
        "pass@1 on 164 problems. 768 tokens, 384 steps, one block. 'Fix' fills blanks that want an end marker last.",
        [
            ("LLaDA alone", 18.29, GRAY),
            ("Dream alone", 26.83, GRAY),
            ("LLaDA alone, with fix", 34.15, GRAY),
            ("CTCA LLaDA-led, no fix (reported)", 35.98, BLUE),
            ("CTCA LLaDA-led, with fix", 33.54, BLUE),
        ],
        kinds,
        50,
        ["Jobs 448908, 448915, 466207, 451585, 470124.",
         "Reported gain: 35.98 against 26.83. Fair comparison: 35.98 or 33.54 against 34.15."],
        ticks=(0, 10, 20, 30, 40, 50),
    )
    bars(
        "voting_gsm8k.png",
        "Voting helps, but a second model does not add to it",
        "Correct answers out of 1,319 GSM8K questions. Five examples, 64 steps, block 16.",
        [
            ("Dream, one run", 827, GRAY),
            ("LLaDA, one run", 934, GRAY),
            ("Dream voting with itself, 4 runs", 924, AQUA),
            ("LLaDA + Dream voting, 4 runs", 1054, BLUE),
            ("LLaDA voting with itself, 4 runs", 1057, AQUA),
        ],
        [("One run", GRAY), ("Same-model vote", AQUA), ("Mixed vote", BLUE)],
        1319,
        ["Jobs 535588 and 535589. Mixed against LLaDA-only: 55 fixes, 58 breaks, exact McNemar p = .85.",
         "The rule for this test was fixed before the runs. Numeric match."],
        fmt="{:,.0f}",
        ticks=(0, 250, 500, 750, 1000, 1250),
    )
    bars(
        "end_token_leak.png",
        "The projection turns 'end of answer' into ordinary words",
        "Share of fused outputs containing the exact token that the saved table assigns to the partner's end marker.",
        [
            ("GSM8K, 64 steps, LLaDA-led", 100 * 77 / 1319, BLUE),
            ("HumanEval, LLaDA-led", 100 * 28 / 164, BLUE),
            ("MATH500, LLaDA-led", 100 * 89 / 500, BLUE),
            ("MBPP, LLaDA-led", 100 * 54 / 500, BLUE),
            ("GSM8K, 64 steps, Dream-led", 100 * 137 / 1319, ORANGE),
            ("GSM8K, 256 steps, Dream-led", 100 * 402 / 1319, ORANGE),
            ("HumanEval, Dream-led", 100 * 3 / 164, ORANGE),
            ("MATH500, Dream-led", 100 * 179 / 500, ORANGE),
            ("MBPP, Dream-led", 100 * 9 / 500, ORANGE),
        ],
        [("Dream's end marker became Chinese punctuation plus a backslash", BLUE), ("LLaDA's end marker became ' Iterate'", ORANGE)],
        50,
        ["Checked alone on the same tasks, Dream never wrote ' Iterate' and LLaDA never wrote the punctuation. Jobs 446637, 451585, 452344, 465972,",
         "446636, 486188, 451680, 451490, 470123. Table: decoded_relative_sparse_topk_v42 (20642e..., 2e36af...)."],
        ticks=(0, 10, 20, 30, 40, 50),
    )

    fixes_breaks(
        "position_vs_token.png",
        "Fusion works through where it writes, not what it writes",
        "Two prompts of LLaDA-8B-Instruct, 1,319 GSM8K questions, block 256. Each arm against prompt A alone (720 correct).",
        [("Which part of the decision uses the fused probabilities", [
            ("Position and token (full fusion)", 82, 78, "724 correct, p = .81"),
            ("Position only", 79, 77, "722 correct, p = .94"),
            ("Token only", 6, 11, "715 correct, p = .33"),
        ])],
        ["Jobs 474656, 474654, 476935, 477729. Exact McNemar test, flexible-extract score."],
        90,
    )
    fixes_breaks(
        "fixes_and_breaks_all.png",
        "Fusion changes many answers, but fixes and breaks nearly cancel",
        "Share of questions changed, in percent. Each fusion run against the stronger of its two members in the same setting.",
        [
            ("SAME TOKENIZER: LLaDA-8B-Instruct + LLaDA-1.5", [
                ("GSM8K, block 256, 64 steps", 6.4, 5.2, "p = .22"),
                ("GSM8K, block 16, 64 steps", 9.1, 9.2, "p = .95"),
                ("HumanEval", 7.3, 6.1, "p = .83"),
                ("IFEval", 4.8, 8.7, "p = .019, worse"),
            ]),
            ("DIFFERENT TOKENIZERS: LLaDA + Dream, best projection run", [
                ("GSM8K, 64 steps, Dream-led", 14.3, 15.9, "p = .32"),
                ("HumanEval, against LLaDA with stop fix", 11.0, 9.1, "p = .73"),
                ("MATH500, against zero-shot Dream", 17.4, 7.8, "p < .001"),
                ("MATH500, against 5-shot Dream", 11.6, 11.2, "p = .93"),
                ("MBPP, Dream-led", 7.8, 16.2, "p < .001, worse"),
            ]),
        ],
        ["Exact McNemar tests, not corrected for the number of comparisons. Counts and jobs are in the report tables.",
         "MATH500: zero-shot Dream left 444 of 500 answers nearly empty, so the 5-shot row is the fair one for Dream."],
        20,
    )


if __name__ == "__main__":
    main()
