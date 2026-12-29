"""Worked examples and scoring for the math500_5shot task.

Used by lm-eval through math500_5shot.yaml. Run the tests with
    python -m pytest scripts/tests/test_math500_fewshot.py
"""

import sys
from pathlib import Path

from lm_eval.tasks.hendrycks_math.utils import process_docs  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tse" / "configs"))
from math500_answer_extraction import filter_answers, process_results  # noqa: E402, F401


def examples() -> list[dict]:
    """The four standard Minerva MATH examples, plus one written for this task."""
    return [
        {"problem": r"Find the domain of the expression $\frac{\sqrt{x-2}}{\sqrt{5-x}}$.",
         "solution": r"The expressions inside each square root must be non-negative. Therefore, $x-2 \ge 0$, so $x\ge2$, and $5 - x \ge 0$, so $x \le 5$. Also, the denominator cannot be equal to zero, so $5-x>0$, which gives $x<5$. Therefore, the domain of the expression is $\boxed{[2,5)}$."
                     "\n" r"Final answer: $[2,5)$",
         "answer": "[2,5)"},
        {"problem": r"If $\det \mathbf{A} = 2$ and $\det \mathbf{B} = 12,$ then find $\det (\mathbf{A} \mathbf{B}).$",
         "solution": r"We have that $\det (\mathbf{A} \mathbf{B}) = (\det \mathbf{A})(\det \mathbf{B}) = (2)(12) = \boxed{24}.$"
                     "\n" r"Final answer: $24$",
         "answer": "24"},
        {"problem": "Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times must Terrell lift them in order to lift the same total weight?",
         "solution": r"If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2\cdot 12\cdot20=480$ pounds of weight. If he lifts two 15-pound weights instead for $n$ times, he will lift a total of $2\cdot15\cdot n=30n$ pounds of weight. Equating this to 480 pounds, we can solve for $n$: $30n=480$, so $n=480/30=\boxed{16}$."
                     "\n" r"Final answer: $16$",
         "answer": "16"},
        {"problem": "If the system of equations\n\n" r"\begin{align*}" "\n" r"6x-4y&=a,\\" "\n" r"6y-9x &=b." "\n" r"\end{align*}has a solution $(x, y)$ where $x$ and $y$ are both nonzero, find $\frac{a}{b},$ assuming $b$ is nonzero.",
         "solution": r"If we multiply the first equation by $-\frac{3}{2}$, we obtain $6y-9x=-\frac{3}{2}a.$ Since we also know that $6y-9x=b$, we have $-\frac{3}{2}a=b$, so $\frac{a}{b}=\boxed{-\frac{2}{3}}.$"
                     "\n" r"Final answer: $-\frac{2}{3}$",
         "answer": r"-\frac{2}{3}"},
        {"problem": "How many positive integers less than 100 are divisible by both 4 and 6?",
         "solution": r"An integer is divisible by both 4 and 6 exactly when it is divisible by their least common multiple. Since $4=2^2$ and $6=2\cdot3$, the least common multiple is $2^2\cdot3=12$. The largest multiple of 12 less than 100 is $12\cdot8=96$, so there are $\boxed{8}$ such integers."
                     "\n" r"Final answer: $8$",
         "answer": "8"},
    ]
