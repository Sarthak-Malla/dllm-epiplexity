"""Four calls per note. Run python -m counterfactual.tests.structure on CPU."""
from .exposure import decode
from .canvas import EOS
from ..tasks.structure import SIZE, KINDS, OPENINGS, grade

PLANS = {k:(k,0 if k=="base" else 4) for k in KINDS}


def run(predict,opening,row,tok):
    result = decode(predict,SIZE,PLANS)
    grades = {}
    for arm in result["arms"].values():
        ids = arm["output"]
        answer = OPENINGS[opening]+tok.decode(ids[:ids.index(EOS)] if EOS in ids else ids,
                                             skip_special_tokens=True)
        if answer not in grades:
            grades[answer] = grade(answer,row)
        arm["syntax"],arm["grade"] = grades[answer]
    return result


def arithmetic(predict,row,tok):
    from ..tasks.arithmetic import locate
    from ..tasks.exposure import grade as score
    from .exposure import ARMS

    location = None
    plans = {k:ARMS[k] for k in ("base","correct_4","incorrect_4")}
    plans.update(late_correct=("correct",4),late_incorrect=("incorrect",4))

    def offset(name,arms):
        nonlocal location
        if name=="correct_4":
            location = locate(arms["base"],tok)
        if name.startswith("late_"):
            return 4*(location["block"]-1) if location else 256
        return 0

    result = decode(predict,256,plans,offset)
    result["location"] = location
    for arm in result["arms"].values():
        ids = arm["output"]
        arm["grade"] = score(row,tok.decode(ids[:ids.index(EOS)] if EOS in ids else ids,
                                           skip_special_tokens=True))
    return result
