"""Task selection. Run python -m counterfactual.tests.diagnostic."""
SIZES = {"gsm8k": 256, "humaneval": 512, "ifeval": 1280}


def adapter(task):
    if task == "gsm8k":
        from .gsm8k import dataset, prepare
        gsm = dataset()
        return lambda n: prepare(n, gsm)
    if task == "humaneval":
        from .humaneval import passes, prepare_code
        if not passes("assert 2+2==4") or passes("assert False"):
            raise RuntimeError("HumanEval worker failed preflight")
        return prepare_code
    if task == "ifeval":
        from .ifeval import prepare
        return prepare
    raise ValueError(task)



def landscape_adapter(task):
    if task == "gsm8k":
        get = adapter(task)
        return lambda n: get(n+400)
    if task == "humaneval":
        get = adapter(task)
        return lambda n: get(n, fresh=True)
    raise ValueError(task)
