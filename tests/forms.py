from itertools import combinations, product

from ml_quest import answer, form_support, new_problem, questions

PART = "ml.parts.0"


def problem_of(form: dict) -> dict:
    """
    課題の形まで答えた問題を作る関数

    Parameters
    ----------
    form: dict
        残したいもの, 材料, 形, 手がかりの答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = new_problem("製品の傷")
    for key, value in [
        ("issue.kind", "build"),
        ("issue.pain", "写真から傷を見つけたい。傷の写真は 600 枚だけ"),
        ("ml.use", True),
        *((f"{PART}.{name}", values) for name, values in form.items())
    ]:
        problem = answer(problem, key, value)

    return problem


def find_form(status: str, shapes: int = 1) -> dict:
    """
    ML-Quest の判定が決めたものになる課題の形を探す関数

    形を決め打ちすると, ML-Quest の雛形が増えたときに判定が変わり, 確かめた
    いことを確かめられなくなるため

    Parameters
    ----------
    status: str
        ML-Quest の判定
    shapes: int = 1
        出すものの形の数

    Returns
    ----------
    form: dict
        残したいもの, 材料, 形, 手がかりの答え
    """
    choices = {
        item["id"].split(".")[-1]: [
            [choice["value"]] for choice in item["choices"]
        ] for item in questions(problem_of({})) if item["id"] in [
            f"{PART}.{name}"
            for name in ("keeps", "materials", "shapes", "clues")
        ]
    }
    groups = [
        sum(group, []) for group in combinations(choices["shapes"], shapes)
    ]
    forms = (
        dict(zip(("keeps", "materials", "shapes", "clues"), values))
        for values in product(
            choices["keeps"], choices["materials"], groups, choices["clues"]
        )
    )

    return next(
        form for form in forms
        if form_support(problem_of(form))["status"] == status
    )
