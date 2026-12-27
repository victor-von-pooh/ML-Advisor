import copy

import ml_quest
import pytest
from ml_quest import add_part, answer, example_problem, new_problem

from ml_advisor import context, problem_context

PART = "ml.parts.0"

# 写真から傷の種類を出す課題の形
DEFECT = {
    "keeps": ["answers"], "materials": ["image"], "shapes": ["class"],
    "clues": ["labels"]
}


def problem_of(form: dict, part: str = PART) -> dict:
    """
    課題の形まで答えた問題を作る関数

    Parameters
    ----------
    form: dict
        残したいもの, 材料, 形, 手がかりの答え
    part: str = PART
        段の識別子の頭

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = new_problem("製品の傷")
    for key, value in [
        ("issue.kind", "build"), ("issue.pain", "写真から傷を見つけたい"),
        ("ml.use", True), *((f"{part}.{k}", v) for k, v in form.items())
    ]:
        problem = answer(problem, key, value)

    return problem


def test_answers_are_words() -> None:
    """
    答えが, 内部の値でなく画面に出る名前で渡ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    text = problem_context(problem_of(DEFECT))["text"]

    assert "問題の名前: 製品の傷" in text
    assert "材料の種類はどれですか: 画像" in text
    assert "機械学習を使いますか: はい" in text
    for word in ("True", "answers", "image", "class", "labels", "['"):
        assert word not in text


def test_every_example_is_readable() -> None:
    """
    ML-Quest の例の全ての問いで, 値の形がそのまま出ないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for name in ml_quest.EXAMPLES:
        problem = example_problem(name)
        for question in ml_quest.questions(problem):
            if not (question["applies"] and question["answered"]):
                continue
            text = context.answer_text(question)
            assert text
            assert not any(mark in text for mark in ("{", "['", "None"))


def test_decision_has_values() -> None:
    """
    損得の答えが, 欄の名前と値で渡ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    text = problem_context(
        example_problem("総菜を作る量"), "action.decision"
    )["text"]

    assert "1 単位足りないときの損 (欠品の粗利など): 200" in text
    assert "under_cost" not in text


@pytest.mark.parametrize("shapes, clues, status", [
    (["class"], ["labels"], "ready"),
    (["class", "dense"], ["labels"], "stages"),
    (["drawing"], ["labels"], "missing")
])
def test_verdict_is_from_quest(
    shapes: list[str], clues: list[str], status: str
) -> None:
    """
    雛形が合う課題, 段に分ける課題, 足りないものがある課題で, ML-Quest の
    判定の文がそのまま渡ることを確かめる関数

    Parameters
    ----------
    shapes: list[str]
        出すものの形
    clues: list[str]
        手がかり
    status: str
        ML-Quest の判定

    Returns
    ----------
    None
    """
    problem = problem_of({**DEFECT, "shapes": shapes, "clues": clues})
    support = ml_quest.form_support(problem)
    found = problem_context(problem)

    assert support["status"] == status
    assert support["text"] in found["text"]
    assert all(line in found["text"] for line in support["next"])
    assert [item["support"] for item in found["verdicts"]] == [support]


def test_no_verdict_before_the_form() -> None:
    """
    課題の形に答え終えていなければ, 書き出せるとも書き出せないとも渡さない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = problem_context(new_problem("まだ何も答えていない"))

    assert found["verdicts"] == []
    assert "書き出せるか" not in found["text"]


def test_parts_are_told_apart() -> None:
    """
    段に分けた問題では, 答え, 判定, 迷っている問いのどれにも段の名前が付く
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = add_part(problem_of(DEFECT), "傷の領域")
    problem = answer(problem, "ml.parts.1.keeps", ["answers"])
    text = problem_context(problem, "ml.parts.1.shapes")["text"]
    support = ml_quest.form_support(ml_quest.part_problem(problem, 0))

    assert "「1 段目」の段: 材料の種類はどれですか: 画像" in text
    assert f"「1 段目」の段: {support['text']}" in text
    assert "「傷の領域」の段: どんな形で出しますか (" in text


def test_question_is_chosen() -> None:
    """
    問いを指定しなければ次に答える問い, 指定すればその問いを渡し, 今の問題
    に無い問いは断ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = new_problem("x")

    assert problem_context(problem)["question"]["id"] == "issue.kind"
    assert problem_context(problem, "ml.use")["question"]["id"] == "ml.use"
    with pytest.raises(ValueError, match="今の問題にはありません"):
        problem_context(problem, "action.decision_typo")


def test_choices_and_findings_are_shown() -> None:
    """
    迷っている問いの選択肢の全てと, 今の答えへの確認の文が渡ることを確か
    める関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 時系列の予測には合わない指標
    problem = example_problem("総菜を作る量")
    problem = answer(problem, f"{PART}.evaluation.metric", "accuracy")
    found = problem_context(problem, f"{PART}.evaluation.metric")
    messages = [
        item["message"] for item in ml_quest.check(problem)
        if item["id"] == f"{PART}.evaluation.metric"
    ]

    assert messages
    assert all(message in found["text"] for message in messages)
    for choice in found["question"]["choices"]:
        assert choice["label"] in found["text"]


def test_yes_no_and_optional_are_shown() -> None:
    """
    「はい」か「いいえ」で答える問いの選択肢と, 空のままでもよい問いかどう
    かが渡ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = new_problem("x")
    needed = problem_context(problem, "ml.use")["text"]
    optional = problem_context(problem, "issue.kpi.unit")["text"]

    assert needed.endswith("- はい\n- いいえ")
    assert "(必須)" in needed
    assert "(任意。空のままでもよい)" in optional


def test_answer_of_the_question_is_shown_once() -> None:
    """
    迷っている問いの今の答えが, 問いと一緒に 1 度だけ渡ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    text = problem_context(problem_of(DEFECT), f"{PART}.shapes")["text"]

    assert text.count("今の答え: クラス") == 1
    assert "どんな形で出しますか: クラス" not in text


def test_long_answers_are_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    答えが多いときは, 迷っている問いに近い答えと課題の答えを残し, 省いた
    ことを書くことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        長さの上限を短くするための道具

    Returns
    ----------
    None
    """
    problem = example_problem("総菜を作る量")
    problem = answer(problem, "issue.pain", "廃棄が多い。" * 100)
    assert "廃棄が多い。…" in problem_context(problem)["text"]

    monkeypatch.setattr(context, "ANSWERS_LIMIT", 600)
    text = problem_context(problem, f"{PART}.evaluation.metric")["text"]

    assert "何に困っていますか" in text
    assert "ここでは省いています" in text
    assert "どうなれば成功ですか" not in text


def test_problem_is_not_changed() -> None:
    """
    渡す文を作っても, 問題の設定を書き換えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = problem_of(DEFECT)
    before = copy.deepcopy(problem)
    problem_context(problem)

    assert problem == before


def two_steps() -> dict:
    """
    写真を判定する段の後ろに, 合う雛形の無い段を足した問題を作る関数

    ほかの段から受け取るものの問いは, 合う雛形の無い段がある問題にだけある

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        段が 2 つの問題の設定
    """
    problem = add_part(problem_of(DEFECT), "直した後の図面")
    problem = answer(problem, f"{PART}.id", "傷の種類")
    for key, value in {**DEFECT, "shapes": ["drawing"]}.items():
        problem = answer(problem, f"ml.parts.1.{key}", value)

    return problem


def linked_columns() -> dict:
    """
    前の段が予測した列を, 後ろの段の入力につないだ問題を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        段が 2 つの問題の設定
    """
    problem = add_part(example_problem("総菜を作る量"), "作る人数")
    problem = answer(problem, f"{PART}.id", "売れる数")
    output = ml_quest.get_value(problem, f"{PART}.target.column")
    problem = answer(problem, "ml.parts.1.from", [
        {"part": "売れる数", "output": output, "column": "予想の数"}
    ])

    return problem


@pytest.mark.parametrize("value, words", [
    ({"type": "lag", "periods": 7},
     ["k 期前と同じ (前の週の同じ曜日なら 7)", "期の数 k (1 以上の整数): 7"]),
    ({"type": "mean", "periods": 4},
     ["直前の k 期の平均", "期の数 k (1 以上の整数): 4"])
])
def test_current_way_is_words(value: dict, words: list[str]) -> None:
    """
    データで書いた今のやり方の答えが, 選択肢と欄の名前で渡ることを確かめる
    関数

    Parameters
    ----------
    value: dict
        今のやり方の答え
    words: list[str]
        渡る文に入る言葉

    Returns
    ----------
    None
    """
    problem = answer(example_problem("総菜を作る量"), "action.current", value)

    for question_id in ("action.current", "action.decision"):
        text = problem_context(problem, question_id)["text"]
        assert all(word in text for word in words)
        assert value["type"] not in text
        assert "periods" not in text


def test_received_things_are_words() -> None:
    """
    ほかの段から受け取るものの問いで, 選べる段と選択肢が渡り, 答えが名前で
    渡ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    key = "ml.parts.1.uses"
    problem = two_steps()
    empty = problem_context(problem, key)["text"]
    problem = answer(problem, key, [
        {"part": "傷の種類", "gives": "representation", "how": "固定して使う"},
        {"part": "傷の種類", "gives": "傷の数"}
    ])
    text = problem_context(problem, key)["text"]

    assert "1 つを選ぶ" not in empty
    assert "どの段から受け取るかの候補:\n- 傷の種類" in empty
    assert "- 評価器や報酬 (良し悪しを返すもの)" in empty
    assert ("「傷の種類」の段の表現 (潜在ベクトル、埋め込み、トークン) "
            "(使い方: 固定して使う)、「傷の種類」の段の傷の数") in text
    assert "representation" not in text


def test_links_are_words() -> None:
    """
    段のつなぎの問いで, 使える前の段の出力が渡り, 答えが列の組の文で渡る
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = linked_columns()
    output = ml_quest.get_value(problem, f"{PART}.target.column")
    text = problem_context(problem, "ml.parts.1.from")["text"]

    assert "1 つを選ぶ" not in text
    assert f"- 「売れる数」の段の「{output}」" in text
    assert f"「売れる数」の段の「{output}」 → この段の「予想の数」" in text
    assert "{" not in text


def test_every_question_can_be_open() -> None:
    """
    例と, 段に分けた問題の全ての問いで, 迷っている問いとして渡しても, 値の
    形がそのまま出ないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problems = [example_problem(name) for name in ml_quest.EXAMPLES]
    for problem in [*problems, two_steps(), linked_columns()]:
        for question in ml_quest.questions(problem):
            if question["applies"]:
                text = problem_context(problem, question["id"])["text"]
                assert not any(mark in text for mark in ("{", "['", "None"))


def test_removed_choice_is_not_shown() -> None:
    """
    前の答えを変えて選択肢から消えた種類は, 内部の値を出さずに, 今は選べな
    いことだけを渡すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    text = context.typed_answer({"type": "price"}, [
        {"value": "none", "label": "決めることは無い"}
    ])

    assert text == "前に選んだ答えは、今の選択肢にありません"
