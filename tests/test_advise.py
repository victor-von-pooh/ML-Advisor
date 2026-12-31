import copy
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest
from ml_quest import (
    EXAMPLES, add_part, answer, example_problem, form_support, new_problem,
    questions, save_problem
)

from ml_advisor import LlmMissingError, advise
from ml_advisor.advise import KINDS
from ml_advisor.cli import main
from ml_advisor.fixed import MEANING_HEAD, VERDICT_HEAD

from forms import PART, find_form, problem_of

# 写真から傷の種類を出す課題 (学習のコードを作れる)
DEFECT = {
    "keeps": ["answers"], "materials": ["image"], "shapes": ["class"],
    "clues": ["labels"]
}

# 人の実演から動作を学ぶ課題 (学習のコードを作れる)
ARM = {
    "keeps": ["behavior"], "materials": ["image", "text"],
    "shapes": ["motion"], "clues": ["human"]
}

# 質問と答えの組で言語モデルを調整する課題
TUNED = {
    "keeps": ["model"], "materials": ["text"], "shapes": ["text"],
    "clues": ["labels"]
}


# 決めておいた順に, 種類, 文, 選択肢を返す LLM の代わり
class FakeLlm:
    def __init__(self, *replies: Any):
        # 返すものの並びを保存
        self.replies = list(replies)

        # 渡された文と, 選ばせた候補の記録
        self.asked: list[tuple[str, str]] = []
        self.offered: list[list[str]] = []

    def __call__(self, system: str, user: str) -> nullcontext:
        """
        返事を書き始める関数

        Parameters
        ----------
        system: str
            役割と決まり
        user: str
            問題の設定と質問

        Returns
        ----------
        writer: nullcontext
            返事の書き手 (この代わり自身)
        """
        self.asked.append((system, user))

        return nullcontext(self)

    def say(self, text: str) -> None:
        """
        決まった文を書く関数 (何もしない)

        Parameters
        ----------
        text: str
            文

        Returns
        ----------
        None
        """

    def write(self, stops: list[str]) -> tuple[str, str]:
        """
        決めておいた文を返す関数

        Parameters
        ----------
        stops: list[str]
            止める語の並び

        Returns
        ----------
        written: tuple[str, str]
            文と, 止めた語
        """
        return self.replies.pop(0)

    def pick(self, options: list[str]) -> str:
        """
        決めておいた候補を選ぶ関数

        Parameters
        ----------
        options: list[str]
            候補

        Returns
        ----------
        option: str
            選んだ候補
        """
        self.offered.append(options)
        option = self.replies.pop(0)
        assert option in options

        return option


# いつも最初の候補を選び, 同じ文を書く LLM の代わり
class FirstLlm(FakeLlm):
    def write(self, stops: list[str]) -> tuple[str, str]:
        """
        同じ文を返す関数

        Parameters
        ----------
        stops: list[str]
            止める語の並び

        Returns
        ----------
        written: tuple[str, str]
            文と, 最初の止める語
        """
        return "人が目で見ている", stops[0]

    def pick(self, options: list[str]) -> str:
        """
        最初の候補を選ぶ関数

        Parameters
        ----------
        options: list[str]
            候補

        Returns
        ----------
        option: str
            最初の候補
        """
        return options[0]


def kind_name(kind: str) -> str:
    """
    質問の種類の, LLM に選ばせる名前を返す関数

    Parameters
    ----------
    kind: str
        質問の種類

    Returns
    ----------
    name: str
        名前
    """
    return KINDS[kind][0]


def test_choice_comes_from_quest() -> None:
    """
    選択肢のある問いでは, ML-Quest の選択肢だけを LLM に選ばせ, 理由を付けて
    勧めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    name = "既製の特徴の上に頭だけ学習"
    llm = FakeLlm(("写真が 600 枚と少ない", "ので、"), f"{name}」")
    advice = advise(
        problem_of(DEFECT), question_id=f"{PART}.method", open_writer=llm
    )

    assert advice == {
        "text": f"今の問題は写真が 600 枚と少ないので、「{name}」を選びましょ"
                "う。",
        "kind": "recommend", "values": ["head"],
        "question_id": f"{PART}.method"
    }
    assert llm.offered == [[
        f"{name}」", "一部を微調整」", "全体を微調整」", "一から学習」"
    ]]
    assert "傷の写真は 600 枚だけ" in llm.asked[0][1]


@pytest.mark.parametrize("words, stop", [
    # 勧めなかった選択肢に触れる理由
    ("「一から学習」が合う", "ので、"),
    # 作れるかどうかを LLM が言う理由
    ("学習のコードを書き出せる", "ので、"),
    ("このアプリでそのまま学習できる", "ので、"),
    ("モデルをすぐに訓練できる", "ので、"),
    # 理由の中で, 選択肢に無いものを勧める理由
    ("ResNet を使う", "ので、"),
    ("転移学習が最適な", "ので、"),
    # 書き終えなかった理由と, 長すぎる理由
    ("写真が少ない", ""),
    ("写真が少なく" * 20, "ので、")
])
def test_doubtful_reason_is_dropped(words: str, stop: str) -> None:
    """
    確かめられない理由を付けず, 勧めるものだけを返すことを確かめる関数

    Parameters
    ----------
    words: str
        LLM が書いた理由
    stop: str
        理由の終わりの語

    Returns
    ----------
    None
    """
    advice = advise(
        problem_of(DEFECT), question_id=f"{PART}.method",
        open_writer=FakeLlm((words, stop), "全体を微調整」")
    )

    assert advice["text"] == "「全体を微調整」を選びましょう。"


def test_reason_is_not_quoted() -> None:
    """
    理由の全体を囲んだ「」のうち, 無いほうが読みやすいものだけを外すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    texts = [
        advise(
            problem_of(DEFECT), question_id=f"{PART}.method",
            open_writer=FakeLlm((words, "ので、"), "全体を微調整」")
        )["text"].split("ので、")[0] for words in (
            "「写真から傷を見つける」", "「傷の種類の見分け」な"
        )
    ]

    assert texts == [
        "今の問題は写真から傷を見つける", "今の問題は「傷の種類の見分け」な"
    ]


def test_many_choices_can_be_picked() -> None:
    """
    当てはまるものを全て選ぶ問いで, 2 つ以上を勧められることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = problem_of({"keeps": ["answers"]})
    llm = FakeLlm(
        ("写真と文を受け取る", "ので、"), "画像」", "と「", "テキスト」",
        "を選びましょう。"
    )
    advice = advise(
        problem, question_id=f"{PART}.materials", open_writer=llm
    )

    assert advice["values"] == ["image", "text"]
    assert "「画像」と「テキスト」を選びましょう。" in advice["text"]
    assert "画像」" not in llm.offered[2]


def label_of(problem: dict, name: str, value: str) -> str:
    """
    選択肢の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    name: str
        段の問いの名前
    value: str
        選択肢の値

    Returns
    ----------
    label: str
        括弧の補足を除いた名前
    """
    question = next(
        item for item in questions(problem) if item["id"] == f"{PART}.{name}"
    )

    return next(
        item["label"].split(" (")[0] for item in question["choices"]
        if item["value"] == value
    )


def test_advice_without_a_template_says_so() -> None:
    """
    勧める答えを入れると合う雛形が無くなるとき, ML-Quest の判定を付けること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    form = find_form("missing")
    problem = problem_of({**form, "clues": []})
    name = label_of(problem, "clues", form["clues"][0])
    llm = FakeLlm(("記録がある", "ので、"), f"{name}」", "を選びましょう。")
    advice = advise(problem, question_id=f"{PART}.clues", open_writer=llm)
    support = form_support(problem_of(form))

    assert f"「{name}」を選びましょう。" in advice["text"]
    assert advice["text"].endswith(VERDICT_HEAD + support["text"])


def test_part_of_the_verdict_is_not_left_out() -> None:
    """
    段に分ければ一部だけ学習できる答えを勧めるとき, 学習できない段があること
    も伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    form = find_form("some_stages", 2)
    problem = problem_of({**form, "shapes": []})
    first, second = [
        label_of(problem, "shapes", value) for value in form["shapes"]
    ]
    advice = advise(problem, question_id=f"{PART}.shapes", open_writer=FakeLlm(
        ("図面も要る", "ので、"), f"{first}」", "と「", f"{second}」",
        "を選びましょう。"
    ))
    support = form_support(problem_of(form))

    assert not all(stage["ready"] for stage in support["stages"])
    assert advice["text"].endswith(VERDICT_HEAD + support["text"])
    assert "ただし、課題を" not in advice["text"]


def test_only_choice_needs_no_llm() -> None:
    """
    選べるものが 1 つなら, LLM に聞かずに伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = example_problem("総菜を作る量")
    column = problem["information"]["columns"][0]
    llm = FakeLlm()
    advice = advise(
        answer(problem, "information.columns", [column]),
        question_id=f"{PART}.target.column", open_writer=llm
    )

    assert advice["text"].startswith(f"選べるのは「{column}」だけです。")
    assert llm.asked == []


@pytest.mark.parametrize("form", [
    DEFECT,
    {"keeps": ["model"], "materials": ["table"], "shapes": ["score"],
     "clues": ["weak"]},
    # 「合う雛形は無い」を選ぶと, 学習の要らない課題と判定される課題
    {"keeps": ["answers"], "materials": ["table"], "shapes": ["class"],
     "clues": ["unlearned"]}
])
def test_fitting_template_is_recommended(form: dict) -> None:
    """
    合う雛形があるときは, その雛形だけを候補にし, 「合う雛形は無い」を勧めな
    いことを確かめる関数

    Parameters
    ----------
    form: dict
        課題の形

    Returns
    ----------
    None
    """
    problem = problem_of(form)
    support = form_support(problem)
    roles = [item["role"] for item in support["templates"]]
    name = label_of(problem, "role", roles[0])
    llm = FirstLlm()
    advice = advise(problem, question_id=f"{PART}.role", open_writer=llm)

    assert support["status"] == "ready"
    assert advice["values"] == roles[:1]
    assert advice["text"].endswith(f"「{name}」を選びましょう。")
    assert len(llm.asked) == (len(roles) > 1)


@pytest.mark.parametrize("keeps", ["answers", "model"])
def test_language_model_can_use_formulas(keeps: str) -> None:
    """
    言語モデルの調整では, 合う雛形と「式で組み立てる」の両方を候補にし, 雛形
    を勧めるときは, どちらを選ぶかの案内も伝えることを確かめる関数

    「式で組み立てる」が先に入っている課題でも, 「合う雛形は無い」は候補に
    しない

    Parameters
    ----------
    keeps: str
        残したいもの

    Returns
    ----------
    None
    """
    problem = problem_of(TUNED | {"keeps": [keeps]})
    names = [
        label_of(problem, "role", role) for role in ("predict", "compose")
    ]
    texts = {}
    for name in names:
        llm = FakeLlm(("質問と答えの組がある", "ので、"), f"{name}」")
        texts[name] = advise(
            problem, question_id=f"{PART}.role", open_writer=llm
        )["text"]
        assert llm.offered == [[f"{item}」" for item in names]]
    template, formula = [texts[name] for name in names]
    support = form_support(answer(problem, f"{PART}.role", "compose"))

    assert "ただし、" in template
    assert f"「{names[1]}」を選ぶと" in template
    assert formula.endswith(VERDICT_HEAD + support["text"])


def test_template_chosen_first_still_fits() -> None:
    """
    残したいものを飛ばして雛形を先に選んだ問題でも, 「合う雛形は無い」を候補
    にしないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = problem_of({
        "role": "act", "materials": ["image"], "shapes": ["motion"],
        "clues": ["human"]
    })
    support = form_support(problem)
    name = support["templates"][0]["role_name"]
    llm = FakeLlm(("人の実演の記録がある", "ので、"), f"{name}」")
    advice = advise(problem, question_id=f"{PART}.role", open_writer=llm)

    assert support["status"] == "ready"
    assert f"「{name}」を選びましょう。" in advice["text"]
    assert all("合う雛形は無い」" not in options for options in llm.offered)


def test_each_part_has_its_own_template() -> None:
    """
    段に分けた問題では, 迷っている段に合う雛形を勧め, その段の判定を伝える
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    missing = find_form("missing")
    trial = {
        "keeps": ["behavior"], "materials": ["environment"],
        "shapes": ["motion"], "clues": ["reward"]
    }
    problem = add_part(add_part(problem_of(DEFECT), "動かす"), "残り")
    for index, form in [(1, trial), (2, {**missing, "clues": []})]:
        for key, value in form.items():
            problem = answer(problem, f"ml.parts.{index}.{key}", value)
    picked = [
        advise(
            problem, question_id=f"ml.parts.{index}.role",
            open_writer=FirstLlm()
        )["values"] for index in (0, 1)
    ]
    name = label_of(problem_of({}), "clues", missing["clues"][0])
    last = advise(problem, question_id="ml.parts.2.clues", open_writer=FakeLlm(
        ("記録がある", "ので、"), f"{name}」", "を選びましょう。"
    ))

    assert picked == [["predict"], ["effect"]]
    assert last["text"].endswith(
        VERDICT_HEAD + form_support(problem_of(missing))["text"]
    )


def test_formulas_can_be_recommended() -> None:
    """
    合う雛形が無いときは, 式で組み立てることも勧められ, 学習のコードをどう作
    るかを ML-Quest の文で伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = problem_of(find_form("missing"))
    name = label_of(problem, "role", "compose")
    advice = advise(problem, question_id=f"{PART}.role", open_writer=FakeLlm(
        ("式で書ける", "ので、"), f"{name}」"
    ))
    support = form_support(answer(problem, f"{PART}.role", "compose"))

    assert advice["values"] == ["compose"]
    assert advice["text"].endswith(
        f"「{name}」を選びましょう。{VERDICT_HEAD}{support['text']}"
    )


@pytest.mark.parametrize("form", [DEFECT, ARM])
def test_support_is_the_verdict(form: dict) -> None:
    """
    学習のコードを作れるかの質問には, LLM の文でなく ML-Quest の判定で答える
    ことを確かめる関数

    Parameters
    ----------
    form: dict
        課題の形

    Returns
    ----------
    None
    """
    problem = problem_of(form)
    llm = FakeLlm(kind_name("support"))
    advice = advise(problem, "コードまで作れる？", open_writer=llm)
    support = form_support(problem)

    assert advice["text"] == support["text"] + "".join(support["next"])
    assert len(llm.asked) == 1


def test_support_needs_the_form() -> None:
    """
    判定に要る問いに答えていないときと, 機械学習を使わないときに, 作れると言
    わないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    texts = [
        advise(problem, "作れる？", open_writer=FakeLlm(
            kind_name("support")
        ))["text"] for problem in (
            new_problem("x"), problem_of({"keeps": ["answers"]}),
            answer(new_problem("x"), "ml.use", False),
            answer(new_problem("x"), "ml.use", True)
        )
    ]

    assert texts[0].startswith("「機械学習を使いますか」に答えると")
    assert "「どんな形で出しますか」" in texts[1]
    assert "「何が手元に残れば" not in texts[1]
    assert texts[2].startswith("機械学習を使わない問題")
    assert texts[3].count("「") == 3


@pytest.mark.parametrize("kind, question_id, said", [
    ("empty", f"{PART}.arrival", "任意なので、空のままで構いません。"),
    ("empty", f"{PART}.clues", "作れるかの判定には、この答えも使います"),
    ("empty", "ml.use", "必須なので、答えが要ります"),
    ("other", "ml.use", "問題の設定に何を入れるかだけです"),
    ("review", f"{PART}.shapes", "直す点は見つかっていません")
])
def test_facts_are_not_left_to_the_llm(
    kind: str, question_id: str, said: str
) -> None:
    """
    アプリが答えを持つ質問に, LLM の文を使わないことを確かめる関数

    Parameters
    ----------
    kind: str
        質問の種類
    question_id: str
        迷っている問い
    said: str
        返事に含まれる文

    Returns
    ----------
    None
    """
    llm = FakeLlm(kind_name(kind))
    advice = advise(problem_of(DEFECT), "質問", question_id, llm)

    assert said in advice["text"]
    assert advice["kind"] == kind
    assert len(llm.asked) == 1


def test_review_shows_the_finding() -> None:
    """
    今の答えに ML-Quest の確認があるとき, その文を伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = answer(new_problem("総菜"), "issue.pain", "廃棄が多い")
    for key, value in [
        ("ml.use", True), (f"{PART}.role", "predict"),
        (f"{PART}.output", "value"), (f"{PART}.task", "forecasting"),
        (f"{PART}.evaluation.metric", "accuracy")
    ]:
        problem = answer(problem, key, value)
    advice = advise(
        problem, "これで合ってる？", f"{PART}.evaluation.metric",
        FakeLlm(kind_name("review"))
    )

    assert advice["text"].startswith("見直したほうがよい点があります。")


def test_review_without_a_finding_is_not_final() -> None:
    """
    直す点が無いときは, 後で見つかることがあるとも伝え, 合う雛形を使わない
    答えのときは, 合う雛形があることを伝えるのを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    texts = {
        role: advise(
            answer(problem_of(DEFECT), f"{PART}.role", role),
            "これで合ってる？", f"{PART}.role", FakeLlm(kind_name("review"))
        )["text"] for role in ("predict", "own")
    }
    support = form_support(problem_of(DEFECT))

    assert texts["predict"].startswith("アプリの確認では、今の答えに直す点は")
    assert texts["predict"].endswith("見つかることもあります。")
    assert texts["own"] == f"見直したほうがよい点があります。{support['text']}"


def test_unknown_facts_are_not_made_up() -> None:
    """
    使う人にしか分からない問いと, 課題が書かれていない問題では, 勧めずに何を
    書くかを伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    llm = FakeLlm()
    empty = new_problem("x")
    owner = advise(empty, question_id="issue.owner", open_writer=llm)
    number = advise(empty, question_id="issue.kpi.current", open_writer=llm)
    early = advise(empty, question_id="ml.use", open_writer=llm)

    assert owner["text"].startswith("この答えは、今の設定からは決められません")
    assert number["text"].startswith("この答えは、今の設定からは決められません")
    assert early["text"].startswith("先に「何に困っていますか」に答えて")
    assert llm.asked == []


def test_pairs_are_not_recommended() -> None:
    """
    段のつなぎと, ほかの段から受け取るもののように, いくつもの組を書く問い
    では, 1 つを勧めずに何を書くかを伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    linked = add_part(example_problem("総菜を作る量"), "作る人数")
    received = add_part(problem_of(DEFECT), "腕の動き")
    for key, value in {**ARM, "role": "own"}.items():
        received = answer(received, f"ml.parts.1.{key}", value)
    llm = FakeLlm()

    for problem, key in [(linked, "from"), (received, "uses")]:
        advice = advise(
            problem, question_id=f"ml.parts.1.{key}", open_writer=llm
        )
        assert advice["text"].startswith("この答えは、今の設定からは")
        assert advice["values"] == []
    assert llm.asked == []


def test_columns_come_from_the_data() -> None:
    """
    列を選ぶ問いでは, その段のデータの列だけから選ばせ, 列を書いていなけれ
    ば, 列の名前を作らないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    single = example_problem("総菜を作る量")
    problem = add_part(single, "作る人数")
    columns = single["information"]["columns"]
    named = answer(single, "information.columns", ["売上 (円)", "曜日"])
    llm = FakeLlm(("日ごとの売れ行きを知りたい", "ので、"), f"{columns[0]}」")
    first = advise(
        problem, question_id=f"{PART}.target.column", open_writer=llm
    )
    empty = advise(
        answer(single, "information.columns", []),
        question_id=f"{PART}.target.column", open_writer=FakeLlm()
    )
    listed = advise(
        single, question_id="information.columns", open_writer=FakeLlm()
    )

    # 列の名前の括弧も, 名前の一部として伝わることの確認
    unit = advise(
        named, question_id=f"{PART}.target.column", open_writer=FakeLlm(
            ("売上を知りたい", "ので、"), "売上 (円)」"
        )
    )

    assert "「売上 (円)」を選びましょう。" in unit["text"]
    assert first["values"] == [columns[0]]
    assert set(llm.offered[0]) <= {f"{column}」" for column in columns}
    for advice in (empty, listed):
        assert advice["text"].startswith("この答えは、今の設定からは")
        assert advice["values"] == []


def test_needed_value_is_told() -> None:
    """
    選んだ後に値も入れる選択肢を勧めるときは, その値は決められないと伝える
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    advice = advise(
        example_problem("総菜を作る量"), question_id="action.current",
        open_writer=FakeLlm(("曜日で売れ方が違う", "ので、"), "k 期前と同じ」")
    )

    assert advice["text"] == (
        "今の問題は曜日で売れ方が違うので、「k 期前と同じ」を選びましょう。"
        "ただし、「期の数 k (1 以上の整数)」は今の設定からは決められないので、"
        "根拠のある値を入れてください。"
    )
    assert advice["values"] == ["lag"]


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_every_question_gets_advice(name: str) -> None:
    """
    例の全ての問いで, 何を入れるかを聞くと返事が返ることを確かめる関数

    Parameters
    ----------
    name: str
        ML-Quest の例の名前

    Returns
    ----------
    None
    """
    problem = example_problem(name)
    for question in questions(problem):
        if question["applies"]:
            advice = advise(
                problem, question_id=question["id"], open_writer=FirstLlm()
            )
            assert advice["text"].endswith(("。", "…"))


def test_words_are_recommended() -> None:
    """
    文で答える問いに文を勧め, 問いの題を写しただけの文は勧めないことを確か
    める関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = problem_of(DEFECT)
    texts = [
        advise(problem, question_id=f"{PART}.baseline", open_writer=FakeLlm(
            ("今は人が目で見ている", "ので、"), written
        ))["text"] for written in [
            ("人の目での検査", "」"), ("機械学習を使わない比べる相手", "」"),
            ("人の目", ""), ("このアプリで作れるモデル", "」")
        ]
    ]

    assert texts[0] == (
        "今の問題は今は人が目で見ているので、「人の目での検査」を入れましょう。"
    )
    assert all(
        text.startswith("この答えは、今の設定からは決められません")
        for text in texts[1:]
    )


@pytest.mark.parametrize("words", [
    "問い合わせに対応する担当者", "アプリの通知を送る会員",
    "コードの変更の差分"
])
def test_ordinary_words_are_kept(words: str) -> None:
    """
    作れるかどうかの語に似た語が入った, 普通の答えを勧められることを確かめる
    関数

    Parameters
    ----------
    words: str
        LLM が勧める文

    Returns
    ----------
    None
    """
    advice = advise(
        problem_of(DEFECT), question_id=f"{PART}.baseline",
        open_writer=FakeLlm(("人が見ている", "ので、"), (words, "」"))
    )

    assert advice["text"].endswith(f"「{words}」を入れましょう。")


def test_filling_is_refused() -> None:
    """
    代わりに答えを入れるように頼まれたら断り, 問題の設定を変えないことを確か
    める関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = problem_of(DEFECT)
    before = copy.deepcopy(problem)
    advice = advise(problem, "全部入れて", f"{PART}.method", FakeLlm(
        kind_name("fill"), ("写真が少ない", "ので、"), "一部を微調整」"
    ))

    assert advice["text"].startswith("答えを代わりに入れることはできません。")
    assert problem == before


def test_meaning_is_the_help() -> None:
    """
    言葉の意味の質問には, LLM に説明を書かせず, 問いの説明と, 質問に出てきた
    選択肢の補足だけを返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = problem_of(DEFECT)
    key = f"{PART}.materials"
    question = next(item for item in questions(problem) if item["id"] == key)
    llm = FakeLlm(kind_name("meaning"))
    advice = advise(problem, "表と時系列は何が違うの？", key, llm)

    assert advice["text"] == (
        f"{MEANING_HEAD}{question['help']}"
        "「時系列」の補足は「同じ間隔の記録」です。"
    )
    assert len(llm.asked) == 1


def test_words_that_need_a_fix_are_not_recommended() -> None:
    """
    入れると ML-Quest が見直しを求める文は, 勧めないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = new_problem("x")
    for key, value in (("pain", "予約の席が埋まらない"),
                       ("kpi.name", "空席の割合")):
        problem = answer(problem, f"issue.{key}", value)
    texts = [
        advise(problem, question_id="issue.guard.name", open_writer=FakeLlm(
            ("席が埋まらない", "ので、"), (words, "」")
        ))["text"] for words in ("空席の割合", "断った予約の数")
    ]

    assert texts[0].startswith("この答えは、今の設定からは決められません。")
    assert texts[1].endswith("「断った予約の数」を入れましょう。")


def test_command_prints_the_advice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str]
) -> None:
    """
    端末のコマンドが返事だけを表示し, 問題の設定のファイルを変えないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時フォルダ
    monkeypatch: pytest.MonkeyPatch
        LLM を代わりに差し替えるのに使う
    capsys: pytest.CaptureFixture[str]
        表示された文を読むのに使う

    Returns
    ----------
    None
    """
    file = tmp_path / "problem.yaml"
    save_problem(problem_of(DEFECT), file)
    before = file.read_bytes()
    llm = FakeLlm(kind_name("empty"))
    monkeypatch.setattr("ml_advisor.llm.open_writer", llm)

    code = main([str(file), "空でいい？", "--question", "ml.use"])

    assert code == 0
    assert capsys.readouterr().out.startswith("この問いは必須なので")
    assert "空でいい？" in llm.asked[0][1]
    assert file.read_bytes() == before


def test_question_can_be_written_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    質問を --question の後ろに書いても LLM に渡ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時フォルダ
    monkeypatch: pytest.MonkeyPatch
        LLM を代わりに差し替えるのに使う

    Returns
    ----------
    None
    """
    file = tmp_path / "problem.yaml"
    save_problem(problem_of(DEFECT), file)
    llm = FakeLlm(kind_name("empty"))
    monkeypatch.setattr("ml_advisor.llm.open_writer", llm)

    assert main([str(file), "--question", "ml.use", "空でいい？"]) == 0
    assert "空でいい？" in llm.asked[0][1]


@pytest.mark.parametrize("args, said", [
    (["nothing.yaml"], "nothing.yaml が見つかりません。"),
    (["problem.yaml", "--question", "ml.typo"], "今の問題にはありません"),
    (["problem.yaml", "作れる？"], "モデルがありません"),
    (["broken.yaml"], "broken.yaml を読めません。"),
    (["sjis.yaml"], "sjis.yaml を読めません。"),
    (["closed.yaml"], "closed.yaml を開けません。"),
    (["other.yaml"], "問題のファイルではありません")
])
def test_command_tells_what_is_wrong(
    args: list[str], said: str, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    返事を出せないとき, 端末のコマンドが理由だけを表示して失敗で終わること
    を確かめる関数

    Parameters
    ----------
    args: list[str]
        コマンドの引数
    said: str
        表示される文に含まれる語
    tmp_path: Path
        一時フォルダ
    monkeypatch: pytest.MonkeyPatch
        LLM を代わりに差し替えるのに使う
    capsys: pytest.CaptureFixture[str]
        表示された文を読むのに使う

    Returns
    ----------
    None
    """
    save_problem(problem_of(DEFECT), tmp_path / "problem.yaml")
    (tmp_path / "broken.yaml").write_text("name: [", encoding="utf-8")
    (tmp_path / "sjis.yaml").write_bytes("name: 解約".encode("cp932"))
    (tmp_path / "other.yaml").write_text("name: x", encoding="utf-8")
    (tmp_path / "closed.yaml").touch(mode=0o000)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ml_advisor.llm.open_writer", raise_missing)

    code = main(args)
    shown = capsys.readouterr()

    assert code == 1
    assert shown.out == ""
    assert said in shown.err
    assert "Traceback" not in shown.err


def raise_missing(system: str, user: str) -> nullcontext:
    """
    モデルの無い PC の LLM の代わりの関数

    Parameters
    ----------
    system: str
        役割と決まり
    user: str
        問題の設定と質問

    Raises
    ----------
    LlmMissingError
        いつも
    """
    raise LlmMissingError("モデルがありません。")
