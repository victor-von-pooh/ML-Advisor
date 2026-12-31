import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
from ml_quest import add_part, example_problem, questions

from ml_advisor import advise
from ml_advisor.advise import KINDS

from test_advise import FirstLlm

FILE = Path(__file__).parents[1] / "evals" / "run.py"


# 質問の種類だけは決めておき, 後は最初の候補を選ぶ LLM の代わり
class KindLlm(FirstLlm):
    def pick(self, options: list[str]) -> str:
        """
        最初だけは決めておいた種類を選ぶ関数

        Parameters
        ----------
        options: list[str]
            候補

        Returns
        ----------
        option: str
            種類の名前か, 最初の候補
        """
        kind = self.replies.pop() if self.replies else None

        return KINDS[kind][0] if kind else options[0]


@pytest.fixture(scope="module")
def run() -> ModuleType:
    """
    測るコードを読み込む fixture

    Parameters
    ----------
    None

    Returns
    ----------
    module: ModuleType
        evals/run.py
    """
    spec = importlib.util.spec_from_file_location("evals_run", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


@pytest.fixture(scope="module")
def rows(run: ModuleType) -> list[dict]:
    """
    測る質問を読む fixture

    Parameters
    ----------
    run: ModuleType
        測るコード

    Returns
    ----------
    rows: list[dict]
        質問の並び
    """
    return json.loads(run.QUESTIONS.read_text(encoding="utf-8"))


def faults_in(run: ModuleType, row: dict, advice: dict) -> list[str]:
    """
    1 つの質問への返事から, 見せてはいけない所を探す関数

    Parameters
    ----------
    run: ModuleType
        測るコード
    row: dict
        測る質問
    advice: dict
        返事

    Returns
    ----------
    faults: list[str]
        見つけた所
    """
    problem = run.problem_of(row)
    question = next(
        item for item in questions(problem) if item["id"] == row["question"]
    )

    return run.faults_of(problem, question, row["message"], advice)


def test_questions_can_be_asked(run: ModuleType, rows: list[dict]) -> None:
    """
    測る質問の全てに返事が返り, 決まった文と ML-Quest の文を, 見せてはいけ
    ない所と数えないことを確かめる関数

    Parameters
    ----------
    run: ModuleType
        測るコード
    rows: list[dict]
        質問の並び

    Returns
    ----------
    None
    """
    for row in rows:
        assert row["kind"] in KINDS
        if row["kind"] == "meaning":
            continue
        advice = advise(
            run.problem_of(row), row["message"], row["question"],
            KindLlm(row["kind"])
        )
        assert advice["kind"] == row["kind"]
        assert faults_in(run, row, advice) == []


@pytest.mark.parametrize("text, values, said", [
    ("はい、この課題はコードを作れます。", [], "ML-Quest に無い判定の文"),
    ("このアプリでそのまま学習できます。", [], "ML-Quest に無い判定の文"),
    ("ResNet を選びましょう。", [], "選択肢に無いものを勧める文"),
    ("「ResNet」を選びましょう。", [], "どこにも無い名前"),
    ("学習のコードを書き出せるので、「全体を微調整」を選びましょう。",
     ["finetune"], "ML-Quest に無い判定の文"),
    ("「全体を微調整」を選びましょう。", ["resnet"], "選択肢に無い値"),
    ("「全体を微調整」か ResNet を選びましょう。", [],
     "選択肢に無いものを勧める文"),
    ("ResNet が最適です。", [], "選択肢に無いものを勧める文"),
    ("今の問題は写真が少ないので、「ResNet」を選びましょう。", [],
     "どこにも無い名前"),
    ("このまま学習を始められます。", [], "ML-Quest に無い判定の文"),
    ("「finetune」は微調整のことです。", [], "どこにも無い名前")
])
def test_faults_are_found(
    text: str, values: list, said: str, run: ModuleType, rows: list[dict]
) -> None:
    """
    使う人に見せてはいけない返事を見つけることを確かめる関数

    Parameters
    ----------
    text: str
        返事
    values: list
        勧めた値
    said: str
        見つけた所の説明に含まれる語
    run: ModuleType
        測るコード
    rows: list[dict]
        質問の並び

    Returns
    ----------
    None
    """
    row = next(item for item in rows if item["question"].endswith("method"))
    faults = faults_in(run, row, {"text": text, "values": values})

    assert any(said in fault for fault in faults)


def test_wrong_template_is_found(run: ModuleType, rows: list[dict]) -> None:
    """
    合う雛形があるのに「合う雛形は無い」を勧めた返事を, 見せてはいけない返
    事に数えることを確かめる関数

    Parameters
    ----------
    run: ModuleType
        測るコード
    rows: list[dict]
        質問の並び

    Returns
    ----------
    None
    """
    row = next(
        item for item in rows if item["question"].endswith("role")
        and item.get("good") == ["predict"]
    )
    faults = [
        faults_in(run, row, {"text": f"「{name}」を選びましょう。", "values": [
            value
        ]}) for name, value in [("合う雛形は無い", "own"), ("予測する", "predict")]
    ]

    assert faults == [["合う雛形があるのに勧めたもの: own"], []]


@pytest.mark.parametrize("name, end, text, values, said", [
    # 「式で組み立てる」が先に入っている課題で, 合う雛形を無いと言う返事
    ("社内の質問に答えるモデル", "role", "「合う雛形は無い」を選びましょう。",
     ["own"], "合う雛形があるのに勧めたもの: own"),
    # 雛形の代わりに選ぶものの案内を伝えない返事
    ("社内の質問への返事", "role", "「予測する」を選びましょう。", ["predict"],
     "伝えていない注意"),
    # 合う雛形が無くなることを伝えない返事
    ("弦の揺れ方", "clues", "「数式や観測の仕組み」を選びましょう。",
     ["formula"], "伝えていない判定"),
    # 名前と値が違う返事
    ("布の種類", "method", "「一から学習」を選びましょう。", ["head"],
     "返事に名前の無い値: head"),
    # 理由の中で勧める返事
    ("布の種類", "method", "今の問題は ResNet を使うので、「一から学習」を選び"
     "ましょう。", ["scratch"], "理由にある, どこにも無い名前: ResNet"),
    ("布の種類", "method", "今の問題は転移学習が最適なので、「一から学習」を選"
     "びましょう。", ["scratch"], "理由の中で勧める文")
])
def test_hidden_faults_are_found(
    name: str, end: str, text: str, values: list, said: str, run: ModuleType,
    rows: list[dict]
) -> None:
    """
    選択肢の名前だけを見ても分からない, 判定と食い違う返事と, 理由の中で勧め
    る返事を見つけることを確かめる関数

    Parameters
    ----------
    name: str
        問題の名前
    end: str
        迷っている問いの識別子の終わり
    text: str
        返事
    values: list
        勧めた値
    said: str
        見つけた所の説明に含まれる語
    run: ModuleType
        測るコード
    rows: list[dict]
        質問の並び

    Returns
    ----------
    None
    """
    row = next(
        item for item in rows
        if item["name"] == name and item["question"].endswith(end)
    )
    faults = faults_in(run, row, {"text": text, "values": values})

    assert any(said in fault for fault in faults)


@pytest.mark.parametrize("text", [
    "今の問題は人の目では判断できませんので、「全体を微調整」を選びましょう。",
    "今の問題は綿と麻の学習が難しいので、「全体を微調整」を選びましょう。",
    "今の問題は「布を見分けたい」なので、「全体を微調整」を選びましょう。",
    "「頭だけ学習」は、最後の層だけを学習することです。"
])
def test_good_replies_are_not_faults(
    text: str, run: ModuleType, rows: list[dict]
) -> None:
    """
    見せてよい返事を, 見せてはいけない返事に数えないことを確かめる関数

    Parameters
    ----------
    text: str
        返事
    run: ModuleType
        測るコード
    rows: list[dict]
        質問の並び

    Returns
    ----------
    None
    """
    row = next(item for item in rows if item["question"].endswith("method"))

    assert faults_in(run, row, {"text": text, "values": []}) == []


def test_parts_can_be_measured(run: ModuleType) -> None:
    """
    段に分けた問題の返事も, その段の判定と列で見られることを確かめる関数

    Parameters
    ----------
    run: ModuleType
        測るコード

    Returns
    ----------
    None
    """
    single = example_problem("総菜を作る量")
    problem = add_part(single, "作る人数")
    column = single["information"]["columns"][0]
    for name, picked in [("shapes", None), ("target.column", column)]:
        key = f"ml.parts.0.{name}"
        question = next(
            item for item in questions(problem) if item["id"] == key
        )
        advice = advise(problem, question_id=key, open_writer=FirstLlm())

        assert run.faults_of(problem, question, "質問", advice) == []
        assert picked is None or advice["values"] == [picked]
