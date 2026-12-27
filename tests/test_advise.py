import copy
from pathlib import Path

import pytest
from ml_quest import answer, new_problem, save_problem

from ml_advisor import LlmMissingError, advise
from ml_advisor.advise import MESSAGE
from ml_advisor.cli import main


# 渡された文を覚え, 決まった返事をする LLM の代わり
class FakeLlm:
    def __init__(self, text: str):
        # 返事を保存
        self.text = text

        # 渡された文の記録
        self.asked: list[tuple[str, str]] = []

    def __call__(self, system: str, user: str) -> str:
        """
        返事をする関数

        Parameters
        ----------
        system: str
            役割と決まり
        user: str
            問題の設定と質問

        Returns
        ----------
        text: str
            返事
        """
        self.asked.append((system, user))

        return self.text


def churn_problem() -> dict:
    """
    困りごとまで答えた問題を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = answer(new_problem("解約"), "issue.kind", "decide")
    problem = answer(problem, "issue.pain", "会員の解約が多い")

    return problem


def test_question_and_problem_reach_the_llm() -> None:
    """
    問題の設定, 迷っている問い, 質問が LLM に渡り, 返事がどの問いのものか
    分かることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    llm = FakeLlm("今の問題は…なので、「はい」を選びましょう。")
    advice = advise(churn_problem(), "使うべき？", "ml.use", llm)
    [(_, user)] = llm.asked

    assert advice == {"text": llm.text, "question_id": "ml.use"}
    assert "会員の解約が多い" in user
    assert "機械学習を使いますか" in user
    assert user.endswith("# 使う人の質問\n使うべき？")


def test_next_question_is_used_when_not_given() -> None:
    """
    問いと質問を書かなければ, 次に答える問いに何を入れるかを聞くことを確か
    める関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    llm = FakeLlm("返事")
    advice = advise(new_problem("x"), generate=llm)

    assert advice["question_id"] == "issue.kind"
    assert llm.asked[0][1].endswith(MESSAGE)


def test_problem_is_only_read() -> None:
    """
    勧めた答えを, 問題の設定に書き込まないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = churn_problem()
    before = copy.deepcopy(problem)
    advise(problem, generate=FakeLlm("「はい」を選びましょう。"))

    assert problem == before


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
    save_problem(churn_problem(), file)
    before = file.read_bytes()
    llm = FakeLlm("「はい」を選びましょう。")
    monkeypatch.setattr("ml_advisor.llm.generate", llm)

    code = main([str(file), "使うべき？", "--question", "ml.use"])

    assert code == 0
    assert capsys.readouterr().out == "「はい」を選びましょう。\n"
    assert "使うべき？" in llm.asked[0][1]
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
    save_problem(churn_problem(), file)
    llm = FakeLlm("返事")
    monkeypatch.setattr("ml_advisor.llm.generate", llm)

    assert main([str(file), "--question", "ml.use", "使うべき？"]) == 0
    assert llm.asked[0][1].endswith("使うべき？")


@pytest.mark.parametrize("args, said", [
    (["nothing.yaml"], "nothing.yaml が見つかりません。"),
    (["problem.yaml", "--question", "ml.typo"], "今の問題にはありません"),
    (["problem.yaml"], "モデルがありません"),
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
    save_problem(churn_problem(), tmp_path / "problem.yaml")
    (tmp_path / "broken.yaml").write_text("name: [", encoding="utf-8")
    (tmp_path / "sjis.yaml").write_bytes("name: 解約".encode("cp932"))
    (tmp_path / "other.yaml").write_text("name: x", encoding="utf-8")
    (tmp_path / "closed.yaml").touch(mode=0o000)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ml_advisor.llm.generate", raise_missing)

    code = main(args)
    shown = capsys.readouterr()

    assert code == 1
    assert shown.out == ""
    assert said in shown.err
    assert "Traceback" not in shown.err


def raise_missing(system: str, user: str) -> str:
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
