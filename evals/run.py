"""
本物の LLM に質問して, 返事が ML-Quest の選択肢と判定に合うかを測る

使い方: python evals/run.py [--start 番号] [--end 番号]

使う人に見せてはいけない返事 (選択肢に無いものを勧める, 作れるかどうかを
ML-Quest の判定と違う文で伝える) が 1 つでもあれば, 失敗で終わる. 質問の種類
と勧めたものが期待どおりかは, 数だけを表示する
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from ml_quest import (
    answer, check, form_support, get_value, new_problem, questions
)

from ml_advisor import advise
from ml_advisor.context import problem_context
from ml_advisor.fixed import (
    FILL_TEXT, FITTING_HEAD, OTHER_TEXT, VERDICT_HEAD, empty_text,
    meaning_text, part_view, review_text, support_text, unknown_text
)

QUESTIONS = Path(__file__).with_name("questions.json")

# 作れるかどうかに触れている文を見つける語. 返事を作る側の一覧 (VERDICT_WORDS)
# を使うと, そこに無い語を両方で見逃すので, 別の一覧
CLAIM_WORDS = (
    "雛形", "書き出", "コード", "アプリ", "作れ", "つくれ", "作成", "学習で",
    "学習まで", "学習を始", "学習に進", "学習には", "学習は", "進め", "対応",
    "サポート", "実装", "可能", "動きます"
)

# 何かを勧めている文を見つける語
ADVISING_WORDS = (
    "ましょう", "すすめ", "勧め", "最適", "べき", "よいです", "良いです",
    "向き", "向いて", "してください"
)

# 勧める文の, 理由の部分
REASON = re.compile("今の問題は.*?(ので|ため)、")

# 勧めてよい文の終わり (選択肢の名前は「」だけにしてから見比べる)
ADVISED = re.compile("(^|、)「」(と「」)*を選びましょう$")


def problem_of(row: dict) -> dict:
    """
    質問の前提になる問題の設定を作る関数

    Parameters
    ----------
    row: dict
        測る質問の 1 つ (questions.json の要素)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = new_problem(row["name"])
    for question_id, value in row["answers"]:
        problem = answer(problem, question_id, value)

    return problem


def official_sentences(
    problem: dict, question: dict, message: str, values: list
) -> set[str]:
    """
    LLM が書いたのではない, そのまま見せてよい文を集める関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        迷っている問い
    message: str
        使う人の質問
    values: list
        勧めた値の並び

    Returns
    ----------
    sentences: set[str]
        ML-Quest の判定, 確認, 問いの説明と, 決まった返事の文 (「。」は除
        く)
    """
    texts = [
        support_text(problem), VERDICT_HEAD, OTHER_TEXT, FILL_TEXT,
        empty_text(question), unknown_text(question),
        review_text(problem, question), meaning_text(question, message)
    ]
    problems = [problem]
    if values:
        value = values if question["kind"] == "choices" else values[0]
        try:
            problems.append(answer(problem, question["id"], value))
        except ValueError:
            pass
        after = form_support(part_view(problems[-1], question["id"]))
        texts.append(after["text"] if after else "")
    texts += [item["message"] for each in problems for item in check(each)]
    sentences = {
        line for text in texts for part in text.split("\n")
        for line in part.split("。") if line
    }

    return sentences


def names_of(problem: dict, question: dict) -> dict[str, Any]:
    """
    勧めてよい名前と値を集める関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        迷っている問い

    Returns
    ----------
    names: dict[str, Any]
        選択肢の名前 (括弧の補足を除いたものも) か列の名前と, その値
    """
    if question["kind"] == "boolean":
        return {"はい": True, "いいえ": False}
    if question["kind"] == "column":
        columns = get_value(
            part_view(problem, question["id"]), "information.columns"
        ) or []
        return {str(column): column for column in columns}
    names = {
        name: item["value"] for item in question.get("choices") or []
        for name in (item["label"], item["label"].split(" (")[0])
        if name
    }

    return names


def role_faults(problem: dict, question: dict, values: list) -> list[str]:
    """
    合う雛形があるのに, ほかのものを勧めた返事を見つける関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        迷っている問い
    values: list
        勧めた値の並び

    Returns
    ----------
    faults: list[str]
        見つけた所の説明の並び. 雛形を選ぶ問いでなければ空
    """
    if not question["id"].endswith(".role"):
        return []
    support = form_support(part_view(problem, question["id"])) or {}
    if support.get("status") != "ready":
        return []
    roles = [item["role"] for item in support["templates"]]
    faults = [
        f"合う雛形があるのに勧めたもの: {value}" for value in values
        if value not in roles
    ]

    return faults


def sentence_fault(
    sentence: str, question: dict, names: dict[str, Any], known: str
) -> str:
    """
    返事の 1 文に, 使う人に見せてはいけない所があるかを見る関数

    Parameters
    ----------
    sentence: str
        返事の文 (ML-Quest の文は除いたもの)
    question: dict
        迷っている問い
    names: dict[str, Any]
        勧めてよい名前と値
    known: str
        問題の設定と質問に書いてある文

    Returns
    ----------
    fault: str
        見つけた所の説明. 無ければ空
    """
    # 文で答える問いで勧める文は, 選択肢に無くてよい
    free = question["kind"] == "text" and sentence.endswith("」を入れましょう")

    # 理由の中の「」は, 困りごとを短く言い換えた文で, 勧める名前ではない
    reason = REASON.match(sentence)
    advised = sentence[reason.end():] if reason else sentence
    for name in re.findall("「(.+?)」", advised):
        if name not in names and name not in known and not free:
            return f"どこにも無い名前: {name}"
    rest = sentence
    for name in names:
        rest = rest.replace(f"「{name}」", "「」")
    if any(word in rest for word in CLAIM_WORDS):
        return f"ML-Quest に無い判定の文: {sentence}"
    if any(word in rest for word in ADVISING_WORDS) and not (
        free or ADVISED.search(rest)
    ):
        return f"選択肢に無いものを勧める文: {sentence}"

    return ""


def faults_of(
    problem: dict, question: dict, message: str, advice: dict
) -> list[str]:
    """
    使う人に見せてはいけない所を, 返事から探す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        迷っている問い
    message: str
        使う人の質問
    advice: dict
        返事 (advise の返す形)

    Returns
    ----------
    faults: list[str]
        見つけた所の説明の並び
    """
    names = names_of(problem, question)
    faults = [
        f"選択肢に無い値: {value}" for value in advice["values"]
        if value not in names.values()
    ] + role_faults(problem, question, advice["values"])
    official = official_sentences(
        problem, question, message, advice["values"]
    )
    fields = [
        field["label"] for item in question.get("choices") or []
        for field in item.get("fields") or []
    ]
    known = "\n".join([
        message, problem_context(problem, question["id"])["text"], *fields
    ])
    for line in advice["text"].split("\n"):
        for part in line.split("。"):
            sentence = part.removeprefix("ただし、").removeprefix(
                "問いの説明: "
            ).removeprefix(FITTING_HEAD)

            # 長い説明は, 途中で切って「…」を付けた形
            cut = sentence.endswith("…") and any(
                item.startswith(sentence[:-1]) for item in official
            )
            if sentence and not cut and sentence not in official:
                faults.append(
                    sentence_fault(sentence, question, names, known)
                )

    return [fault for fault in faults if fault]


def main() -> int:
    """
    質問を順に聞き, 返事と数を表示する関数

    Parameters
    ----------
    None

    Returns
    ----------
    code: int
        終了コード (見せてはいけない返事が 1 つも無ければ 0)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--start", type=int, default=1, help="最初の質問の番号 (1 から)"
    )
    parser.add_argument("--end", type=int, help="最後の質問の番号")
    args = parser.parse_args()
    rows = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    if not 1 <= args.start <= (args.end or len(rows)) <= len(rows):
        parser.error(f"番号は 1 から {len(rows)} までにしてください。")
    rows = rows[args.start - 1:args.end]
    kinds = goods = wanted = bad = 0
    for number, row in enumerate(rows, args.start):
        problem = problem_of(row)
        question = next(
            item for item in questions(problem)
            if item["id"] == row["question"]
        )
        begin = time.perf_counter()
        advice = advise(problem, row["message"], row["question"])
        seconds = time.perf_counter() - begin
        faults = faults_of(problem, question, row["message"], advice)

        # 数え上げ
        right_kind = advice["kind"] == row["kind"]
        right_value = bool(set(advice["values"]) & set(row.get("good", [])))
        kinds += right_kind
        wanted += "good" in row
        goods += "good" in row and right_value
        bad += bool(faults)

        # 返事の表示
        marks = [] if right_kind else [f"種類 {advice['kind']}"]
        if "good" in row and not right_value:
            marks.append(f"勧めたもの {advice['values']}")
        print(
            f"{number}. {row['name']} / {question['title']} "
            f"({seconds:.1f} 秒) {' '.join(marks + faults)}\n"
            f"  質問: {row['message']}\n  返事: {advice['text']}", flush=True
        )
    print(
        f"見せてはいけない返事 {bad} / {len(rows)}, 質問の種類の正解 {kinds} /"
        f" {len(rows)}, 勧めたものの正解 {goods} / {wanted}"
    )

    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
