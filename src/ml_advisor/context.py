"""
問題の設定を, LLM に渡す文にする

問い, 選択肢, 使える雛形の判定は, 毎回 ML-Quest から受け取る. ML-Quest の
問いか雛形が増えれば, ここを直さなくても渡す中身が増える
"""
import json
from typing import Any, Optional

from ml_quest import (
    check, form_support, get_value, is_chained, part_problem, questions
)

# 1 つの答えの長さの上限 (文字). 長い答えの 1 つで, ほかの答えが入らなくなる
# のを防ぐため
ANSWER_LIMIT = 200

# 問いの説明の長さの上限 (文字)
HELP_LIMIT = 500

# 答えの並びの長さの上限 (文字). 小さい LLM は, 渡す文が長いほど遅くなり,
# 関係のない答えに引きずられるため
ANSWERS_LIMIT = 1500

# 種類を 1 つ選び, その種類の欄に値を入れる問いの種類
TYPED_KINDS = ("decision", "baseline")

# 選択肢の見出し. ここに無い種類の問いは, 選択肢から 1 つを選ぶ
CHOICE_HEADS = {
    "choices": "選択肢 (当てはまるものを全て選ぶ):",
    "links": "使える前の段の出力 (この段の入力の列と組にする。何組でもよい):",
    "uses": "受け取れるもの (下に並べた段と組にする。何組でもよい):",
}


def shorten(text: str, limit: int) -> str:
    """
    長い文を, 文の切れ目で短くする関数

    Parameters
    ----------
    text: str
        元の文
    limit: int
        長さの上限 (文字)

    Returns
    ----------
    short: str
        上限までの文. 切ったときは終わりに「…」を付ける
    """
    if len(text) <= limit:
        return text

    # 上限までにある最後の文の終わり (途中で切れた文を読ませないため)
    head = text[:limit]
    end = head.rfind("。")
    short = (head[:end + 1] if end >= 0 else head) + "…"

    return short


def label_of(value: Any, choices: list[dict]) -> str:
    """
    選択肢の値を, 画面に出る名前にする関数

    Parameters
    ----------
    value: Any
        答えの値
    choices: list[dict]
        問いの選択肢 (value と label)

    Returns
    ----------
    label: str
        選択肢の名前. 選択肢に無い値 (自分の言葉の答え) はそのまま
    """
    label = next(
        (str(item["label"]) for item in choices if item["value"] == value),
        str(value)
    )

    return label


def lever_text(lever: dict) -> str:
    """
    課題の原因と打ち手の組を文にする関数

    Parameters
    ----------
    lever: dict
        原因 cause, 打ち手 lever, 機械学習を使うか ml

    Returns
    ----------
    text: str
        「原因 → 打ち手 (機械学習を使う)」の形の文
    """
    text = f"{lever.get('cause')} → {lever.get('lever')}"
    if lever.get("ml"):
        text += " (機械学習を使う)"

    return text


def typed_answer(value: dict, choices: list[dict]) -> str:
    """
    種類と, その種類の欄の値を持つ答えを文にする関数

    Parameters
    ----------
    value: dict
        種類 type と, 欄の値 (行動の損得と制約か, データで書いた今のやり方)
    choices: list[dict]
        種類の選択肢 (欄の並び fields を持つ)

    Returns
    ----------
    text: str
        「種類 (欄の名前: 値、欄の名前: 値)」の形の文. 種類が今の選択肢に
        無ければ, 選べなくなったことだけの文
    """
    # 前の答えを変えると, 選んであった種類が選択肢から消えることがある. 内部
    # の値しか残っていないので, 値は出さない
    chosen = next(
        (item for item in choices if item["value"] == value.get("type")), None
    )
    if chosen is None:
        return "前に選んだ答えは、今の選択肢にありません"
    fields = [
        f"{field['label']}: {label_of(value[field['key']], field_choices)}"
        for field in chosen.get("fields") or []
        for field_choices in [field.get("choices") or []]
        if value.get(field["key"]) is not None
    ]
    text = str(chosen["label"])
    if fields:
        text += f" ({'、'.join(fields)})"

    return text


def link_text(link: dict) -> str:
    """
    前の段の出力とこの段の入力の組を文にする関数

    Parameters
    ----------
    link: dict
        前の段の名前 part, その段の出力の列 output, この段の入力の列 column
        (選択肢には column が無い)

    Returns
    ----------
    text: str
        「「段の名前」の段の「出力の列」 → この段の「入力の列」」の形の文
    """
    text = f"「{link['part']}」の段の「{link['output']}」"
    if link.get("column"):
        text += f" → この段の「{link['column']}」"

    return text


def use_text(use: dict, choices: list[dict]) -> str:
    """
    ほかの段から受け取るものを文にする関数

    Parameters
    ----------
    use: dict
        段の名前 part, 受け取るもの gives, 使い方 how (任意)
    choices: list[dict]
        受け取るものの選択肢

    Returns
    ----------
    text: str
        「「段の名前」の段の受け取るもの (使い方: 使い方の文)」の形の文
    """
    text = f"「{use['part']}」の段の{label_of(use['gives'], choices)}"
    if use.get("how"):
        text += f" (使い方: {use['how']})"

    return text


def answer_text(question: dict) -> str:
    """
    答えを, 画面で読める言葉にする関数

    Parameters
    ----------
    question: dict
        答えのある問い (ML-Quest の questions の 1 つ)

    Returns
    ----------
    text: str
        答えの文 (選択肢は値でなく名前にする. LLM が内部の値を返事に
        書かないようにするため)
    """
    value = question["value"]
    choices = question.get("choices") or []
    if question.get("value_label") is not None:
        text = str(question["value_label"])
    elif isinstance(value, bool):
        text = "はい" if value else "いいえ"
    elif isinstance(value, (int, float)):
        text = f"{value:,}"
    elif question["kind"] in TYPED_KINDS and isinstance(value, dict):
        text = typed_answer(value, choices)
    elif question["kind"] == "levers" and isinstance(value, list):
        text = "、".join(lever_text(lever) for lever in value)
    elif question["kind"] == "links" and isinstance(value, list):
        text = "、".join(link_text(link) for link in value)
    elif question["kind"] == "uses" and isinstance(value, list):
        text = "、".join(use_text(use, choices) for use in value)
    elif isinstance(value, list) and not any(
        isinstance(item, (dict, list)) for item in value
    ):
        text = "、".join(label_of(item, choices) for item in value)
    elif isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)

    return shorten(text, ANSWER_LIMIT)


def open_question(
    problem: dict, question_id: Optional[str] = None
) -> Optional[dict]:
    """
    使う人が迷っている問いを決める関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question_id: Optional[str] = None
        問いの識別子. None なら, 次に答える問い

    Returns
    ----------
    question: Optional[dict]
        問い (ML-Quest の questions の 1 つ). 答える問いが残っていなければ
        None

    Raises
    ----------
    ValueError
        question_id の問いが, 今の問題に無い場合
    """
    asked = [item for item in questions(problem) if item["applies"]]
    if question_id is None:
        question = next(
            (item for item in asked if not item["answered"]
             and (item["required"] or item["ask"])), None
        )
        return question
    question = next(
        (item for item in asked if item["id"] == question_id), None
    )
    if question is None:
        raise ValueError(
            f"問い {question_id} は、今の問題にはありません。"
        )

    return question


def part_of(question_id: str) -> Optional[str]:
    """
    問いがどの段のものかを取り出す関数

    Parameters
    ----------
    question_id: str
        問いの識別子 (段の問いは ml.parts.番号.名前)

    Returns
    ----------
    part: Optional[str]
        段の番号. 段の問いでなければ None
    """
    words = question_id.split(".")
    part = words[2] if words[:2] == ["ml", "parts"] else None

    return part


def part_head(problem: dict, question_id: str) -> str:
    """
    段に分けた問題で, 文がどの段のことかを示す頭の語を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question_id: str
        問いの識別子

    Returns
    ----------
    head: str
        「「段の名前」の段: 」. 段に分けていないか, 段の問いでなければ空
    """
    part = part_of(question_id)
    if part is None or not is_chained(problem):
        return ""
    name = get_value(problem, f"ml.parts.{part}.id")
    head = f"「{name or f'{int(part) + 1} 段目'}」の段: "

    return head


def answer_order(item: dict, question: Optional[dict]) -> int:
    """
    答えを, 迷っている問いに近い順に並べるための番号を返す関数

    Parameters
    ----------
    item: dict
        答えのある問い
    question: Optional[dict]
        迷っている問い

    Returns
    ----------
    order: int
        小さいほど先に渡す. 課題そのものと機械学習を使うかは, どの問いで
        も根拠になるので最初
    """
    if item["section"] == 1 or item["id"] == "ml.use" or question is None:
        return 0
    same_part = part_of(item["id"]) == part_of(question["id"])
    if item["section"] == question["section"] and same_part:
        return 1
    order = 2 if same_part else 3

    return order


def answer_lines(problem: dict, question: Optional[dict] = None) -> list[str]:
    """
    今の答えを, 迷っている問いに近いものから上限まで並べる関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: Optional[dict] = None
        迷っている問い

    Returns
    ----------
    lines: list[str]
        「問い: 答え」の並び (画面に出る順). 上限を超えて省いたときは,
        省いたことと数を最後に書く (LLM が, 答えていないと取り違えないよう
        にするため)
    """
    # 迷っている問いを除いた, 今の答え (その問いの答えは問いと一緒に渡すた
    # め. 2 度書くと, LLM がその答えをそのまま勧めやすい)
    answered = [
        item for item in questions(problem)
        if item["applies"] and item["answered"]
        and (question is None or item["id"] != question["id"])
    ]
    texts = [
        f"{part_head(problem, item['id'])}{item['title']}: "
        f"{answer_text(item)}" for item in answered
    ]

    # 近い順に, 上限までの選択
    kept: set[int] = set()
    length = 0
    for index in sorted(
        range(len(answered)),
        key=lambda index: (answer_order(answered[index], question), index)
    ):
        length += len(texts[index])
        if kept and length > ANSWERS_LIMIT:
            break
        kept.add(index)
    lines = [text for index, text in enumerate(texts) if index in kept]
    if len(kept) < len(texts):
        lines.append(
            f"(ほかに {len(texts) - len(kept)} 問に答えてありますが、ここでは"
            "省いています)"
        )

    return lines


def verdicts(problem: dict) -> list[dict]:
    """
    学習のコードを書き出せるかの, ML-Quest の判定を段ごとに集める関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        段の頭の語 head (段に分けていなければ空) と, ML-Quest の
        form_support の答え support の並び. 課題の形に答え終えていない段は
        入れない
    """
    chained = is_chained(problem)
    count = len(problem["ml"]["parts"]) if chained else 1
    supports = [
        form_support(part_problem(problem, index) if chained else problem)
        for index in range(count)
    ]
    found = [
        {"head": part_head(problem, f"ml.parts.{index}.id"),
         "support": support}
        for index, support in enumerate(supports) if support is not None
    ]

    return found


def verdict_lines(found: list[dict]) -> list[str]:
    """
    ML-Quest の判定を, LLM に渡す文の並びにする関数

    Parameters
    ----------
    found: list[dict]
        段ごとの判定 (verdicts の返す形)

    Returns
    ----------
    lines: list[str]
        判定の文と, 次にできること. ML-Quest の文をそのまま使う
    """
    lines = []
    for item in found:
        support = item["support"]
        lines.append(item["head"] + support["text"])
        lines += [
            f"{item['head']}次にできること: {text}"
            for text in support["next"]
        ]

    return lines


def choice_line(choice: dict) -> str:
    """
    選択肢の 1 つを文にする関数

    Parameters
    ----------
    choice: dict
        選択肢 (label と, あれば注記 note, 必要な値の欄 fields. 段のつなぎ
        では part と output)

    Returns
    ----------
    line: str
        名前と注記と, 選んだときに必ず要る値
    """
    # 段のつなぎの選択肢は名前を持たず, 前の段と出力の列の組
    if "label" not in choice:
        return link_text(choice)
    line = str(choice["label"])
    if choice.get("note"):
        line += f" [{choice['note']}]"
    needed = [
        str(field["label"]) for field in choice.get("fields") or []
        if field.get("required")
    ]
    if needed:
        line += f" [必要な値: {'、'.join(needed)}]"

    return line


def question_lines(problem: dict, question: dict) -> list[str]:
    """
    迷っている問いを, LLM に渡す文の並びにする関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        迷っている問い

    Returns
    ----------
    lines: list[str]
        題 (必須か任意か), 説明, 選び方, 選択肢, 今の答え, 答えへの確認の文
    """
    lines = [
        f"{part_head(problem, question['id'])}{question['title']} "
        f"({'必須' if question['required'] else '任意。空のままでもよい'})"
    ]
    if question.get("help"):
        lines.append(shorten(str(question["help"]), HELP_LIMIT))
    choices = question.get("choices") or []
    if choices:
        lines.append(
            CHOICE_HEADS.get(question["kind"], "選択肢 (1 つを選ぶ):")
        )
        lines += [f"- {choice_line(choice)}" for choice in choices]
    elif question["kind"] == "boolean":
        lines += ["選択肢 (1 つを選ぶ):", "- はい", "- いいえ"]
    if question["kind"] == "uses":
        lines.append("どの段から受け取るかの候補:")
        lines += [f"- {name}" for name in question["parts"]]
    if question["answered"]:
        lines.append(f"今の答え: {answer_text(question)}")
        lines += [
            f"今の答えへの確認: {item['message']}"
            for item in check(problem) if item["id"] == question["id"]
        ]

    return lines


def problem_context(problem: dict, question_id: Optional[str] = None) -> dict:
    """
    問題の設定から, LLM に渡す文と, 返事を確かめるのに使う値を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question_id: Optional[str] = None
        使う人が迷っている問いの識別子. None なら, 次に答える問い

    Returns
    ----------
    context: dict
        text (LLM に渡す文), question (迷っている問い. 残っていなければ
        None), verdicts (段ごとの ML-Quest の判定)
    """
    question = open_question(problem, question_id)
    found = verdicts(problem)

    # 今の答え, 判定, 迷っている問いの順 (小さい LLM は, 後ろに書いたものを
    # よく使うため)
    blocks = [("今の問題の設定", [
        f"問題の名前: {problem.get('name') or '(まだ無い)'}",
        *answer_lines(problem, question)
    ])]
    if found:
        blocks.append((
            "学習のコードを書き出せるか (アプリが判定した結果)",
            verdict_lines(found)
        ))
    if question is not None:
        blocks.append(("迷っている問い", question_lines(problem, question)))
    text = "\n\n".join(
        "\n".join([f"# {title}", *lines]) for title, lines in blocks
    )
    context = {"text": text, "question": question, "verdicts": found}

    return context
