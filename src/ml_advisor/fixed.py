"""
LLM を使わずに, ML-Quest の判定と問いの説明から返事を作る

学習のコードを作れるか, 空のままでよいか, 今の答えに直す点があるかは,
ML-Quest が正しい答えを持つので, LLM に答えさせない
"""
from typing import Optional

from ml_quest import (
    check, form_support, get_value, is_chained, part_problem, questions
)

from ml_advisor.context import part_head, part_of, shorten, verdicts

# 問題の設定と関係のない質問への返事
OTHER_TEXT = "ここで答えられるのは、問題の設定に何を入れるかだけです。"

# 代わりに答えを入れるように頼まれたときの返事
FILL_TEXT = "答えを代わりに入れることはできません。"

# 課題そのものを書く問い. 空だと, ほかの問いに勧めるものを決められない
PAIN = "issue.pain"

# ML-Quest が判定に使う 3 つの問い (手元に残したいもの, 出すものの形, 手がか
# り) の名前
DECIDING = ("keeps", "shapes", "clues")

# 空のままでも進めるが, 答えると判定に使われる問いの名前
USED_LATER = (*DECIDING, "materials")

# 勧める答えを入れたときの判定の前に置く文. 判定には「段に分ければ学習できま
# す」のような文もあり, 「ただし」でつなぐと意味が逆になるため
VERDICT_HEAD = "学習のコードについては、次のとおりです。"

# 雛形を選ぶ問いで, 合う雛形が 1 つだけのときに, 勧めるものの前に置く文
FITTING_HEAD = "今の課題に合う雛形は 1 つだけなので、"

# 言葉の意味の質問への返事の初めの文
MEANING_HEAD = "問いの説明には、次のように書いてあります。"

# 問いの説明を返事に入れるときの長さの上限 (文字)
HELP_LIMIT = 160


def part_view(problem: dict, question_id: str) -> dict:
    """
    迷っている問いの段だけの問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question_id: str
        問いの識別子

    Returns
    ----------
    view: dict
        その段だけの問題の設定. 段に分けていなければ, 元のまま. 段の問いで
        なければ, 1 つ目の段
    """
    part = int(part_of(question_id) or 0)
    view = part_problem(problem, part) if is_chained(problem) else problem

    return view


def titles_of(problem: dict, question_ids: list[str]) -> str:
    """
    まだ答えていない問いの題を並べる関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question_ids: list[str]
        問いの識別子の並び

    Returns
    ----------
    titles: str
        「題」「題」の形の文 (段に分けた問題では, 段の名前も付ける)
    """
    titles = "".join(
        f"「{part_head(problem, item['id'])}{item['title']}」"
        for item in questions(problem)
        if item["id"] in question_ids and item["applies"]
        and not item["answered"]
    )

    return titles


def support_text(problem: dict) -> str:
    """
    学習のコードを作れるか, 足りないもの, 次にすることの返事を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: str
        ML-Quest の判定の文. 判定に要る問いに答えていなければ, その問いの題
    """
    use = get_value(problem, "ml.use")
    if use is False:
        return "機械学習を使わない問題なので、学習のコードは要りません。"
    texts = [
        item["head"] + item["support"]["text"]
        + "".join(item["support"]["next"]) for item in verdicts(problem)
    ]

    # 機械学習を使うとだけ答えた問題には, 段がまだ無い
    parts = get_value(problem, "ml.parts") or [{}]
    waiting = titles_of(problem, ["ml.use"] if use is None else [
        f"ml.parts.{index}.{name}"
        for index in range(len(parts)) for name in DECIDING
    ])
    if waiting:
        texts.append(
            f"{waiting}に答えると、学習のコードを作れるかが分かります。"
        )

    return "\n".join(texts)


def empty_text(question: dict) -> str:
    """
    空のままでよいかの返事を作る関数

    Parameters
    ----------
    question: dict
        迷っている問い

    Returns
    ----------
    text: str
        返事
    """
    if question["required"]:
        text = "この問いは必須なので、答えが要ります。後から答えても構いません。"
    else:
        text = "この問いは任意なので、空のままで構いません。"
    if question["id"].split(".")[-1] in USED_LATER:
        text += "学習のコードを作れるかの判定には、この答えも使います。"

    return text


def review_text(problem: dict, question: dict) -> str:
    """
    今の答えに直す点があるかの返事を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        迷っている問い (答えてあるもの)

    Returns
    ----------
    text: str
        ML-Quest の確認の文. 直す点が無ければ, 無いことを伝える文. 必須の
        問いが残っていれば, 後で見つかることがあるとも伝える
    """
    found = findings_of(problem, question["id"])
    waiting = any(
        item["applies"] and item["required"] and not item["answered"]
        for item in questions(problem)
    )
    if found:
        text = f"見直したほうがよい点があります。{''.join(found)}"
    else:
        text = "アプリの確認では、今の答えに直す点は見つかっていません。"
        text += (
            "残りの問いに答えると、直す点が見つかることもあります。"
        ) if waiting else ""

    return text


def unknown_text(question: dict) -> str:
    """
    使う人にしか分からないことを聞く問いへの返事を作る関数

    Parameters
    ----------
    question: dict
        迷っている問い

    Returns
    ----------
    text: str
        勧められないことと, 何を書く問いか
    """
    text = "この答えは、今の設定からは決められません。"
    if question.get("help"):
        text += f"問いの説明: {shorten(str(question['help']), HELP_LIMIT)}"

    return text


def meaning_text(question: dict, message: str) -> str:
    """
    問いや言葉の意味の返事を作る関数

    LLM に説明させると, もっともらしい間違いを見分ける方法が無いので,
    ML-Quest にある説明だけを見せる

    Parameters
    ----------
    question: dict
        迷っている問い
    message: str
        使う人の質問

    Returns
    ----------
    text: str
        問いの説明. 質問に出てきた選択肢に補足があれば, それも添える
    """
    text = f"{MEANING_HEAD}{question.get('help') or question['title']}"

    # 「時系列 (同じ間隔の記録)」のように, 名前の後ろの括弧に書いた補足と注記
    for choice in question.get("choices") or []:
        name, _, detail = str(choice.get("label", "")).partition(" (")
        notes = [detail.removesuffix(")"), str(choice.get("note") or "")]
        if name and name in message:
            text += "".join(
                f"「{name}」の補足は「{note.removesuffix('。')}」です。"
                for note in notes if note
            )

    return text


def pain_text(problem: dict) -> Optional[str]:
    """
    課題が書かれていないときに, 先に答える問いを伝える返事を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: Optional[str]
        返事. 課題が書かれていれば None
    """
    title = titles_of(problem, [PAIN])
    text = (
        f"先に{title}に答えてください。課題が分からないと、勧めるものを決めら"
        "れません。"
    ) if title else None

    return text


def findings_of(problem: dict, question_id: str) -> list[str]:
    """
    1 つの問いの答えへの, ML-Quest の確認の文を集める関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question_id: str
        問いの識別子

    Returns
    ----------
    messages: list[str]
        直す点の文の並び (知らせるだけのものは入れない)
    """
    messages = [
        item["message"] for item in check(problem)
        if item["id"] == question_id and item["level"] in ("error", "warning")
    ]

    return messages


def fitting_roles(problem: dict, question_id: str) -> list[str]:
    """
    雛形を選ぶ問いで, 課題に合うと ML-Quest が判定した雛形を集める関数

    合う雛形がある課題でも「合う雛形は無い」が選択肢に並ぶので, 判定と逆の
    ものを勧めないようにするため

    Parameters
    ----------
    problem: dict
        問題の設定
    question_id: str
        迷っている問いの識別子

    Returns
    ----------
    roles: list[str]
        雛形の値の並び. 雛形を選ぶ問いでないか, 合う雛形が無ければ空
    """
    support = form_support(
        part_view(problem, question_id)
    ) if question_id.endswith(".role") else None
    roles = [
        item["role"] for item in support["templates"]
    ] if support and support["status"] == "ready" else []

    return roles


def changed_verdict(before: dict, after: dict, question_id: str) -> str:
    """
    勧める答えを入れると学習のコードを作れなくなるときの, 判定の文を返す関数

    Parameters
    ----------
    before: dict
        今の問題の設定
    after: dict
        勧める答えを入れた問題の設定
    question_id: str
        迷っている問いの識別子

    Returns
    ----------
    text: str
        ML-Quest の判定の文. 1 文目だけでは, 段に分ければ作れるものを, その
        まま作れると読み違えるので, 全文. 作れるか, 勧める答えで判定が変わら
        なければ空. 雛形を選ぶ問いだけは, 判定が変わらなくても返す
    """
    old, new = [
        form_support(part_view(problem, question_id))
        for problem in (before, after)
    ]
    same = new == old and not question_id.endswith(".role")
    if new is None or new["status"] in ("ready", "untrained") or same:
        text = ""
    else:
        text = VERDICT_HEAD + new["text"]

    return text
