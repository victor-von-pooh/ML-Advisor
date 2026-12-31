"""
LLM を使わずに, ML-Quest の判定と問いの説明から返事を作る

学習のコードを作れるか, 空のままでよいか, 今の答えに直す点があるかは,
ML-Quest が正しい答えを持つので, LLM に答えさせない
"""
import copy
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

# 雛形を選ぶ問いで, LLM に選ばせずに合う雛形を勧めるときの, 初めの文
FITTING_HEAD = "今の課題に合う雛形があるので、"

# 雛形を選ぶ問いの, どの雛形も使わない答え
NO_TEMPLATE = "own"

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
        ML-Quest の確認の文. 直す点が無ければ, 無いことを伝える文. 合う雛
        形があるのに使わない答えなら, 合う雛形の文
    """
    found = findings_of(problem, question["id"])
    fitting = fitting_support(problem, question["id"])
    if fitting and question["value"] == NO_TEMPLATE:
        found.append(fitting["text"])
    if found:
        text = f"見直したほうがよい点があります。{''.join(found)}"
    else:
        text = (
            "アプリの確認では、今の答えに直す点は見つかっていません。ほかの"
            "問いの答えを足すか変えると、見つかることもあります。"
        )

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


def fitting_support(problem: dict, question_id: str) -> Optional[dict]:
    """
    雛形を選ぶ問いで, 合う雛形があるときの ML-Quest の判定を返す関数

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
    support: Optional[dict]
        ML-Quest の判定. 雛形を選ぶ問いでないか, 合う雛形が無ければ None
    """
    if not question_id.endswith(".role"):
        return None

    # 「式で組み立てる」などが入っていると, 雛形が合うかは判定に出ないので,
    # 先に雛形の答えを空にした判定. 残したいものを飛ばした問題では, 雛形の答
    # えから残したいものが決まるので, 空にして出なければ元のままの判定
    view = part_view(problem, question_id)
    empty = copy.deepcopy(view)
    for part in (empty.get("ml") or {}).get("parts") or []:
        part["role"] = None
    supports = [form_support(item) for item in (empty, view)]
    fitting = next((
        item for item in supports if item and item["status"] == "ready"
    ), None)

    return fitting


def guides_to(support: dict, name: str) -> list[str]:
    """
    合う雛形があっても別の選択肢を選ぶ場合の, 案内の文を集める関数

    Parameters
    ----------
    support: dict
        ML-Quest の判定
    name: str
        選択肢の名前

    Returns
    ----------
    notes: list[str]
        その選択肢を案内する, ML-Quest の注意の文の並び
    """
    notes = [note for note in support["notes"] if f"「{name}」" in note]

    return notes


def is_fitting(support: dict, name: str, value: str) -> bool:
    """
    合う雛形があるときに, 勧めてよい選択肢かを返す関数

    Parameters
    ----------
    support: dict
        ML-Quest の判定 (合う雛形があるもの)
    name: str
        選択肢の名前
    value: str
        選択肢の値

    Returns
    ----------
    fitting: bool
        合う雛形か, ML-Quest が注意の文で案内している選択肢なら True
    """
    roles = [item["role"] for item in support["templates"]]
    fitting = value in roles or (
        value != NO_TEMPLATE and bool(guides_to(support, name))
    )

    return fitting


def changed_verdict(before: dict, after: dict, question_id: str) -> str:
    """
    勧める答えと一緒に伝える, 学習のコードの判定の文を返す関数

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
        まま作れると読み違えるので, 全文. 学習のコードを作れるときと, 勧める
        答えで判定が変わらないときは空. 雛形を選ぶ問いでは, 合う雛形を勧める
        ときと, 判定がまだ出ないときだけ空
    """
    old, new = [
        form_support(part_view(problem, question_id))
        for problem in (before, after)
    ]
    if new is None:
        quiet = True
    elif question_id.endswith(".role"):
        roles = [item["role"] for item in new["templates"]]
        quiet = new["status"] == "ready" and (
            get_value(after, question_id) in roles
        )
    else:
        quiet = new["status"] in ("ready", "untrained") or new == old
    text = "" if quiet else VERDICT_HEAD + new["text"]

    return text
