"""
問題の設定で迷っている人の質問に答える

質問の種類を LLM に見分けさせ, ML-Quest が答えを持つ質問には ML-Quest の判定
で答える. 何を入れるかの質問では, LLM が選択肢の中から 1 つを選び, 選んだ答え
を ML-Quest で確認してから返事にする
"""
import re
from contextlib import AbstractContextManager
from typing import Any, Callable, Optional

from ml_quest import answer, get_value

from ml_advisor import llm
from ml_advisor.context import TYPED_KINDS, problem_context, question_lines
from ml_advisor.fixed import (
    FILL_TEXT, OTHER_TEXT, changed_verdict, empty_text, findings_of,
    pain_text, part_view, review_text, support_text, unknown_text
)

# LLM に渡す文から, 返事の書き手を開く関数の型
OpenWriter = Callable[[str, str], AbstractContextManager[Any]]

# 質問を書かなかったときに使う質問
MESSAGE = "この問題では、何を入れるとよいですか？"

# 質問の種類. LLM に選ばせる名前と, その説明
KINDS = {
    "recommend": ("何を入れるか", "何を入れるとよいか、どれを選ぶとよいかを"
                  "聞いている"),
    "support": ("コードを作れるか", "学習のコードを作れるか、書き出せるか、"
                "足りないものは何かを聞いている"),
    "meaning": ("意味", "問いや言葉の意味、選択肢の違いを聞いている"),
    "empty": ("空でよいか", "答えずに、空のままにしたり飛ばしたりしてよいか"
              "を聞いている"),
    "review": ("合っているか", "もう入れた答えが合っているかを聞いている"),
    "fill": ("代わりに入れて", "自分の代わりに答えを入れるように頼んでいる"),
    "other": ("関係の無いこと", "天気、エラーの直し方、ソフトの使い方など、"
              "問題の設定に入れる答えと関係の無いことを聞いている")
}

# 質問の種類を見分けさせる文
KIND_SYSTEM = "\n".join([
    "機械学習の問題の設定の画面で、使う人が質問を書きました。質問が次のどれ"
    "に当たるかを、名前だけで答えてください。",
    *(f"- {name}: {text}" for name, text in KINDS.values())
])

# 何を入れるかを勧めさせる文 (小さい LLM は, 決まりが多いほど関係のない決まり
# まで返事に混ぜるので, 短い文だけ)
SYSTEM = "\n".join([
    "あなたは、機械学習の問題の設定で迷っている人に、何を入れるとよいかを"
    "端的に勧めるアシスタントです。使う人は機械学習の文献を読む人です。",
    "決まり:",
    "- 「今の問題は〜なので、「〜」を入れましょう。」の形で、1 つだけ勧める。",
    "- 「〜なので」には、使う人が書いた困りごとや今のやり方の中から、勧める"
    "理由になる事実を短く書く。",
    "- 問いの説明にある例は、ほかの課題の例。そのまま写さず、今の問題に合う"
    "ものを勧める。",
    "- 設定に書いていないことを、事実のように言わない。"
])

# 言葉の意味を説明させる文
MEANING_SYSTEM = (
    "あなたは、機械学習の問題の設定の画面に出る問いを説明するアシスタントで"
    "す。使う人は機械学習の文献を読む人です。渡した説明だけを使い、聞かれた"
    "ことに 1、2 文の日本語で答えてください。説明に無いことは書かないでくだ"
    "さい。"
)

# 候補の中から選んで勧める問いの種類. ほかの種類は, 答えが使う人の手元にしか
# 無いか, いくつも書くので, 勧めない (文で答える問いだけは, 文を勧める)
OPTION_KINDS = ("choice", "choices", "boolean", "column", *TYPED_KINDS)

# 理由の長さの上限 (文字). これより長い理由は, 要点が分からないため
REASON_LIMIT = 80

# 理由の終わりとみなす語
REASON_STOPS = ["ので、", "ため、", "。", "\n"]

# LLM の文に使わせない語. 作れるかどうかは, ML-Quest の判定の文だけで伝えるた
# め. 「問い合わせに対応する担当者」のような普通の答えは落とさない言い方
VERDICT_WORDS = (
    "雛形", "書き出", "学習のコード", "コードを作", "コードが", "コードは",
    "コードまで", "このアプリ", "アプリで", "作れ", "つくれ", "作成でき",
    "学習でき", "学習まで", "学習を始", "学習に進", "学習には", "学習は",
    "進められ", "対応し", "対応でき", "未対応", "サポートし", "サポートさ",
    "実装し", "実装さ", "実装でき", "可能"
)

# 意味の説明に使わせない語. 説明の中では, 選択肢に無いものも勧められるため.
# 普通の説明まで捨てても, 問いの説明は残るので, 広めの語
ADVISING_WORDS = (
    "ましょう", "勧め", "すすめ", "お薦め", "最適", "べき", "ください",
    "選んで", "選ぶと", "使うと", "よいです", "良いです", "いいです",
    "向いて", "向きです", "一番"
)

# 当てはまるものを全て選ぶ問いで, 1 度に勧める数の上限
PICKS_LIMIT = 3


def kind_of(message: str, open_writer: OpenWriter) -> str:
    """
    質問の種類を LLM に見分けさせる関数

    Parameters
    ----------
    message: str
        使う人の質問
    open_writer: OpenWriter
        返事の書き手を開く関数

    Returns
    ----------
    kind: str
        質問の種類 (KINDS のキー)
    """
    if message == MESSAGE:
        return "recommend"

    # 迷っている問いの題は渡さない (「どう作りますか」のような題を, 質問の
    # 中身と取り違えるため)
    with open_writer(KIND_SYSTEM, f"質問: {message}") as writer:
        name = writer.pick([name for name, _ in KINDS.values()])
    kind = next(key for key, item in KINDS.items() if item[0] == name)

    return kind


def usable_options(problem: dict, question: dict) -> dict[str, Any]:
    """
    迷っている問いで勧めてよい選択肢を集める関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        迷っている問い

    Returns
    ----------
    options: dict[str, Any]
        選択肢の名前と値. 選んで答える問いでなければ空. ML-Quest が今の答え
        と合わないと断る選択肢は入れない
    """
    if question["kind"] not in OPTION_KINDS:
        pairs = []
    elif question["kind"] == "boolean":
        pairs = [("はい", True), ("いいえ", False)]
    elif question["kind"] == "column":
        # 段に分けた問題では, 列は段ごと
        columns = get_value(
            part_view(problem, question["id"]), "information.columns"
        ) or []
        pairs = [(str(column), column) for column in columns]
    else:
        pairs = [
            (str(item["label"]), item["value"])
            for item in question.get("choices") or []
        ]

    # 括弧の補足を除いた名前. 同じ名前が 2 つあれば, 補足を付けたまま
    short = [label.split(" (")[0] for label, _ in pairs]
    options = {
        name if short.count(name) == 1 else label: value
        for name, (label, value) in zip(short, pairs)
        if question["kind"] in TYPED_KINDS
        or with_answer(problem, question, [value]) is not None
    }

    return options


def with_answer(
    problem: dict, question: dict, values: list
) -> Optional[dict]:
    """
    勧める答えを入れたときの問題の設定を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (変えない)
    question: dict
        迷っている問い
    values: list
        勧める値の並び

    Returns
    ----------
    answered: Optional[dict]
        答えを入れた問題の設定. ML-Quest が答えを断れば None
    """
    value = values if question["kind"] == "choices" else values[0]
    try:
        answered = answer(problem, question["id"], value)
    except ValueError:
        answered = None

    return answered


def pick_names(writer: Any, names: list[str], many: bool) -> list[str]:
    """
    選択肢の名前を LLM に選ばせる関数

    Parameters
    ----------
    writer: Any
        返事の書き手 (「 まで書いてあるもの)
    names: list[str]
        選択肢の名前の並び
    many: bool
        2 つ以上を選んでよいか

    Returns
    ----------
    picked: list[str]
        選んだ名前の並び
    """
    picked: list[str] = []
    while True:
        left = [name for name in names if name not in picked]
        picked.append(writer.pick([f"{name}」" for name in left])[:-1])
        if not many or len(picked) in (PICKS_LIMIT, len(names)):
            break
        if writer.pick(["を選びましょう。", "と「"]) != "と「":
            break

    return picked


def claims_verdict(text: str) -> bool:
    """
    LLM の文が, 作れるかどうかに触れているかを返す関数

    Parameters
    ----------
    text: str
        LLM が書いた文

    Returns
    ----------
    claims: bool
        触れていれば True
    """
    claims = any(word in text for word in VERDICT_WORDS)

    return claims


def write_reason(writer: Any) -> str:
    """
    勧める理由を LLM に書かせ, 勧めるものの前まで書き進める関数

    Parameters
    ----------
    writer: Any
        返事の書き手

    Returns
    ----------
    reason: str
        「今の問題は…ので、」の形の文. 書き終えなければ空
    """
    writer.say("今の問題は")
    words, stop = writer.write(REASON_STOPS)
    end = "。" if stop == "\n" else stop
    writer.say(f"{end}「")
    reason = f"今の問題は{words}{end}" if words and end else ""

    return reason


def reason_text(reason: str, others: list[str]) -> str:
    """
    LLM が書いた理由を, 返事に使えるものだけにする関数

    Parameters
    ----------
    reason: str
        LLM が書いた理由
    others: list[str]
        勧めなかった選択肢の名前の並び

    Returns
    ----------
    text: str
        理由. 長すぎるか, 勧めなかった選択肢か, 作れるかどうかに触れていれば
        空
    """
    wrong = len(reason) > REASON_LIMIT or claims_verdict(reason) or any(
        name in reason for name in others
    )
    text = "" if wrong else reason

    return text


def recommend_choice(
    problem: dict, question: dict, options: dict[str, Any], user: str,
    open_writer: OpenWriter
) -> tuple[str, list]:
    """
    選択肢の中から勧めるものを選ぶ関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        迷っている問い
    options: dict[str, Any]
        選択肢の名前と値
    user: str
        LLM に渡す, 問題の設定と質問
    open_writer: OpenWriter
        返事の書き手を開く関数

    Returns
    ----------
    text: str
        返事
    values: list
        勧めた値の並び
    """
    if len(options) == 1:
        picked = list(options)
        head = "選べるのは"
        tail = "だけです。"
    else:
        with open_writer(SYSTEM, user) as writer:
            reason = write_reason(writer)
            picked = pick_names(
                writer, list(options), question["kind"] == "choices"
            )
        head = reason_text(
            reason, [name for name in options if name not in picked]
        )
        tail = "を選びましょう。"
    values = [options[name] for name in picked]
    named = "と".join(f"「{name}」" for name in picked)
    cautions = cautions_of(problem, question, values)
    text = head + named + tail + "".join(
        f"ただし、{caution}" for caution in cautions[:1]
    ) + "".join(cautions[1:]) + verdict_text(problem, question, values)

    return text, values


def cautions_of(problem: dict, question: dict, values: list) -> list[str]:
    """
    勧める答えと一緒に伝えることを, ML-Quest から集める関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        迷っている問い
    values: list
        勧める値の並び

    Returns
    ----------
    cautions: list[str]
        続けて入れる値の文か, 答えへの確認の文の並び
    """
    if question["kind"] in TYPED_KINDS:
        chosen = next(
            item for item in question["choices"] if item["value"] == values[0]
        )
        needed = "、".join(
            f"「{field['label']}」" for field in chosen.get("fields") or []
            if field.get("required")
        )
        return [
            f"{needed}は今の設定からは決められないので、根拠のある値を入れて"
            "ください。"
        ] if needed else []
    answered = with_answer(problem, question, values)
    cautions = [] if answered is None else findings_of(
        answered, question["id"]
    )

    return cautions


def verdict_text(problem: dict, question: dict, values: list) -> str:
    """
    勧める答えを入れると学習のコードを作れなくなるときの, 判定の文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        迷っている問い
    values: list
        勧める値の並び

    Returns
    ----------
    text: str
        ML-Quest の判定の文. 伝えることが無ければ空
    """
    answered = None if question["kind"] in TYPED_KINDS else with_answer(
        problem, question, values
    )
    text = "" if answered is None else changed_verdict(
        problem, answered, question["id"]
    )

    return text


def recommend_words(
    question: dict, user: str, open_writer: OpenWriter
) -> str:
    """
    文で答える問いに, 入れるとよい文を勧める関数

    Parameters
    ----------
    question: dict
        迷っている問い
    user: str
        LLM に渡す, 問題の設定と質問
    open_writer: OpenWriter
        返事の書き手を開く関数

    Returns
    ----------
    text: str
        返事
    """
    with open_writer(SYSTEM, user) as writer:
        reason = write_reason(writer)
        words, stop = writer.write(["」", "\n"])

    # 問いの題を写した文と, 作れるかどうかに触れる文は, 勧めるものを決められ
    # なかったとみなす
    title = question["title"]
    copied = words in title or title in words
    if stop != "」" or not words or copied or claims_verdict(words):
        text = unknown_text(question)
    else:
        text = f"{reason_text(reason, [])}「{words}」を入れましょう。"

    return text


def recommend(
    problem: dict, context: dict, message: str, open_writer: OpenWriter
) -> tuple[str, list]:
    """
    迷っている問いに入れるとよいものを勧める関数

    Parameters
    ----------
    problem: dict
        問題の設定
    context: dict
        LLM に渡す文と, 迷っている問い (problem_context の返す形)
    message: str
        使う人の質問
    open_writer: OpenWriter
        返事の書き手を開く関数

    Returns
    ----------
    text: str
        返事
    values: list
        勧めた選択肢の値の並び. 選択肢を勧めていなければ空
    """
    # 勧める候補の無い問いと, 課題そのものを自分の言葉で書く問い
    question = context["question"]
    options = usable_options(problem, question)
    about_issue = question["section"] == 1
    if not options and (question["kind"] != "text" or about_issue):
        return unknown_text(question), []

    # 課題が書かれていなければ, 先にそれを書いてもらう返事
    user = f"{context['text']}\n\n# 使う人の質問\n{message}"
    pain = None if about_issue else pain_text(problem)
    if pain:
        return pain, []
    if options:
        return recommend_choice(problem, question, options, user, open_writer)

    return recommend_words(question, user, open_writer), []


def is_explaining(written: str, asked: str, message: str) -> bool:
    """
    LLM の文が, 渡したことの説明だけをしているかを返す関数

    Parameters
    ----------
    written: str
        LLM が書いた文
    asked: str
        LLM に渡した, 問いと選択肢の説明
    message: str
        使う人の質問

    Returns
    ----------
    explaining: bool
        作れるかどうかに触れず, 何かを勧めてもいなければ True. 渡した説明に
        も質問にも無い名前を挙げるか, はいかいいえで答えていれば False
    """
    # 選択肢の名前は, 使わせない語と取り違えないように除く (「頭だけ学習は」
    # など)
    names = re.findall("「([^「」]+)」", asked + message)
    own = [
        sentence for sentence in written.split("。") if sentence not in asked
    ]
    for name in sorted(names, key=len, reverse=True):
        own = [sentence.replace(name, "") for sentence in own]
    named = re.findall("「([^「」]+)」|([A-Za-z][A-Za-z0-9-]+)", written)
    told = (asked + message).lower()
    explaining = not written.startswith(("はい", "いいえ")) and not any(
        claims_verdict(sentence)
        or any(word in sentence for word in ADVISING_WORDS)
        for sentence in own
    ) and all((quoted or word).lower() in told for quoted, word in named)

    return explaining


def meaning_text(
    problem: dict, question: dict, message: str, open_writer: OpenWriter
) -> str:
    """
    問いや言葉の意味を説明する関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        迷っている問い
    message: str
        使う人の質問
    open_writer: OpenWriter
        返事の書き手を開く関数

    Returns
    ----------
    text: str
        説明. LLM が文を書き終えないか, 説明でないことを書けば, 問いの説明を
        そのまま返す
    """
    asked = "\n".join(question_lines(problem, question))
    with open_writer(
        MEANING_SYSTEM, f"# 問い\n{asked}\n\n# 使う人の質問\n{message}"
    ) as writer:
        written, _ = writer.write(["\n"])
    written = written[:written.rfind("。") + 1]
    if not written or not is_explaining(written, asked, message):
        written = str(question.get("help") or OTHER_TEXT)

    return written


def advise(
    problem: dict, message: str = MESSAGE, question_id: Optional[str] = None,
    open_writer: Optional[OpenWriter] = None
) -> dict:
    """
    問題の設定と質問から, 短い返事を作る関数

    問題の設定は読むだけで, 答えを書き込まない

    Parameters
    ----------
    problem: dict
        問題の設定
    message: str = MESSAGE
        使う人の質問
    question_id: Optional[str] = None
        使う人が迷っている問いの識別子. None なら, 次に答える問い
    open_writer: Optional[OpenWriter] = None
        LLM に渡す文から, 返事の書き手を開く関数. None なら, 手元の PC の
        LLM

    Returns
    ----------
    advice: dict
        text (返事), kind (質問の種類. KINDS のキー), question_id (どの問い
        への返事か. 答える問いが残っていなければ None), values (勧めた選択肢
        の値の並び. 選択肢を勧めていなければ空)

    Raises
    ----------
    LlmMissingError
        LLM を動かすのに必要なものが, この PC に入っていない場合
    ValueError
        question_id の問いが, 今の問題に無い場合
    """
    open_writer = open_writer or llm.open_writer
    context = problem_context(problem, question_id)
    question = context["question"]
    kind = kind_of(message, open_writer)
    values: list = []

    # LLM の要らない返事
    if kind == "other":
        text = OTHER_TEXT
    elif kind == "support" or question is None:
        text = support_text(problem)
    elif kind == "empty":
        text = empty_text(question)
    elif kind == "review" and question["answered"]:
        text = review_text(problem, question)

    # LLM に書かせる返事
    elif kind == "meaning":
        text = meaning_text(problem, question, message, open_writer)
    else:
        text, values = recommend(problem, context, message, open_writer)
        text = FILL_TEXT + text if kind == "fill" else text
    advice = {
        "text": text, "kind": kind, "values": values,
        "question_id": None if question is None else question["id"]
    }

    return advice
