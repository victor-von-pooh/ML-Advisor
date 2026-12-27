"""
問題の設定で迷っている問いに, 何を入れるとよいかを 1 つ勧める
"""
from typing import Callable, Optional

from ml_advisor import llm
from ml_advisor.context import problem_context

# 質問を書かなかったときに使う質問
MESSAGE = "この問題では、何を入れるとよいですか？"

# LLM の役割と決まり (小さい LLM は, 決まりが多いほど関係のない決まりまで返
# 事に混ぜるので, 短い文だけ)
SYSTEM = "\n".join([
    "あなたは、機械学習の問題の設定で迷っている人に、何を入れるとよいかを"
    "端的に勧めるアシスタントです。使う人は機械学習の文献を読む人です。",
    "決まり:",
    "- 「今の問題は〜なので、〜を入れましょう。」の形で、2 文以内の日本語で"
    "答える。",
    "- 勧めるのは 1 つだけ。選択肢がある問いでは、選択肢の中から選ぶ。",
    "- 問いの説明にある例は、ほかの課題の例。そのまま写さず、今の問題に合う"
    "ものを勧める。",
    "- 設定に書いていないことを、事実のように言わない。"
])


def advise(
    problem: dict, message: str = MESSAGE, question_id: Optional[str] = None,
    generate: Optional[Callable[[str, str], str]] = None
) -> dict:
    """
    問題の設定と質問から, 勧めるものを短い文で返す関数

    問題の設定は読むだけで, 答えを書き込まない

    Parameters
    ----------
    problem: dict
        問題の設定
    message: str = MESSAGE
        使う人の質問
    question_id: Optional[str] = None
        使う人が迷っている問いの識別子. None なら, 次に答える問い
    generate: Optional[Callable[[str, str], str]] = None
        役割と文を渡すと返事を返す関数. None なら, 手元の PC の LLM

    Returns
    ----------
    advice: dict
        text (返事), question_id (どの問いへの返事か. 答える問いが残って
        いなければ None)
    """
    context = problem_context(problem, question_id)
    question = context["question"]
    text = (generate or llm.generate)(
        SYSTEM, f"{context['text']}\n\n# 使う人の質問\n{message}"
    )
    advice = {
        "text": text,
        "question_id": None if question is None else question["id"]
    }

    return advice
