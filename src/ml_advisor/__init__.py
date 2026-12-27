"""
問題の設定で何を入れるか迷ったときに, 手元の PC の LLM が端的に勧めるライブラリ

問いの並び, 選択肢, 使える雛形の判定は ML-Quest が返すものを使い, ここには
写さない. 勧めるだけで, 答えを問題の設定に書き込まない
"""
from ml_advisor.advise import advise
from ml_advisor.context import problem_context
from ml_advisor.llm import LlmMissingError

__all__ = ["LlmMissingError", "advise", "problem_context"]
