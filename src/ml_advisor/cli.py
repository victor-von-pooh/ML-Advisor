"""
端末から質問するコマンド
"""
import argparse
import sys
from typing import Optional

import yaml
from ml_quest import load_problem

from ml_advisor.advise import MESSAGE, advise
from ml_advisor.llm import LlmMissingError


def read_problem(path: str) -> dict:
    """
    問題の設定のファイルを読む関数

    Parameters
    ----------
    path: str
        problem.yaml か, それが入ったフォルダ

    Returns
    ----------
    problem: dict
        問題の設定

    Raises
    ----------
    ValueError
        読めない場合 (文は端末にそのまま出せる形)
    """
    try:
        problem = load_problem(path)
    except FileNotFoundError as error:
        raise ValueError(f"{error.filename} が見つかりません。") from error
    except OSError as error:
        raise ValueError(
            f"{error.filename} を開けません。読む権限があるファイルかを"
            "確認してください。"
        ) from error
    except (yaml.YAMLError, UnicodeDecodeError) as error:
        raise ValueError(
            f"{path} を読めません。UTF-8 で保存した YAML のファイルかを"
            "確認してください。"
        ) from error

    return problem


def main(argv: Optional[list[str]] = None) -> int:
    """
    問題の設定のファイルと質問を受け取り, 返事を表示する関数

    Parameters
    ----------
    argv: Optional[list[str]] = None
        コマンドの引数. None なら端末で渡されたもの

    Returns
    ----------
    code: int
        終了コード (返事を表示できれば 0, できなければ 1)
    """
    parser = argparse.ArgumentParser(
        prog="ml-advisor",
        description="問題の設定で何を入れるか迷ったときに、手元の PC の LLM "
        "に質問する"
    )
    parser.add_argument(
        "problem", help="問題の設定のファイル (problem.yaml) か、そのフォルダ"
    )
    parser.add_argument(
        "message", nargs="?", default=MESSAGE,
        help=f"質問 (書かなければ「{MESSAGE}」)"
    )
    parser.add_argument(
        "--question", metavar="ID",
        help="迷っている問いの識別子。problem.yaml のキーを「.」でつないだ"
        "もの (例: ml.parts.0.baseline)。書かなければ、次に答える問い"
    )

    # 識別子の後ろに書いた質問も受け取る読み方 (Python 3.12 より前の
    # parse_args は, 順を替えると質問を余った引数として断るため)
    args = parser.parse_intermixed_args(argv)

    # 返事の表示 (直し方の分かるエラーは, その文だけ)
    try:
        advice = advise(
            read_problem(args.problem), args.message, args.question
        )
    except (LlmMissingError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(advice["text"])

    return 0
