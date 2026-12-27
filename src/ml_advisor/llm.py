"""
手元の PC で LLM を動かす

mlx-lm は Apple silicon の Mac でだけ動き, 読み込みに 1 秒ほどかかるので,
文を作るときに初めて読み込む
"""
import threading
from contextlib import contextmanager
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any, Iterator

# 使うモデル (Hugging Face の名前). 4 bit の重みで, 約 3 GB
MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"

# モデルを動かすのに要るファイル (説明の文書などは, 無くてもダウンロード済み)
MODEL_FILES = ["*.json", "*.jinja", "*.safetensors"]

# 1 度に書かせる長さの上限 (token). 1, 2 文には十分で, 同じ文を繰り返し始め
# ても数秒で止まる長さ
MAX_TOKENS = 120

# 同時に 1 つだけ動かすための鍵 (モデルを 2 つ読み込むと, メモリが 8 GB の
# PC では足りなくなるため)
_lock = threading.Lock()


# LLM を動かすのに必要なものが, この PC に入っていないことを示す例外
# (文は, 何をすればよいかを画面にそのまま出せる形の説明)
class LlmMissingError(RuntimeError):
    pass


def find_model() -> str:
    """
    ダウンロード済みのモデルの場所を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    path: str
        モデルのフォルダ

    Raises
    ----------
    LlmMissingError
        mlx-lm が入っていない場合と, モデルをダウンロードしていない場合
    """
    try:
        import_module("mlx_lm")
        hub = import_module("huggingface_hub")
    except ImportError as error:
        raise LlmMissingError(
            "相談に答える LLM を動かすライブラリ (mlx-lm) が入っていません。"
            "Apple silicon の Mac と Python 3.11 以上の環境で、"
            "「pip install \"mlx-lm>=0.32\"」を実行してください。"
        ) from error

    # ダウンロード済みかの確認 (約 3 GB あるので, 黙って始めないため).
    # 途中で止めたダウンロードは, フォルダだけがあり重みの無い状態
    try:
        path = Path(hub.snapshot_download(
            MODEL, local_files_only=True, allow_patterns=MODEL_FILES
        ))
        ready = any(path.glob("*.safetensors"))
    except FileNotFoundError:
        ready = False
    if not ready:
        raise LlmMissingError(
            "相談に答える LLM のモデルが、まだこの PC にありません。"
            f"「hf download {MODEL}」を実行して、ダウンロードしてください"
            " (約 3 GB)。"
        )

    return str(path)


@lru_cache(maxsize=1)
def load_model() -> tuple[Any, Any]:
    """
    モデルを読み込む関数

    読み込みに約 2 秒かかるので, 2 回目からは読み込んだものを使い回す

    Parameters
    ----------
    None

    Returns
    ----------
    loaded: tuple[Any, Any]
        モデルと tokenizer

    Raises
    ----------
    LlmMissingError
        LLM を動かすのに必要なものが, この PC に入っていない場合
    """
    path = find_model()
    model, tokenizer = import_module("mlx_lm").load(path)

    return model, tokenizer


# LLM の返事を, 決まった文と LLM に任せる文に分けて書いていく書き手.
# LLM に全てを任せると選択肢に無いものを勧めることがあるので, 選択肢の名前は
# 渡した候補の中からの選択
class Writer:
    def __init__(self, system: str, user: str):
        # モデルと, 読んだ文を覚えておくキャッシュ
        self._model, self._tokenizer = load_model()
        self._mx = import_module("mlx.core")
        cache = import_module("mlx_lm.models.cache")
        self._cache = cache.make_prompt_cache(self._model)

        # 止める語のうち, 気付く前に LLM へ渡し終えた文字
        self._ahead = ""

        # 考える過程を書かせない入力 (書かせると, 返事まで数十秒かかるため)
        self._feed(self._tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            add_generation_prompt=True, enable_thinking=False
        ))

    def _feed(self, tokens: list[int]) -> None:
        """
        token を LLM に渡し, 次の token の点数を求める関数

        Parameters
        ----------
        tokens: list[int]
            token の並び

        Returns
        ----------
        None
        """
        inputs = self._mx.array(tokens)[None]
        self._scores = self._model(inputs, cache=self._cache)[0, -1]
        self._mx.eval(self._scores)

    def _best(self, tokens: list[int]) -> int:
        """
        候補の中で, 点数の最も高い token を選ぶ関数

        Parameters
        ----------
        tokens: list[int]
            候補の token

        Returns
        ----------
        token: int
            選んだ token
        """
        scores = self._scores[self._mx.array(tokens)]

        return tokens[int(self._mx.argmax(scores))]

    def _encode(self, text: str) -> list[int]:
        """
        文を token の並びにする関数

        Parameters
        ----------
        text: str
            文

        Returns
        ----------
        tokens: list[int]
            token の並び
        """
        tokens = self._tokenizer.encode(text, add_special_tokens=False)

        return list(tokens)

    def say(self, text: str) -> None:
        """
        決まった文を, 返事の続きとして書く関数

        Parameters
        ----------
        text: str
            文

        Returns
        ----------
        None
        """
        rest = text.removeprefix(self._ahead)
        self._ahead = ""
        if rest:
            self._feed(self._encode(rest))

    def write(
        self, stops: list[str], limit: int = MAX_TOKENS
    ) -> tuple[str, str]:
        """
        止める語が出るまで, LLM に続きを書かせる関数

        Parameters
        ----------
        stops: list[str]
            止める語の並び
        limit: int = MAX_TOKENS
            長さの上限 (token)

        Returns
        ----------
        text: str
            LLM が書いた文 (止める語の前まで)
        stop: str
            書くのを止めた語. 止める語が出る前に終わったときは空
        """
        tokens: list[int] = []
        text = ""
        stop = ""
        while len(tokens) < limit:
            token = int(self._mx.argmax(self._scores))
            if token in self._tokenizer.eos_token_ids:
                break
            read = self._tokenizer.decode([*tokens, token])
            found = [(read.index(word), word) for word in stops
                     if word in read]
            if found:
                place, stop = min(found)
                self._ahead = text[place:]

                # 止める語と同じ token に入っていた, 手前の文字
                if read[len(text):place]:
                    self._feed(self._encode(read[len(text):place]))
                text = read[:place]
                break
            tokens.append(token)
            text = read
            self._feed([token])

        # 上限で切れて読めなくなった, 終わりの 1 文字を除いた文
        text = text.rstrip("\ufffd").strip()

        return text, stop

    def pick(self, options: list[str]) -> str:
        """
        候補の 1 つを LLM に選ばせ, 返事の続きとして書く関数

        候補を先頭から 1 token ずつ見比べ, 点数の高い方に絞っていく

        Parameters
        ----------
        options: list[str]
            候補の文の並び (ほかの候補の書き出しと同じ候補は渡せない)

        Returns
        ----------
        option: str
            選んだ候補
        """
        self._ahead = ""
        left = {option: self._encode(option) for option in options}
        place = 0
        while len(left) > 1:
            token = self._best(sorted({ids[place] for ids in left.values()}))
            left = {
                option: ids for option, ids in left.items()
                if ids[place] == token
            }
            if len(left) > 1:
                self._feed([token])
                place += 1
        [(option, ids)] = left.items()
        self._feed(ids[place:])

        return option


@contextmanager
def open_writer(system: str, user: str) -> Iterator[Writer]:
    """
    LLM に文を渡し, 返事を書き始める関数

    Parameters
    ----------
    system: str
        役割と決まり
    user: str
        問題の設定と質問

    Yields
    ----------
    writer: Writer
        返事の書き手 (同じ文を渡すと, いつも同じ返事になる)

    Raises
    ----------
    LlmMissingError
        LLM を動かすのに必要なものが, この PC に入っていない場合
    """
    with _lock:
        yield Writer(system, user)
