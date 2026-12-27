import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pytest

from ml_advisor import LlmMissingError, llm

# 1 文字を 1 token とみなす語彙 (終わりの token は 0). 最後の 1 つだけは, 止め
# る語と, その手前の文字が一緒の token
WORDS = [
    *"\0\n今の問題は少ないで、。「」はいえを選びましょうXYZ決まり質問とた",
    "いので、"
]


# 1 文字を 1 token とする tokenizer の代わり
class FakeTokenizer:
    eos_token_ids = {0}

    def __init__(self):
        # 会話の渡され方の記録
        self.options: dict[str, Any] = {}

    def apply_chat_template(
        self, messages: list[dict], **options: Any
    ) -> list[int]:
        """
        会話を LLM への入力にする関数

        Parameters
        ----------
        messages: list[dict]
            会話
        **options: Any
            入力の作り方

        Returns
        ----------
        tokens: list[int]
            会話の token
        """
        self.options = options
        text = "".join(item["content"] for item in messages)

        return self.encode(text, add_special_tokens=False)

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        """
        文を token にする関数

        Parameters
        ----------
        text: str
            文
        add_special_tokens: bool
            始まりの印を付けるか

        Returns
        ----------
        tokens: list[int]
            token の並び
        """
        assert not add_special_tokens

        return [WORDS.index(word) for word in text]

    def decode(self, tokens: list[int]) -> str:
        """
        token を文にする関数

        Parameters
        ----------
        tokens: list[int]
            token の並び

        Returns
        ----------
        text: str
            文
        """
        return "".join(WORDS[token] for token in tokens)


# 決めておいた返事のとおりに続きを書く, モデルの代わり
class FakeModel:
    def __init__(self):
        # 書きたい返事と, 会話の後に読んだ文
        self.reply = ""
        self.read = ""
        self.started = False

    def __call__(self, inputs: np.ndarray, cache: list) -> np.ndarray:
        """
        次の文字の点数を返す関数

        Parameters
        ----------
        inputs: np.ndarray
            読む token (1, 長さ)
        cache: list
            読んだ文のキャッシュ

        Returns
        ----------
        scores: np.ndarray
            点数 (1, 長さ, 語彙の数)
        """
        if self.started:
            self.read += "".join(WORDS[token] for token in inputs[0])
        self.started = True
        scores = np.zeros((1, inputs.shape[1], len(WORDS)))
        rest = self.reply.removeprefix(self.read)
        going = self.reply.startswith(self.read) and rest
        words = [word for word in WORDS if rest.startswith(word)]
        scores[0, -1, WORDS.index(max(words, key=len)) if going else 0] = 1

        return scores


# 呼ばれ方を覚える, mlx-lm と huggingface_hub の代わり
class FakeMlx:
    def __init__(self, folder: Path):
        # ダウンロード済みのモデルのフォルダを保存
        self.folder = folder

        # モデルと, 呼ばれ方の記録
        self.model = FakeModel()
        self.tokenizer = FakeTokenizer()
        self.loads: list[str] = []
        self.searches: list[dict] = []

    def snapshot_download(self, name: str, **options: Any) -> str:
        """
        モデルのフォルダを返す関数

        Parameters
        ----------
        name: str
            モデルの名前
        **options: Any
            探し方

        Returns
        ----------
        path: str
            フォルダ

        Raises
        ----------
        FileNotFoundError
            フォルダが無い場合
        """
        self.searches.append({"name": name, **options})
        if not self.folder.exists():
            raise FileNotFoundError(name)

        return str(self.folder)

    def load(self, path: str) -> tuple[FakeModel, FakeTokenizer]:
        """
        モデルを読み込む関数

        Parameters
        ----------
        path: str
            モデルのフォルダ

        Returns
        ----------
        loaded: tuple[FakeModel, FakeTokenizer]
            モデルと tokenizer
        """
        self.loads.append(path)

        return self.model, self.tokenizer


@pytest.fixture
def fake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[FakeMlx]:
    """
    LLM を動かすライブラリを代わりに差し替える fixture

    Parameters
    ----------
    tmp_path: Path
        一時フォルダ
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う

    Yields
    ----------
    module: FakeMlx
        代わりのライブラリ (モデルはダウンロード済み)
    """
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "model.safetensors").touch()
    module = FakeMlx(folder)
    core = SimpleNamespace(
        array=np.array, argmax=np.argmax, eval=lambda scores: None
    )
    cache = SimpleNamespace(make_prompt_cache=lambda model: [])
    for name, item in [
        ("mlx_lm", module), ("huggingface_hub", module),
        ("mlx.core", core), ("mlx_lm.models.cache", cache)
    ]:
        monkeypatch.setitem(sys.modules, name, item)
    llm.load_model.cache_clear()
    yield module
    llm.load_model.cache_clear()


def test_reply_is_written_in_turns(fake: FakeMlx) -> None:
    """
    決まった文, LLM が書く文, 選んだ候補が 1 つの返事としてつながり, 止める
    語が 2 度書かれないことを確かめる関数

    Parameters
    ----------
    fake: FakeMlx
        代わりのライブラリ

    Returns
    ----------
    None
    """
    fake.model.reply = "今の問題は少ないので、「Y」を選びましょう。"
    with llm.open_writer("決まり", "質問") as writer:
        writer.say("今の問題は")
        words = writer.write(["ので、", "。"])
        writer.say("ので、「")
        picked = writer.pick(["X」", "Y」", "Z」"])
        writer.say("を選びましょう。")

    assert words == ("少ない", "ので、")
    assert picked == "Y」"
    assert fake.model.read == fake.model.reply
    assert fake.tokenizer.options["enable_thinking"] is False


@pytest.mark.parametrize("wanted, options, picked", [
    # 候補に無いものを書こうとしたとき
    ("Z」", ["X」", "Y」"], "X」"),
    # 書き出しが同じ候補
    ("XY」", ["X」", "XY」", "XZ」"], "XY」"),
    ("X」", ["X」", "XY」", "XZ」"], "X」"),
    # 候補が 1 つ
    ("Z」", ["いいえ"], "いいえ")
])
def test_pick_stays_in_the_options(
    wanted: str, options: list[str], picked: str, fake: FakeMlx
) -> None:
    """
    LLM が何を書こうとしても, 渡した候補の 1 つが選ばれることを確かめる関数

    Parameters
    ----------
    wanted: str
        LLM が書こうとする文
    options: list[str]
        候補
    picked: str
        選ばれる候補
    fake: FakeMlx
        代わりのライブラリ

    Returns
    ----------
    None
    """
    fake.model.reply = wanted
    with llm.open_writer("決まり", "質問") as writer:
        assert writer.pick(options) == picked
    assert fake.model.read == picked


@pytest.mark.parametrize("reply, written", [
    ("少ない", "少ない"),
    ("は" * 1000, "は" * 20)
])
def test_writing_always_ends(
    reply: str, written: str, fake: FakeMlx
) -> None:
    """
    止める語を書かない LLM でも, 返事の終わりか長さの上限で止まることを確か
    める関数

    Parameters
    ----------
    reply: str
        LLM が書こうとする文
    written: str
        書けた文
    fake: FakeMlx
        代わりのライブラリ

    Returns
    ----------
    None
    """
    fake.model.reply = reply
    with llm.open_writer("決まり", "質問") as writer:
        assert writer.write(["。"], limit=20) == (written, "")


def test_model_is_loaded_once(fake: FakeMlx) -> None:
    """
    モデルを 1 度だけ読み込み, 2 回目からは使い回すことを確かめる関数

    Parameters
    ----------
    fake: FakeMlx
        代わりのライブラリ

    Returns
    ----------
    None
    """
    for _ in range(2):
        with llm.open_writer("決まり", "質問"):
            pass

    assert fake.loads == [str(fake.folder)]


def open_once() -> None:
    """
    返事を書き始めて, すぐに閉じる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    with llm.open_writer("決まり", "質問"):
        pass


def test_model_is_never_downloaded(fake: FakeMlx) -> None:
    """
    約 3 GB のモデルを黙ってダウンロードせず, ダウンロードの手順を伝えること
    を確かめる関数

    Parameters
    ----------
    fake: FakeMlx
        代わりのライブラリ

    Returns
    ----------
    None
    """
    # 途中で止めたダウンロード (重みが無い) と, 1 度もしていないときの確認
    (fake.folder / "model.safetensors").unlink()
    with pytest.raises(LlmMissingError, match=f"hf download {llm.MODEL}"):
        open_once()
    fake.folder.rmdir()
    with pytest.raises(LlmMissingError, match=f"hf download {llm.MODEL}"):
        open_once()

    assert fake.loads == []
    assert len(fake.searches) == 2
    assert all(item["local_files_only"] is True for item in fake.searches)


def test_model_can_be_added_later(fake: FakeMlx) -> None:
    """
    モデルが無くて失敗した後に, ダウンロードすれば, 起動し直さなくても返事
    が返ることを確かめる関数

    Parameters
    ----------
    fake: FakeMlx
        代わりのライブラリ

    Returns
    ----------
    None
    """
    weights = fake.folder / "model.safetensors"
    weights.unlink()
    with pytest.raises(LlmMissingError):
        open_once()
    weights.touch()

    open_once()

    assert fake.loads == [str(fake.folder)]


def test_missing_library_is_told(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    LLM を動かすライブラリが無い PC で, 何を入れるかを伝えることを確かめる
    関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        ライブラリを読み込めなくするのに使う

    Returns
    ----------
    None
    """
    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    llm.load_model.cache_clear()

    with pytest.raises(LlmMissingError, match="pip install \"mlx-lm>="):
        open_once()
