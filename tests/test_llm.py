import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from ml_advisor import LlmMissingError, llm


# 渡された会話をそのまま返す tokenizer の代わり
class FakeTokenizer:
    def apply_chat_template(
        self, messages: list[dict], **options: Any
    ) -> dict:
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
        prompt: dict
            会話と作り方
        """
        return {"messages": messages, **options}


# 呼ばれ方を覚える, mlx-lm と huggingface_hub の代わり
class FakeMlx:
    def __init__(self, folder: Path):
        # ダウンロード済みのモデルのフォルダを保存
        self.folder = folder

        # 呼ばれ方の記録
        self.loads: list[str] = []
        self.prompts: list[dict] = []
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

    def load(self, path: str) -> tuple[SimpleNamespace, FakeTokenizer]:
        """
        モデルを読み込む関数

        Parameters
        ----------
        path: str
            モデルのフォルダ

        Returns
        ----------
        loaded: tuple[SimpleNamespace, FakeTokenizer]
            モデルと tokenizer
        """
        self.loads.append(path)

        return SimpleNamespace(), FakeTokenizer()

    def generate(
        self, model: Any, tokenizer: Any, prompt: dict, max_tokens: int
    ) -> str:
        """
        返事を作る関数

        Parameters
        ----------
        model: Any
            モデル
        tokenizer: Any
            tokenizer
        prompt: dict
            入力
        max_tokens: int
            返事の長さの上限

        Returns
        ----------
        text: str
            返事
        """
        self.prompts.append({**prompt, "max_tokens": max_tokens})

        return "\n返事。\n"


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
    monkeypatch.setitem(sys.modules, "mlx_lm", module)
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    llm.load_model.cache_clear()
    yield module
    llm.load_model.cache_clear()


def test_model_is_loaded_once(fake: FakeMlx) -> None:
    """
    モデルを 1 度だけ読み込み, 考える過程を書かせず, 長さの上限を付けて返事
    を作ることを確かめる関数

    Parameters
    ----------
    fake: FakeMlx
        代わりのライブラリ

    Returns
    ----------
    None
    """
    texts = [llm.generate("決まり", text) for text in ("質問 1", "質問 2")]

    assert texts == ["返事。", "返事。"]
    assert fake.loads == [str(fake.folder)]
    assert [item["content"] for item in fake.prompts[1]["messages"]] == [
        "決まり", "質問 2"
    ]
    assert fake.prompts[0]["enable_thinking"] is False
    assert fake.prompts[0]["max_tokens"] == llm.MAX_TOKENS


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
        llm.generate("決まり", "質問")
    fake.folder.rmdir()
    with pytest.raises(LlmMissingError, match=f"hf download {llm.MODEL}"):
        llm.generate("決まり", "質問")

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
        llm.generate("決まり", "質問")
    weights.touch()

    assert llm.generate("決まり", "質問") == "返事。"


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
        llm.generate("決まり", "質問")
