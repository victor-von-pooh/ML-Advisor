"""
手元の PC で LLM を動かす

mlx-lm は Apple silicon の Mac でだけ動き, 読み込みに 1 秒ほどかかるので,
文を作るときに初めて読み込む
"""
import threading
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any

# 使うモデル (Hugging Face の名前). 4 bit の重みで, 約 3 GB
MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"

# モデルを動かすのに要るファイル (説明の文書などは, 無くてもダウンロード済み)
MODEL_FILES = ["*.json", "*.jinja", "*.safetensors"]

# 返事の長さの上限 (token). 2, 3 文の返事には十分で, 同じ文を繰り返し始め
# ても数秒で止まる長さ
MAX_TOKENS = 300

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


def generate(system: str, user: str) -> str:
    """
    LLM に文を渡し, 返事を受け取る関数

    Parameters
    ----------
    system: str
        役割と決まり
    user: str
        問題の設定と質問

    Returns
    ----------
    text: str
        返事 (同じ文を渡すと, いつも同じ返事になる)

    Raises
    ----------
    LlmMissingError
        LLM を動かすのに必要なものが, この PC に入っていない場合
    """
    with _lock:
        model, tokenizer = load_model()

        # 考える過程を書かせない入力 (書かせると, 返事まで数十秒かかるため)
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            add_generation_prompt=True, enable_thinking=False
        )
        text = import_module("mlx_lm").generate(
            model, tokenizer, prompt, max_tokens=MAX_TOKENS
        )

    return str(text).strip()
