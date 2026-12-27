import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 読み込みに時間がかかり, 入らない PC もある, LLM を動かすライブラリ
HEAVY = ("mlx", "mlx_lm", "torch", "transformers")


def test_import_is_light() -> None:
    """
    パッケージを読み込むだけでは, LLM のライブラリを読まないことを確かめる
    関数 (画面のアプリの起動を遅くしないため)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # ほかのテストが読んだ名前が混ざらない, 新しい Python での確認
    code = (
        "import sys, ml_advisor; "
        f"print([name for name in {HEAVY!r} if name in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        check=True
    )

    assert result.stdout.strip() == "[]"


def test_quest_is_not_pinned() -> None:
    """
    ML-Quest をバージョンの下限だけで指定していることを確かめる関数 (使う側の
    アプリが選んだ ML-Quest と食い違わないため)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    listed = re.search(r"^dependencies = \[(.*?)\]", text, re.M | re.S)

    assert listed is not None
    assert [
        item for item in re.findall(r'"([^"]+)"', listed.group(1))
        if item.startswith("ml-quest")
    ] == ["ml-quest>=0.1.6"]
