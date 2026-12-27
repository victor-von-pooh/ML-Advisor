# ML-Advisor

「機械学習を全て GUI 上で行う」取り組みのうち, 相談の部分を担当するライブラリ. ML-Studio で何を入力するか迷った人に, 手元の PC で動く LLM が端的に勧めるようにするために作っている. 最初の対象は「問題の設定」の段階.

## 決まり

- 聞かれたときに勧めるだけで, 答えを勝手に埋めない
- 問い, 選択肢, 使える雛形の判定は, [ML-Quest](https://github.com/victor-von-pooh/ML-Quest) が返すものを使う
- 外の LLM の API を使わない. 使うたびの費用がかからず, 問題の中身も PC の外に出ない

## 導入

```bash
pip install \
    "ml-quest @ git+https://github.com/victor-von-pooh/ML-Quest.git" \
    "ml-advisor @ git+https://github.com/victor-von-pooh/ML-Advisor.git"
```

Python 3.10 以上. ML-Quest は PyPI に無いので, 同じコマンドで `main` から入れる. 並べ忘れると, pip は ML-Quest を PyPI で探し, 見つからずに止まる. uv で入れる場合は `pyproject.toml` の `[tool.uv.sources]` が効くので, 並べなくてよい.

## 開発

```bash
git clone https://github.com/victor-von-pooh/ML-Advisor.git
cd ML-Advisor
pip install \
    "ml-quest @ git+https://github.com/victor-von-pooh/ML-Quest.git" \
    -e ".[dev]"
pytest
```

## 文書

- [CODING_STYLE.md](CODING_STYLE.md): コードの書き方
- [CLAUDE.md](CLAUDE.md): このリポジトリで作業するときの方針

## ライセンス

MIT
