# ML-Advisor

「機械学習を全て GUI 上で行う」取り組みのうち, 相談の部分を担当するライブラリ. ML-Studio で何を入力するか迷った人に, 手元の PC で動く LLM が端的に勧めるようにするために作っている. 最初の対象は「問題の設定」の段階.

## 決まり

- 聞かれたときに勧めるだけで, 答えを勝手に埋めない
- 問い, 選択肢, 使える雛形の判定は, [ML-Quest](https://github.com/victor-von-pooh/ML-Quest) が返すものを使う
- 学習のコードを作れるかどうかは, LLM に答えさせず, ML-Quest の判定で答える
- 選択肢のある問いでは, ML-Quest の選択肢の中からだけ勧める
- 外の LLM の API を使わない. 使うたびの費用がかからず, 問題の中身も PC の外に出ない

## 導入

```bash
pip install \
    "ml-quest @ git+https://github.com/victor-von-pooh/ML-Quest.git" \
    "ml-advisor @ git+https://github.com/victor-von-pooh/ML-Advisor.git"
```

Python 3.10 以上. ML-Quest は PyPI に無いので, 同じコマンドで `main` から入れる. 並べ忘れると, pip は ML-Quest を PyPI で探し, 見つからずに止まる. uv で入れる場合は `pyproject.toml` の `[tool.uv.sources]` が効くので, 並べなくてよい.

相談に答える LLM は Apple silicon の Mac と Python 3.11 以上で動く. LLM を動かすライブラリとモデル (約 3 GB) を 1 度だけ入れる.

```bash
pip install "mlx-lm>=0.32"
hf download mlx-community/Qwen3.5-4B-MLX-4bit
```

## 使い方

問題の設定のファイルと質問を渡すと, 返事が返る. 返事は Mac の中だけで作る. 端末のコマンドは 1 回ごとにモデルを読み込むので, メモリの空きが少ないと 10 秒以上かかる. Python から続けて聞くときは, 2 回目から数秒で返る.

```bash
ml-advisor problem.yaml "作り方は何を選ぶとよいですか？" --question ml.parts.0.method
```

`--question` は迷っている問いの識別子で, `problem.yaml` のキーを「.」でつないだもの. 書かなければ次に答える問いになる. Python からは次のように使う.

```python
from ml_advisor import advise
from ml_quest import load_problem

advice = advise(load_problem("problem.yaml"), "作り方は何を選ぶとよいですか？")
print(advice["text"])
```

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
