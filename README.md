# GENIAC-PRIZE 2026 APTO自由参加課題 予選シミュレーション環境（geniac-sim v1.1）

GENIAC-PRIZE 2026 APTO自由参加課題の予選で使うシミュレーション環境。MuJoCo上に、双腕ロボットOpenArm v2と、それを据え付けた作業セルOpenArm v2 Cell（いずれもEnactic社）を再現している。手元のPCで、次のタスクの学習用データを作成し、ポリシーを評価できる。

**タスク：マグカップのピックアンドプレイス**

マグカップをつかんでコースターの上に立てて置き、取っ手をコースターの赤い目印の向きに合わせる。マグカップが複数（2個または3個、コースターも同数）のシーンでは、すべてのマグカップを別々のコースターに置く。

> v1.1（2026年12月18日版）。v1.0からの変更は[v1.0.0からの変更](#v100からの変更)、v0.1からの変更は[v0.1からの変更](#v01からの変更)。

---

## 目次

1. [構成](#構成)
2. [動作環境](#動作環境)
3. [インストール](#インストール)
4. [クイックスタート](#クイックスタート)
5. [タスクの仕様](#タスクの仕様)
6. [公式の評価](#公式の評価)
7. [データ作成スクリプト](#データ作成スクリプト)
8. [データの記録（LeRobot形式）](#データの記録lerobot形式)
9. [手元での評価](#手元での評価)
10. [Pythonから使う](#pythonから使う)
11. [提出とルール](#提出とルール)
12. [スケジュール](#スケジュール)
13. [v1.0.0からの変更](#v100からの変更)
14. [v0.1からの変更](#v01からの変更)
15. [既知の問題](#既知の問題)
16. [不具合の報告と質問](#不具合の報告と質問)
17. [ライセンス](#ライセンス)

---

## 構成

| 構成要素 | 内容 |
|---|---|
| 環境（Gymnasium） | `geniac/Table-v0`（テーブル）と`geniac/Circle-v0`（円形ベルト。既定は6cm/sの定速）。どちらもマグカップ1〜3個（コースターも同数）で、マグカップは6種類のモデルから選ぶ。観測はカメラ画像5枚、天井カメラの深度画像、両腕の関節角度・グリッパの開度、アクションは両腕の関節の目標角度とグリッパの指令値（30Hz） |
| `geniac-render` | エピソード開始時のカメラ画像を保存する。インストールの確認に使う |
| `geniac-view` | エピソード開始時のシーンをMuJoCoのビューアで開く |
| `geniac-demo` | データ作成スクリプトを実行し、エピソードごとの成功と失敗を表示する。動画も出力できる |
| `geniac-record` | データ作成スクリプトで成功したエピソードを、LeRobot形式（30fps）のデータセットに記録する |
| `geniac-eval` | 自作のポリシー（Pythonのクラス）を練習用シードで実行し、段階ごとの達成数と平均点を表示する。`--isolated`で、公式の評価と同じくポリシーを別のプロセスで実行する |
| `geniac-submit` | 提出用のディレクトリを検査してまとめ、アップロードする（[提出の手順](#提出の手順)） |
| 評価コード | `src/geniac_sim/scoring.py`。基本点（リーチング、つかみ、持ち上げ、設置、直立）と加点（取っ手の向き、所要時間）を計算する。評価コードは公式の評価と同じ |

学習と推論のコードは含まない。手法と実装は各チームで自由に選ぶ（[提出とルール](#提出とルール)の範囲で）。

## 動作環境

| 項目 | 内容 |
|---|---|
| OS | macOS（Apple Silicon）、Linux（Ubuntu 22.04 / 24.04）。動作確認はmacOS（Apple M5）とUbuntu 24.04（NVIDIA GPUあり、およびGPUなし）で行った。Windows（WSL2のUbuntu）は未確認 |
| Python | 3.12（`uv`が用意する） |
| ディスク | 約2.7GB（仮想環境`.venv`1.3GB、uvのダウンロードキャッシュ1.3GB、Python約70MB。キャッシュは`uv cache clean`で削除できる）＋データセット（テーブルで記録した1エピソードで約23MB） |
| GPU | 必須ではない（物理計算はCPUで行う）。カメラ画像の描画はOpenGLで行い、GPUの無いLinuxでは非常に遅い（[既知の問題](#既知の問題)）。学習にはNVIDIAのGPUを推奨 |

### バージョン

このリポジトリはv1.1.0（Gitタグ`v1.1.0`）。依存パッケージのバージョンは`pyproject.toml`で固定し、間接的な依存も含めて`uv.lock`で固定している。

| パッケージ | バージョン | 配布元のタグとコミット |
|---|---|---|
| MuJoCo（`mujoco`） | 4.1.0 | [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco)のタグ`4.1.0`（`86d5b4407bb22242dfed458c1be8d7e0997ed492`） |
| OpenArmのモデル（`openarm-mujoco`） | 3.1.0 | [enactic/openarm_mujoco](https://github.com/enactic/openarm_mujoco)のタグ`3.1.0`（`94570a66bd0363a8d9b58ef3f861f9447ee58678`） |
| LeRobot（`lerobot[dataset]`） | 0.7.1 | [huggingface/lerobot](https://github.com/huggingface/lerobot)のタグ`v0.7.1`（`059f344f98de95cbe221819b7d62683f9a4a43c6`）。データセット形式はv3.0 |
| Gymnasium | 1.4.0 | PyPI |
| PyTorch（`torch`、`torchvision`） | 2.15.0、0.29.2 | PyPI |
| PyAV（`av`） | 15.1.0 | PyPI |
| NumPy | 2.5.5 | PyPI |
| Pillow | 13.0.0 | PyPI |

## インストール

1. パッケージ管理ツール`uv`をインストールする（インストール済みなら不要）。

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. リポジトリを取得し、依存パッケージをインストールする。バージョンはすべて`uv.lock`で固定している。

   ```bash
   git clone https://github.com/APTO-Inc/apto-geniac-prize-2026-physical-ai-challenge.git
   cd apto-geniac-prize-2026-physical-ai-challenge
   uv sync
   ```

   `.venv/`にPython 3.12、MuJoCo 4.1.0、ロボットと作業セルのモデル（openarm-mujoco 3.1.0）、PyTorch、LeRobot 0.7.1などが入る。`uv sync`は、キャッシュが空のMacで約1分かかる（回線の速さによる）。以降のコマンドは`uv run ...`で実行する。

3. カメラ画像を保存して、インストールを確認する。

   ```bash
   uv run geniac-render --task table --seed 0
   ```

   `--seed`は、物体の配置と見た目を決める乱数の種（整数）。`renders/`に5枚のカメラ画像と全体図（`table_seed0_overview.png`）が出力される。テストは`uv run pytest -q`で実行できる。

4. シーンをMuJoCoのビューアで開く（画面のあるPCのみ）。

   ```bash
   uv run geniac-view --task table --seed 0
   ```

   視点はマウスで動かす。ビューアのCameraメニューで、観測に使うカメラ（天井、頭部、左手首、右手首）の視点に切り替えられる。円形ベルトを開くには`--task circle`、見た目のランダム化を止めるには`--no-appearance`を付ける。ビューアでもベルトは動く（速さの指定は[ベルトの速さ](docs/task_spec.md#ベルトの速さ円形ベルト)）。

**FFmpeg**：データセットの動画を速く読み込むため、FFmpegのインストールを推奨（Mac：`brew install ffmpeg`、Ubuntu：`sudo apt install ffmpeg`）。無い場合はLeRobotが別の読み込み方法に切り替え、警告を1行表示する。

**Linux**：描画にはEGLを使う（自動で設定される）。`libEGL`が見つからない場合は`sudo apt install libegl1`を実行する。GPUの無いPCでは`sudo apt install libosmesa6`を実行し、環境変数`MUJOCO_GL=osmesa`を設定する（描画は遅くなる）。AWSのDeep Learning AMIなど、`LD_LIBRARY_PATH`にシステムのCUDA（cuDNN）が含まれる環境では、PyTorch同梱のcuDNNとバージョンが合わず、PyTorchの畳み込みが`CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`で止まる。`geniac-eval`は、このパスを自動で外して実行する。自作のスクリプトでPyTorchを使う場合は、先に`unset LD_LIBRARY_PATH`を実行する。

## クイックスタート

```bash
# 1. データ作成スクリプトを20エピソード実行し、成功と失敗を表示する（カメラ画像なしのため数秒）
uv run geniac-demo --task table --episodes 20

# 2. 1エピソードを動画にする（videos/table_seed0.mp4：5枚のカメラ画像と全体図）
uv run geniac-demo --task table --episodes 1 --video videos/

# 3. 成功した10エピソードをLeRobot形式で記録する（Macで約8分）
uv run geniac-record --task table --demos 10 --root data/table_10

# 4. 記録したエピソードを再生し、記録どおりに動くことを確認する
uv run python examples/02_replay_episode.py --root data/table_10 --episode 0

# 5. 評価の流れを確認する（ランダムなポリシーのため点はほとんど取れない。Macで1エピソード約1.5分）
uv run geniac-eval --policy random --task table --episodes 2

# 6. ポリシーのテンプレートで評価する
uv run geniac-eval --policy examples/03_my_policy.py:MyPolicy --task table --episodes 2

# 7. マグカップ2個（コースター2枚）のシーンでデータ作成スクリプトを実行する
uv run geniac-demo --task table --mugs 2 --episodes 10

# 8. 標準のマグカップの代わりにティーカップでデータ作成スクリプトを実行する
uv run geniac-demo --task table --mug-model teacup --episodes 10
```

円形ベルトは`--task circle`、マグカップ3個は`--mugs 3`、マグカップのモデルをエピソードごとにランダムに選ぶには`--mug-model random`。環境を直接動かす最小の例は`examples/01_random_policy.py`。

## タスクの仕様

ロボット、シーン、マグカップのモデル、ポリシーの入出力、初期配置の範囲、ベルトの速さの設定は、[docs/task_spec.md](docs/task_spec.md)に記載している。

## 公式の評価

### 評価の条件

「参加者向け資料」の「評価の条件」。

### 配布物と評価の対応

「参加者向け資料」の「配布物と評価の対応」。

### 最終スコア

- シミュレータのグリッチを悪用した動きは、運営が無効と判断する可能性がある。
- 同点の場合は、設置までの平均時間（短いほうが上位）、次に動きの滑らかさ（アクションの加加速度（躍度）の2乗平均。小さいほうが上位）で順位を決める。
- 詳しくは「参加者向け資料」の「最終スコア」。

### 練習用シード

`geniac-eval`の既定は練習用シード（`src/geniac_sim/data/practice_seeds.json`）：マグカップ1個はテーブル1000000〜1000099、円形ベルト2000000〜2000099。2個はテーブル1100000〜1100099、円形ベルト2100000〜2100099。3個はテーブル1200000〜1200099、円形ベルト2200000〜2200099。

`--mug-model`を指定したときの練習用シードは、上の範囲にモデルごとの値を足した範囲：`teacup` +10000、`round_mug` +30000、`frame_handle_mug` +50000（1個だけ）、`soup_mug` +60000（1個だけ）、`random` +70000、`low_soup_mug` +80000（テーブルで1〜3個、円形ベルトで1個と2個）。例：ティーカップ1個のテーブルは1010000〜1010099。

## データ作成スクリプト

学習用のデータを自動で作成するスクリプト（`geniac-demo`、`geniac-record`）の動作、成功する配置の数、失敗する配置の例は、[docs/demo_script.md](docs/demo_script.md)に記載している。

## データの記録（LeRobot形式）

```bash
uv run geniac-record --task table --demos 50 --root data/table_50
uv run geniac-record --task circle --demos 20 --root data/circle_20 --seed-start 5000
uv run geniac-record --task table --mugs 2 --demos 10 --root data/table_2mugs_10
uv run geniac-record --task table --mug-model teacup --demos 10 --root data/table_teacup_10
```

- LeRobot 0.7.1のデータセット形式（v3.0）で保存する。LeRobot 0.7.1の`LeRobotDataset`で読み込める。
- 最初にカメラ画像なしでシードを順に実行し、成功したシードだけをカメラ画像付きで再実行して記録する。
- 1フレームは1/30秒。保存する内容：

| キー | 内容 |
|---|---|
| `observation.state` | 16個（観測の`state`と同じ） |
| `action` | 16個（そのフレームで出したアクション。次の1/30秒の間保持される） |
| `observation.images.<画像名>` | 動画（`obs["images"]`のキーと同じ5種類。既定は5枚とも元の解像度） |
| `observation.images.ceiling_depth` | 天井カメラの深度画像（天井カメラを記録する場合）。LeRobotの深度画像の形式（12ビット、HEVC）で保存。読み込むとmm単位のfloat32（値は整数）、形は(1, 600, 960)。元の深度画像との差は最大1mm |

- 記録するエピソードは、スクリプトの動作が終わった時点（最後に短く静止した後）で打ち切る（評価のエピソードは常に最後まで実行する）。エピソードの最後まで記録する場合は`--until end`。
- `--mugs`と`--mug-model`は`geniac-demo`と同じ（マグカップが複数のときは、すべてのマグカップを置いたエピソードだけを記録する）。データセットの形式は同じで、マグカップが複数のときはフレームの指示文（`task`）だけが変わる。
- 記録したシードと結果（マグカップの数とモデル、ベルトの速さ、見た目の設定を含む）は`<root>/geniac_record.json`に保存する。データは`--root`にだけ書き込み、アップロードはしない。
- テーブルで記録した1エピソードは約16.5秒（496フレーム）、5枚のカメラ画像と深度画像で約23MB。
- 記録を軽くするオプション：`--cameras ceiling,wrist_right`（使う画像だけ。名前は`obs["images"]`のキー）、`--image-downscale 2`（縦横1/2）。評価では常に5枚とも元の解像度で描画する。縮小した画像で学習したポリシーは、評価時にポリシーの中で同じ縮小を行う（`geniac_sim.images.downscale`。深度画像は`geniac_sim.images.downscale_depth`）。
- 動画の圧縮はLeRobotの既定（AV1）。Macでは処理時間の大半がカメラ画像の描画で、圧縮方式を変えても速くならない（4並列のとき、1プロセスが1エピソードを処理する時間はAV1で97〜129秒、`h264_videotoolbox`で99秒）。NVIDIAのGPUがあるLinuxでは、`--vcodec h264_nvenc`で圧縮のCPU負荷がAV1の約1/4になる。
- 並列数は`--workers`（既定は最大4）。描画は1つのGPUを共有するため、Macでは4より増やしても速くならない。

## 手元での評価

```bash
uv run geniac-eval --policy <ポリシー> --task table --episodes 20 --workers 4
```

| `--policy` | 内容 |
|---|---|
| `<ファイル.py>:<クラス名>` | 自作のPythonクラス（引数なしで作れること）。テンプレート：`examples/03_my_policy.py` |
| `random` | ランダムなポリシー（動作確認用） |
| `expert` | データ作成スクリプト（参考値。提出はできない。推論時間の上限は適用しない） |

- 既定は練習用シード（`--seeds practice`）。`--task both`で両方のシーン、`--video 3`で最初の3エピソードを動画にする。`--mugs 2`または`--mugs 3`でマグカップが複数のシーン（練習用シードもその数のもの）。`--mug-model teacup`または`--mug-model random`でマグカップのモデルを選ぶ（練習用シードもそのモデルのもの）。
- 公式の評価と同じく、エピソードの最後まで5枚のカメラ画像と深度画像（元の解像度）付きで実行する。Macでは30秒のエピソード1つに約1.5分（＋推論時間）。
- ポリシーの例外、不正なアクション、推論時間の超過（`--time-limit`はエピソード30秒あたりの秒数、既定は60秒。0で無制限）があると、エピソードはその時点で終わり、最後に終わったステップの状態で採点する。1ステップも終わっていなければ0点（公式の評価と同じ）。
- マグカップが複数のときはマグカップごとの達成数、モデルが複数のときはモデルごとの達成数と平均点も表示する。
- 結果は`eval_results/results.json`（エピソードごと）と`eval_results/results.csv`に保存する。
- `--isolated`：公式の評価と同じく、ポリシーを別のプロセスで実行する（観測だけを渡し、アクションだけを受け取る）。1回の`reset`または`act`が120秒以内に応答しない場合やポリシーのプロセスが終了した場合は、そのエピソードはその時点で終わり（最後に終わったステップの状態で採点する）、それ以降のエピソードは0点になる。エラーの理由は`results.json`の`error_code`に入る。`random`と`expert`には使えない。例：`uv run geniac-eval --policy examples/03_my_policy.py:MyPolicy --task table --episodes 2 --isolated`

**ポリシーのクラスの書き方**（提出するポリシーも同じ形。[提出の手順](#提出の手順)）：

```python
class MyPolicy:
    def reset(self) -> None:
        ...  # エピソードの開始時に呼ばれる

    def act(self, observation: dict) -> np.ndarray:
        ...  # 1/30秒ごとに呼ばれ、16個の値のアクションを返す
```

`observation`は[ポリシーの入力仕様](docs/task_spec.md#ポリシーの入力仕様観測)の観測と同じ。

## Pythonから使う

```python
import gymnasium as gym
import geniac_sim  # 環境を登録する

env = gym.make("geniac/Table-v0")          # 円形ベルトは "geniac/Circle-v0"
obs, info = env.reset(seed=123)
print(info["layout"])                       # このエピソードの配置（評価ではポリシーに渡さない）

action = obs["state"].copy()                # 今の姿勢を保つアクション
obs, reward, terminated, truncated, info = env.step(action)
print(info["score"], info["lifted"], info["placed"])
```

主なオプション（`gym.make(環境ID, オプション=...)`または`geniac_sim.env.GeniacEnv(task, オプション=...)`）：

| オプション | 既定 | 内容 |
|---|---|---|
| `cameras` | `"all"` | 描画するカメラ（名前のリスト）。天井カメラを含めると深度画像も出る。`None`で画像なし（高速。成功するシードの選別などに使う） |
| `appearance` | `True` | 見た目のランダム化（`True`はマグカップの色だけ、`"all"`は照明とシートの色も、`False`はなし） |
| `layout_ranges` | [初期配置の範囲](docs/task_spec.md#初期配置の範囲) | 配置の範囲（辞書） |
| `scoring` | 公式の配点 | 配点と閾値（辞書） |
| `n_mugs` | 1 | マグカップ（とコースター）の数、1〜3 |
| `mugs` | `None` | マグカップのモデル（[マグカップのモデル](docs/task_spec.md#マグカップのモデル)）。`None`はすべて標準のマグカップ |
| `episode_s` | 30.0×`n_mugs` | 1エピソードの長さ[s] |
| `pairing` | `"outcome"` | マグカップを評価するコースターの決め方（`"outcome"`：結果から決める、`"fixed"`：配置の`targets`） |
| `score_over_mugs` | `"mean"` | エピソードの点の決め方（`"mean"`：平均、`"sum"`：合計） |
| `belt_speed` | `None` | 円形ベルトの速さ（`None`は配置の速さ、6cm/sの定速。[ベルトの速さ](docs/task_spec.md#ベルトの速さ円形ベルト)） |

データ作成スクリプトを自作のコードから使う例：

```python
from geniac_sim.env import GeniacEnv
from geniac_sim.experts import make_expert

env = GeniacEnv("table", cameras=None)
obs, info = env.reset(seed=0)
expert = make_expert(env)
expert.reset()
while not expert.done:
    obs, reward, terminated, truncated, info = env.step(expert.act(obs))
print(info["score"])
```

### 実行速度（Mac（Apple M5）の例、1プロセス）

| | テーブル | 円形ベルト |
|---|---|---|
| カメラ画像5枚と深度画像を描画 | 10.7ステップ/秒（実時間の0.36倍） | 10.7ステップ/秒（0.36倍） |
| カメラ画像なし | 945ステップ/秒（約32倍） | 927ステップ/秒（約31倍） |

## 提出とルール

提出とルールの全体は「参加者向け資料」の「提出」「レギュレーション」に記載している。

### 提出の手順

提出は`geniac-submit`で行う。ポリシーが評価時に必要とするもの（コード、重み、依存パッケージの指定）を1つのディレクトリにまとめる。

```
my_submission/
  submission.toml    policy = "my_package.policy:MyPolicy"   （引数なしで作るポリシーのクラス）
  pyproject.toml     依存パッケージ
  uv.lock            依存パッケージの正確なバージョン（ディレクトリで`uv lock`を実行して作る）
  ...                コードと重み
```

```bash
uv run geniac-submit ./my_submission --check                    # 検査とまとめだけを行い、アップロードしない
uv run geniac-submit ./my_submission --label "act, 40k steps"   # アップロードする（ラベルはチームの提出一覧に表示するメモ）
```

- 評価では、依存パッケージを`uv sync --frozen`（Python 3.12）でインストールし、`submission.toml`の`policy`のクラスを引数なしで作る（[ポリシーのクラスの書き方](#手元での評価)）。
- 重みのファイル（事前学習モデルの重みを含む）はすべてディレクトリに入れ、コードからの相対パスで読み込む（評価時はネットワークに接続できない）。
- `.venv`、`.git`、`__pycache__`、`wandb`などはまとめに含めない。シンボリックリンクは使えない。上限は20GB。
- アップロードには、ダッシュボードの提出ページに表示されるトークンとAPIのアドレスを使う（`--token`と`--api`、または環境変数`GENIAC_TOKEN`と`GENIAC_API`）。中断したアップロードは、同じコマンドを再び実行すると続きから再開する。
- 提出の前に、`submission.toml`の`policy`と同じ指定で、手元で確かめる。ポリシーはこのリポジトリの環境で動くため、追加の依存パッケージは先に`uv pip install`で入れる（[手元での評価](#手元での評価)）。

  ```bash
  PYTHONPATH=./my_submission uv run geniac-eval --policy my_package.policy:MyPolicy --task table --episodes 2 --isolated
  ```

## スケジュール

「参加者向け資料」の「スケジュールとサポート」。

## v1.0.0からの変更

- 設置の点（40点）：マグカップがコースターの上にある（コースターに触れ、テーブルなどほかの物に触れていない。ロボットやほかのマグカップに触れているのはかまわない）なら20点。さらに、マグカップの底の中心とコースターの中心の距離で最大20点（1cm以内で20点、10cmで0点）。片側がテーブルに着いている、パレットに触れているときは距離の分だけ。v1.0.0は1cm以内で満点、6cmで0点
- 設置は最後のステップの状態だけで判定する（v1.0.0は1秒続くことが必要）。所要時間は、最後に設置の条件を満たし始めた時刻
- 手を離した：グリッパの2本の指でつかんでいなければよい。開いたグリッパが残っていても、ロボットが軽く触れていてもよい（v1.0.0はロボットが触れておらず、指先が3cm以上離れていることが必要）
- 倒れたマグカップ（45°以上傾いている）は設置にならない
- 持ち上げ：マグカップの最も低い点が3cm以上の高さに1秒（v1.0.0は底の中心が5cm以上）。横倒しや逆さまでテーブルに置かれたマグカップは持ち上げにならない
- ポリシーのエラーや推論時間の超過では、エピソードがその時点で終わり、そこまでの状態で採点する（v1.0.0は0点）
- シミュレーション、配置、観測は変わらない

## v0.1からの変更

詳細は[CHANGELOG.md](CHANGELOG.md)。

- 設置の点：コースターの上で20点、底の中心の距離で20点（1cm以内で満点、10cmで0点）（v0.1は2cmと10cmの距離だけ）。最後のステップの状態で判定し、倒れたマグカップは設置にならない
- 持ち上げ：マグカップの最も低い点が3cm以上の高さに1秒（v0.1は底の中心が5cm以上）
- ポリシーのエラーでは、エピソードがその時点で終わり、そこまでの状態で採点する（v0.1は0点）
- マグカップ2個・3個のシーン（`--mugs`）と、マグカップのモデル6種類（`--mug-model`）
- 推論時間の上限：エピソード30秒あたり60秒
- 円形ベルト：速さの設定（`--belt-speed`、`--belt-profile`）と、コースターの位置をベルトの内側でランダムに決める配置
- 見た目：既定ではマグカップの色だけを変える（`appearance="all"`でv0.1の既定と同じ）
- 提出ツール`geniac-submit`と、ポリシーを別のプロセスで動かす`geniac-eval --isolated`
- 練習用シードの追加（マグカップの数とモデルごと）。v0.1の練習用シードの配置は、円形ベルトのコースターの位置のほかは変わらない

## 既知の問題

- データ作成スクリプトは、円形ベルトの練習用シード100件のうち、標準のマグカップで78件、ティーカップで57件を、つかめる向きやコースターに置ける向きが無いため`skipped`とする。速さが変わるベルトでは動かない（[ベルトの速さ](docs/task_spec.md#ベルトの速さ円形ベルト)）。
- 円形ベルトでは、`frame_handle_mug`と`soup_mug`の取っ手が内側を向いていると、開始姿勢の指に触れる（[マグカップのモデル](docs/task_spec.md#マグカップのモデル)）。
- データ作成スクリプトは、マグカップをコースターの中心から1cmを少し超えた位置に置くことがある。その場合は設置の点が満点にならず、成功に数えない。
- 円形ベルトでは、マグカップがロボットに最も近い位置（手前）を通るとき、どのカメラにも映らない。開始姿勢では、頭部カメラの視野の一部が腕で隠れる。
- GPUの無いLinuxでは描画がソフトウェア処理になり、非常に遅い（4CPUの環境で、評価の1エピソードに約16分、1エピソードの記録に約9分）。
- macOSでは、LeRobotの読み込み時に`objc[...]: Class AVFFrameReceiver is implemented in both ...`という警告が出る（OpenCVとPyAVが同じライブラリを含むため）。動作には影響しない。

## 不具合の報告と質問

- 環境・ツールの不具合と使い方の質問は、GitHubの[Issues](https://github.com/APTO-Inc/apto-geniac-prize-2026-physical-ai-challenge/issues)で報告する。
- ルールや手法の可否についての質問は、運営に問い合わせる。
- 不具合を報告する場合は、次の情報を添える。
  - OSとPC（例：macOS 15、M2）
  - 実行したコマンドとエラーの全文
  - `uv run python -c "import geniac_sim, mujoco; print(geniac_sim.__version__, mujoco.__version__)"`の出力
  - 不具合が再現するシード（`--seed`や`--seed-start`の値）

## ライセンス

- このリポジトリのコードと、マグカップ・コースターのモデルはApache License 2.0（[LICENSE](LICENSE)、[NOTICE](NOTICE)）。
- ロボットと作業セルのモデルは、Enactic社が公開する[openarm_mujoco](https://github.com/enactic/openarm_mujoco) 3.1.0（PyPIの`openarm-mujoco`、Apache License 2.0）を、バージョンを固定した依存パッケージとして使う（このリポジトリには含めず、ファイルも改変しない）。
- シミュレータは[MuJoCo](https://github.com/google-deepmind/mujoco) 4.1.0（Apache License 2.0）、データ形式は[LeRobot](https://github.com/huggingface/lerobot) 0.7.1（Apache License 2.0）を使う。
