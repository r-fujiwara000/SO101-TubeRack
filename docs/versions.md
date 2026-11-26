# 公開版の出どころと、実験時の版との違い

このリポジトリは、開発中のリポジトリ（非公開）から、2026-11-17 に公開用に取り出して整理したもの。
開発の履歴（2026-09-27〜11-12 の 282 コミット）は、このリポジトリには入っていない。

---

## どの版を取り出したか

開発中のリポジトリの、2026-11-16 夜の作業ツリー（ブランチ `integral-gain` の `d04b5d4` に、記録の仕組みと固定した開始の姿勢の変更を足した状態）。
これは run 233538（2026-11-16 23:35）で Raspberry Pi の上で動いた版で、その回の記録（`meta.json` の `code_revision`）に残した SHA-256 と、取り出したファイルが一致する。

| ファイル | 実験時の SHA-256（先頭16桁） | 公開版 |
|---|---|---|
| `pick_tube.py` | `7053c638c0688918` | docstring とコメントだけ直した（下の表） |
| `pick_place_run.py` | `06b8131451c5101b` | docstring とコメントだけ直した（下の表） |
| `arm.py` | `9b3208099e1513e3` | docstring だけ直した |
| `safe_move.py` | `aef4a77dd7a02318` | docstring とコメントだけ直した（下の表） |
| `repeatability.py` | `7aded10e7d20a434` | 同じ |
| `trajectory.py` | `7f486c7ddbf37252` | 同じ |
| `leave_rack.py` | `d130d09fd1bf6962` | コメントだけ直した（下の表） |
| `upright_look.py` | `435050c8dcefba42` | 同じ |
| `hole_map.py` | `b41a9f636b04f62d` | 同じ |
| `camera_align.py` | `4ee7860583dbf363` | 同じ |
| `camera_lock.py` | `7bcdf8728757157d` | 同じ |
| `camera_record.py` | `8efb83173183c727` | docstring だけ直した（下の表） |
| `episode_log.py` | `250097062e77983d` | docstring とコメントだけ直した（下の表） |

それより前の自動の回（11-12 と 11-15。[trials.md](trials.md) の表）は、この版より前のコードで動いた。
放す深さ・差し込みの速さ・戻り方は、[trials.md](trials.md) に書いたとおり回の間で変わっている。

開発中のリポジトリでは、このあと（2026-11-17）、検査のモデルに爪の開きを入れる、最初の姿勢へ行く経路の検査にラックを入れる、などの変更をパソコンの上で作った。
実機ではまだ動かしていないので、公開版には入れていない。

---

## 公開用に変えた所

動きを決めるコード（経路、補正、検査）は変えていない。

| ファイル | 変えた所 | 理由 |
|---|---|---|
| `scripts/pick_tube.py` | 先頭の docstring の1行目を、今の主な使い方（ラックに立てる）に直し、`--seat` の使い方の例を足した | 最初に作った「持ち上げて元の場所に戻す」の説明のままだった |
| `scripts/pick_place_run.py` | 先頭の docstring の1行目 | 「物は使わず、動作の形だけを確かめる」の説明のままだった |
| `scripts/arm.py` | 先頭の docstring の1行目 | 最初の課題（ウェルプレート）の説明のままだった。プレートの形はモデルに残っているが、当たり判定はしない |
| `scripts/plot_summary.py` | 図に使う記録を `pick_place_e60_smooth_*` に限った。図の言葉を日本語にし、今の流れで使っていない足し込みの2段階を図から外した（表には出す） | 前の書き方（`pick_place_e60*_smooth_*`）では、あとで足した `pick_place_e60b_*`（途中で止めた13回）も入り、図と README の「各10回」と合わなくなっていた。図は README の言葉と、今の流れで使っている補正に合わせた。表に出す数字は変わらない |
| `scripts/fetch_model.sh` | 取得元を、SO-ARM100 のコミット `aec17bb` に固定した。取得に失敗したら止まるようにした（`curl --fail`） | `main` を取っていた。手元のモデル（XML とメッシュ13個）が、このコミットのものと git のハッシュで一致することを確かめた |
| `scripts/jog_offsets.py` | 新しく入れた | ずれを説明するモデルの比較（2026-11-12）は、開発中のリポジトリの外にあった。写真のフォルダと図の出力先を引数にし、図の日本語のフォントは環境にあるものから選ぶようにした。写真がなければ数字だけを出し、図と出力先のフォルダは作らない。出る数字は元の解析と同じ（表示の「二乗平均」を「RMS」に、図の見出し・凡例・目盛りの言葉を README に合わせて変えた。「jog で教えた」「予測」「棚」を「教示点」「カメラで読んだ穴の中心」「ラック」に） |
| `scripts/hole_map_loo.py` | 新しく作った | 実行時に使う補間（`hole_map.py`）を、教えた点で1点ずつ抜いて当てる。README の補間の数字の出どころ |
| `scripts/make_readme_gif.py` | 新しく作った | README の動画を、記録した画像から作る |
| `scripts/make_readme_stills.py` | 新しく作った | README の静止画（`assets/images/steps/`）を、GIF と同じ記録から、同じ切り出しで作る |
| `scripts/make_readme_detection.py` | 新しく作った | README の検出の図（`assets/images/detection.jpg`）を、GIF と同じ記録の1コマに `pick_tube.py` と同じ検出（`find_tubes`、`locate_rack_fit`）をかけ直して作る |
| `tests/test_leave_rack.py`、`test_pick_place.py`、`test_pick_tube.py`、`test_record.py` | テストを1つずつ、計4つ外した | 上に書いた、実機でまだ動かしていない変更のためのテストで、この版のコードには対応する機能がない |
| `pyproject.toml`、`uv.lock` | プロジェクトの名前と説明 | 公開用の名前と説明にした。`uv.lock` は名前の1行だけ変わる |
| `.python-version` | 新しく足した（3.12） | CI と手元で、動作を確かめた Python の版を使う |
| `.gitattributes` | 新しく足した（`* -text`） | git に保存するときと取り出すときに、ファイルの改行を変えないため |
| `scripts/safe_move.py` | 先頭の docstring の1行目と、使い方の説明 | コマンドとして使うときの制限（指定する関節は1回に1つ）を書いた。複数を指定すると、検査する経路と、実行する経路（1関節ずつ順に動く）が違う。コードは変えていない |
| `scripts/camera_record.py`、`scripts/episode_log.py` | 先頭の docstring の、行を折り返す位置 | 文の途中で行が切れていた |
| `scripts/` の12本（`calib_held.py`、`camera_arm_fit.py`、`episode_log.py`、`jog.py`、`leave_rack.py`、`pick_place_run.py`、`pick_tube.py`、`placement_check.py`、`probe_rack.py`、`rack_pitch.py`、`safe_move.py`、`teach_holes.py`）、`tests/test_record.py`、`data/raw/start_pose_20261116.json`、`data/raw/jog_tube_20261030_labels.csv` | コメント・docstring と、説明文（JSON の `how`、`tolerance_note`、CSV の `note`）の言い回し。コードと数値は変えていない | 作業上の覚え書き（このリポジトリにないものの呼び名や場所など）を除いた |

`data/raw/` と `tests/data/` は、取り出したときのまま（上の表の `start_pose_20261116.json` の説明文と、`jog_tube_20261030_labels.csv` の注記を除く）。

---

## コメントに残っている参照

スクリプトのコメントとヘルプには、開発中のリポジトリにある作業記録（`docs/decisions.md`、`docs/estimates.md`、`docs/success_criteria.md`）や、
作業の取り決めへの参照が残っている。どれもこのリポジトリには入れていない。
評価の基準（`success_criteria.md`）の要点は、[trials.md](trials.md) の「決めていた評価」に書いた。
実験時のファイルとの違いを小さくするため、コメントは、上の表に書いた所を除いて直していない。

---

## 入れていないもの

- 開発の履歴（コミット）と、開発中に書いた作業記録（決めたことの記録、測る前の見積もり、評価の基準）。
- 模倣学習の学習側のコード（PC。別の作業場所にある）と、記録した回の生データ（画像を含む）。
- 撮った写真（部屋が写るため）。
- 取得して使う SO-101 のモデル（`scripts/fetch_model.sh` で取得する）と、Feetech の SDK。
