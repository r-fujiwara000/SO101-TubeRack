"""真上のカメラで皿の上のチューブを見つけてつかみ、ラックの穴に立てる（--rack）。
皿の上で持ち上げて元の場所に戻す・皿の外へ出すなど、それまでに作った動きもここにある。

PC からでも動くが、Pi の上でコマンド 1 つで動くことを目標にしている（ほかの計算機に頼らない）。

    python scripts/pick_tube.py            見つけて、計画を表示するだけ（腕は動かない）
    python scripts/pick_tube.py --run      実際に動かす
    python scripts/pick_tube.py --out      元の場所に戻さず、皿の右の外へ運んで放す。皿が空になるまで繰り返す
                                           （--run を付けなければ、1 本目の計画だけ）
    python scripts/pick_tube.py --back     皿の右の外のチューブを、皿の上のでたらめな所へ運び、上から落とす
    python scripts/pick_tube.py --cycles 3 --run    「全部外へ出す → 全部落として戻す」を 3 回繰り返す
    python scripts/pick_tube.py --stand    皿の右の外の 1 本をつかみ、縦に起こして持ち、元の所に寝かせる
    python scripts/pick_tube.py --rack --once --teach --hole 12 --run
                                           1 本を持って 12 番の穴の手前で止まり、人が腕を手で動かして、
                                           チューブを穴に底まで入れて教える（scripts/teach_holes.py --tube）
    python scripts/pick_tube.py --rack --once --drop --hole 12 --run
                                           同じく止まり、人が穴の真上に合わせて止めると、爪を一気に開いて落とす
    python scripts/pick_tube.py --rack --once --mapped --seat --hole 10 --run
                                           教えた点から当てた狙い（scripts/hole_map.py）で 10 番の穴へ運び、
                                           止まらずに差し込んで、底の手前で放す
    python scripts/pick_tube.py --rack --once --jog --hole 12 --run
                                           同じく止まり、そこから爪の向きを保ったまま、キーで少しずつ動かす
                                           （scripts/jog.py。キーを読むので、自分の端末で ssh -t して動かす）

--back で落とす場所と向きは、乱数で決める。つかみやすいかどうかは見ない（腕がそっと置いた配置は、その腕に
とってつかみやすい配置に偏るため）。運ぶ高さ（先端 60 mm）からそのまま放すので、チューブは落ちて転がる。
見るたびに、撮った写真を ~/so101-looks/日付/ に残す（部屋が写るので、リポジトリの外）。

流れ
1. 腕を待機の場所へ動かす（皿を隠さない所。そこで爪を開く）。棚へ運ぶとき（--rack）に動かすなら、そこで
   部屋の明るさと腕のシールを確かめたあと、真上に立てて撮って戻り（scripts/upright_look.py）、その写真で
   2 と、棚が動いていないかの確認を行う（待機の場所では、腕が棚の手前の角を隠す）。
2. カメラの画像から、青い蓋を 1 つずつ見つけ、そこから伸びる胴の左右の縁に直線を当てはめて、チューブの中心と
   向きを求める。
3. 画素を腕の座標に直す。
4. モデルで、爪の軸がチューブと平行になる手首のひねりと、先端を下ろす位置を決める。
   ひねりは、実際に先端を下ろす位置（チューブの軸から横へずれている）で合わせ直す。
5. 旋回軸からの距離で、工具の傾きとつかむ高さを決める。
6. 経路の作成・検査・実行は scripts/pick_place_run.py に任せる。
7. 閉じたときと、持ち上げて止まったあとのグリッパの位置から、つかめたかを判定する。
8. 元の場所に戻したときは、もう一度見て、つかむ前からチューブがどれだけ動いたかを記録する。

カメラと腕の位置関係は、scripts/camera_align.py が腕に貼ったシールを写して求めた結果を使う。
動かす前に、待機の姿勢でシールが見込みの位置に写っているかを見て、ずれていたら止まる（カメラが動いた）。

まだ仮の所（2026-10-12）
- つかむ高さ（GRASP_HEIGHT）は、3 か所で試した結果をつないだだけ。
  腕に近い所ほど、計算より実際の先端が高かった。
- 蓋の色の境目（CAP）は、黒い皿と今の照明に合わせた値。胴は縁（明るさの変わり目）で拾うので、明るさの
  決め打ちはない。
- 検出は、蓋が見えていることが前提。蓋が腕や別のチューブに隠れると見つからない。胴の縁が真っすぐに並んで
  見えないチューブ（一部が隠れている、など）は、向きを決めずに止まる。蓋同士が重なる場合は試していない。
- 胴の向きの正しさは、正解の分かる置き方ではまだ測っていない（2026-10-30。動かさずに撮った同じチューブの
  向きの揺れは、保存した写真で最大 0.3°）。片側の縁だけで決めるときは、胴の幅 28 mm を決め打ちにしている。
- 2 本以上あるときは、手間の少ない 1 本を選ぶ。ほかのチューブの上を通る経路は避けない。
  --out のときは、運ぶ高さを上げて、寝ているチューブの上を越える（余裕は計算で 6 mm ほど）。
- --out の放す場所（皿の壁、机の端）は、2026-10-12 の配置を画像から読んだ値。配置を変えたら読み直す。
  向きをそろえて手前から並べるので、今の配置で置けるのは 3 本ほど。
  放したあとのチューブの位置は見込みで、カメラでは確かめていない（待機の姿勢では、腕が一部を隠す）。
- --back で落とすのは、工具を真下に向けたまま届く範囲（旋回軸から 215 mm まで）だけ。皿の遠い側は入らない。
  落ちたチューブが立ったり、皿の外へ転がり出たりした場合の扱いは入っていない（見えなければ、数が合わずに止まる）。

    前提：腕は、チューブの真上や、すぐ横から始めない（待機へ行く最初の動きには、重力の補正が入らない）。
"""

from __future__ import annotations

import argparse
import atexit
import csv
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_align  # noqa: E402
import camera_calib  # noqa: E402
import camera_lock  # noqa: E402
import rack_pitch  # noqa: E402
from camera_align import capture  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ON_PI = (Path.home() / "trajectory.py").exists()  # サーボを動かすスクリプトは、Pi のホームにだけ置いてある

# カメラと腕の位置関係。scripts/camera_align.py が求めた、いちばん新しい結果を使う（最初に使うときに読む）
CAMERA: dict | None = None
AXIS_HEIGHT_MM = 18.0  # 皿の底に寝たチューブの軸の、机からの高さ（皿の底を机から 3 mm として）
DRIFT_LIMIT_MM = 8.0  # 待機の姿勢で、腕のシールが見込みからこれ以上ずれて写ったら、カメラが動いたとみなす

# 色の境目（OpenCV の HSV。色相 0〜179）
# 青い蓋。しきい値は、保存してある写真 56 枚と、同じ場面を 12 枚ずつ撮った 3 組（カメラ自動、固定 2 通り）で
# 振って決めた。全部が通ったのは、彩度 150・明るさ 100〜130 の範囲だけで、その真ん中にしてある。
# 彩度は 135 でも 165 でも読めない写真が出る。黒い皿が青く写るので（彩度 100〜150）、余裕は小さい。
# 色相の下限は、蓋の一部が 97 に写って欠けた写真があったので 94
CAP = {"h": (94, 125), "s": (150, 255), "v": (115, 255)}
# 蓋には、軸に沿った光の帯（白く飛ぶ）が映り、そこで蓋の色の領域が 2 つに割れることがある。
# これより細いすき間は埋める [画素]。割れると、蓋の中心が 6 mm ずれるか、見失っていた
CAP_CLOSE_PX = 7
CAP_AREA_MM2 = (250.0, 1100.0)  # 上から見た蓋の面積（約 35 × 15 mm）
# 蓋 1 つぶんの面積と直径の目安。蓋同士がくっついて写ったとき、いくつ分かを数えるのに使う
CAP_NOMINAL_MM2, CAP_WIDTH_MM = 560.0, 35.0
# 蓋の長い向きが幅の 1.65 倍、または面積が 1.75 倍を超えたら、蓋がいくつかつながって写っている。
# 面積が 4.3 倍（蓋 3 つ分）を超えたら、いくつあるかを見積もらない
MERGED_CAP = (1.65, 1.75, 4.3)
# つながった蓋を分けるときに試す明るさ。蓋そのものは 215 以上、間の皿への映り込みは 95〜140 だった
CAP_SPLIT_V = (140, 170)
# 蓋の形の詰まり具合（青の面積 ÷ それを囲む凸の形の面積）。蓋は 0.73〜0.99、はさみの持ち手の輪は 0.50 だった。
# これより低い青は蓋とみなさず、位置の分からない物として数える（腕に一部が隠れた蓋も、ここに入りうる）
CAP_SOLIDITY = 0.65
# 胴の軸は、胴の左右の縁（皿との明るさの変わり目）に直線を当てはめて決める（工業用の画像処理のキャリパーと
# 同じ作り。棚の穴の縁に円を当てはめるのと同じ考え方）。蓋の中心から軸に沿って EDGE_ALONG_MM の所ごとに、
# 軸を横切る線の上の明るさを読み、軸から ±BODY_RADIUS_MM の前後 EDGE_WINDOW_MM の中で、明るさのいちばん急に
# 変わる所を縁とする。変わり方の強さは、その線の上の雑音の何倍かで測るので、明るさの決め打ちは要らない。
# 2026-10-30 に保存してあった 101 枚で調べると、胴の縁は、正しく見つかったチューブのどれでも、
# 雑音の 7 倍以上あった
BODY_RADIUS_MM, EDGE_WINDOW_MM = 14.0, 4.0  # 上から見た胴の半分の幅と、縁を探す幅（前後）
# 線を引く所（蓋の中心から軸に沿って）と、線の上で明るさを読む所（軸から横へ）[mm]
EDGE_ALONG_MM, EDGE_ACROSS_MM = np.arange(20.0, 75.1, 5.0), np.arange(-30.0, 30.01, 0.25)
EDGE_SNR = 5.0  # 縁とみなす変わり方の強さ（雑音の何倍か）
EDGE_SEARCH_DEG = 2.0  # 胴の向きを探す刻み（一周を総当たりする）
# 片側の縁の点に直線を当てはめたとき、真っすぐとみなす残差 [mm] と、要る点の数（線 12 本のうち）
SIDE_RMS_MM, SIDE_POINTS = 0.8, 7
# 両側の縁を使う条件：2 本の直線の平行からのずれ [度] と、それぞれから出した軸の食い違い [mm]。
# 満たさなければ、真っすぐなほうの片側だけで軸を出す（隣に触れたチューブや爪の部品で、片側の縁が崩れるとき）
PARALLEL_DEG, SIDES_AGREE_MM = 1.5, 3.0
AXIS_OFF_CAP_MM = 8.0  # 当てはめた軸が蓋の中心からこれ以上離れていたら、その蓋のチューブとはみなさない
# 胴の中（軸から 9 mm 以内）が、暗いほうの外側（16〜24 mm）より、これだけ明るいこと（HSV の V）
BODY_CONTRAST = 40.0
CAP_TO_CENTRE_MM = 47.0  # 蓋の中心から、つかむ中心までの距離（軸に沿って）
TRAY_HUE = (85, 130)  # 黒い皿は、このカメラでは青みのある暗い色に写る。木の机は色相 15 前後なので分けられる

# 先端を、チューブの軸から固定の爪の側へずらす量。閉じるとき、動く爪がチューブを固定の爪まで押す
OFFSET_MM = 28.0
# 待機の場所（旋回軸から前、左）[mm]。皿の右の外。2026-11-04 に棚を置き直してから、(115, -80) では
# 手首のひねり 0° で、動く爪が棚の板の角まで 7.8 mm に寄り、真上に立てて撮る往復の帰りが、止まる位置の
# ばらつきしだいで検査（10 mm 以上）に通らなかった（2026-11-09、旋回が 2468 なら通り、2476 なら止まった）。
# 前へ 15 mm、左へ 12 mm ずらして 13.8 mm。左へずらすだけでは、腕を深く折りたたみ、手首のひねりによっては
# 手首の上下が可動範囲の端に寄る（どのひねりでも端から 150 カウント、をここで満たす）
STANDBY = (130.0, -68.0)
# 待機の高さは、高くしすぎると手首の上下が可動範囲の端に寄る（旋回軸に近く、高い所ほど手首を深く曲げる）
STANDBY_HEIGHT, CLEAR_HEIGHT = 70.0, 50.0
# 工具を真下に向けたままでは、遠くまで届かない。旋回軸からの距離ごとに、先端が高さ 19 mm と 50 mm の両方に
# 届くのに要る最小の傾き[度]（実機の可動範囲でのシミュレーション）。これに TILT_MARGIN を足して使う
NEEDED_TILT = ((230, 0), (260, 5), (280, 10), (300, 20), (340, 28), (360, 36), (380, 43))
TILT_MARGIN = 5.0
# つかむときの先端の高さ[mm]（机から）。距離ごとに、実際につかめた値（2026-10-12）。間は直線でつなぐ。
# 腕のモデルの高さのずれを、場所ごとに実測で埋めた仮の表。表の外（140 mm より近い、252 mm より遠い）は
# 確かめていないので、そこでつかむときは、計画の表示と記録の表（outside）にそう残す
GRASP_HEIGHT = ((140, 13.0), (204, 20.0), (252, 18.0))
# 確かめた範囲の外とみなす前の余裕（カメラと腕の合わせの範囲と比べるとき）
FIT_MARGIN = {"radius_mm": 5.0, "height_mm": 5.0, "bearing_deg": 3.0}
FIT_NAMES = {"radius_mm": "旋回軸からの距離", "height_mm": "高さ", "bearing_deg": "向き"}
GRIP_CLOSE = 2020  # 閉じるときの指令。何もないと 2023 で止まる
# 閉じ方は 2 段（pick_place_run.py --close-near / --close-rate）。動く爪がチューブに触れてから固定の爪まで
# 押す間（おおよそ 2285 → 2135）を、手前の 2350 から毎秒 150 カウントでゆっくり閉じる。
# 3 倍の速さで一度に閉じると（0.7 秒）、チューブが爪の中で回って傾いた（2026-10-15 の観察）
GRIP_NEAR, GRIP_CLOSE_RATE = 2350, 150
LIFT_HOLD_S = 0.5  # 持ち上げたあとに止まって、グリッパの位置を読む時間[秒]（つかめたかの判定に使う）
# 爪がほかのチューブに当たらないかを見るための寸法[mm]
TUBE_LENGTH_MM, TUBE_RADIUS_MM = 117.0, 17.5  # 太さは、蓋の所（直径 35）で見る
SWEEP_MM = 75.0  # 動く爪が、閉じながら掃いてくる幅（チューブの軸から）
JAW_HALF_WIDTH_MM, JAW_CLEAR_MM = 12.0, 4.0
PUSH_MM = 14.0  # 閉じるとき、チューブが固定の爪のほうへ押される量（測った 10〜12 mm に少し足した）
# 割って入る持ち方：隣の軸までの距離がこの範囲で、向きがほぼ平行（cos がこれ以上）のとき。
# 上の端は、ふつうにつかめる間隔（軸の間が 58 mm 以上）のすぐ下まで。46 にしていたら、46〜58 mm のときに
# どの持ち方も候補に出なかった（2026-10-13、48 mm で止まった）
WEDGE_GAP_MM, WEDGE_PARALLEL = (26.0, 58.0), 0.9
# 押す動き（--push）。指（閉じた爪の先）を下ろす所はチューブの軸からこの距離。位置の読み違いの分だけ離す
PUSH_START_MM, PUSH_FINGER_MM = 38.0, 14.0  # 指の太さの半分に余裕を足したもの
PUSH_CONTACT_MM = 22.0  # 指の中心がここまで軸に近づくと、チューブに触れる（半径 15 ＋指の半分）
# 皿の外へ出すとき（--out）。腕の右、皿の壁の外の机の上に寝かせる。
# 位置は 2026-10-12 の配置を、カメラの画像から読んだ仮の値（左を正とした座標）
TRAY_RIGHT_MM, TABLE_RIGHT_MM = -65.0, -290.0  # 皿の右の壁と、机の右の端
# 置くチューブの向き（蓋の向き。前から左へ測る）。机の端と直角にそろえて、手前から奥へ平行に並べる。
# 運びながら手首をひねって、この向き（か、その逆向き）にする
OUT_YAW_DEG = 90.0
# 置くチューブの中心を探す範囲（前）と、放すときの先端の、旋回軸からの距離の範囲。その中で、工具を真下に
# 向けたまま運ぶ高さまで上がるかは、モデルで 1 か所ずつ確かめる
OUT_FORWARD_MM, OUT_REACH_MM = (20.0, 200.0), (110.0, 230.0)
# 運ぶ高さ。持ったチューブの蓋の下（先端より約 16 mm 下）が、皿に寝ているチューブの蓋の上（38 mm）を越える
OUT_CLEAR_MM = 60.0
# 皿の壁を越える前に通る点（前、左、高さ）
OUT_VIA = (170.0, -60.0, 70.0)
# 縦に起こして持つ試し（--stand）。起こす所（前、左）、そこで順に止まる先端の高さ（起こす→下げる→上げる）、
# 各高さで止まる秒数。工具を外へ水平に向けられるのは、旋回軸から 26 cm ほど先から（モデルで、距離 260 mm なら
# 先端 80〜200 mm を上下できる）。真ん中を持ったチューブの下端は、先端より 63 mm 下
# 高い所で起こしてから下げる：起こす間は、チューブの端が計画より 2 cm ほど下がることがあった（腕の遅れ）
STAND_SPOT, STAND_HEIGHTS, STAND_HOLD_S = (200.0, -170.0), (140.0, 90.0, 120.0), 0.5
# 縦に起こす区間の速さの上限（--tilt-speed）と、動いている最中の関節の位置を記録するか（--log-motion）。
# 3 倍で起こすと、チューブのいちばん低い所は計画より最大 15 mm 下がった（2026-10-13、関節の位置の記録から。
# 手首の上下が 79 カウント、肩が 35 カウント遅れた）。先端 140 mm で起こせば、それでも机から 58 mm あった
TILT_SPEED, LOG_MOTION = 3.0, False
# 棚（50 mL 用、25 穴）。定規で測った値（2026-10-14）：上の板の上面 55 mm、手で立てたチューブの蓋の上 121 mm
# （先は机から約 4 mm）。穴は 5 列の千鳥：列の中は RACK_PITCH_MM おき、列どうしは RACK_COLUMN_MM、1 つおきの
# 列が半ピッチずれる。2 つの間隔は、格子で合わせたカメラで、上の板の縁に円を当てはめた 25 穴から解いた値
# （2026-10-26、data/raw/rack_20261026_2142.json）。定規では列の中の 4 つ分が 145 mm（間隔 36.25 mm）で、
# 0.8 % 食い違う（原因は分かっていない）。この 2 つは、番号を振るための型と、最初の大まかな当てはめにだけ使う
# （腕が狙う並びは、写真ごとに間隔も解き直す）。棚の位置と向きは、画像の穴から読んで保存する（--locate-rack）
RACK_TOP_MM, RACK_SEATED_TIP_MM = 55.0, 4.0
RACK_PITCH_MM, RACK_COLUMN_MM, RACK_GRID, RACK_HOLE_MM = 35.97, 31.94, 5, 29.0
# 放すやり方（docs/success_criteria.md）で、チューブの先を上の板の上面からこれだけ下ろしてから爪を開く[mm]。
# 円錐（先端 6.5 mm から 17 mm 上で胴の 28 mm になる。定規の値）が上の板の穴に入っていて、胴はまだ入らない
# 深さ。深いほど、放す前に円錐が穴の縁に当たらない横のずれが狭くなる（2 mm で 10 mm、5 mm で 8 mm、
# 10 mm で 5 mm）。浅すぎると、先が穴の縁に乗ったまま放すことになる
RACK_RELEASE_DEPTH_MM = 5.0
# カメラ側に許す、穴の位置の誤差[mm]。放すやり方で、先端を RACK_RELEASE_DEPTH_MM 下ろして放すとき、円錐が
# 上の板の縁に当たらない横のずれ（8 mm。上の板の穴 29〜30 mm と円錐の寸法から。定規の値）の 1/5（取り決めの
# 「カメラ系の誤差は、アームの誤差の 1/5〜1/10」の緩いほう）。穴の見つけ違いの検査（check_holes）と、棚が
# 動いていないかの検査（rack_still）に使う。2026-10-27 までは、胴と穴のすき間（片側 1 mm）の 1/5 の 0.2 mm
# だった（すき間にそろえて差し込むのをやめたので、決め直した。docs/decisions.md）
CAMERA_SHARE_MM = 1.6
# 机の目印 1 枚を、ほかの 3 枚で求め直したカメラで置いたときの、記録した位置からのずれの上限[mm]。目印が
# 動いた・はがれた・読み違えた、を見つけるためのもので、作業の許しからは決めない。2026-10-26 の写真 4 枚では、
# 普段でも 0.24〜0.40 mm（腕を動かした直後の 1 枚は 0.68 mm）あり、どの写真でも同じ目印が同じ向きにずれる
# （写真ごとのばらつきではなく、記録した目印と今の写り方との食い違い。原因は分かっていない）。普段のいちばん
# 大きい値（0.68 mm）より上で、CAMERA_SHARE_MM より下の 1 mm にする（狙いに効く前に、目印の崩れで止まる）
MARKER_AGREE_MM = 1.0
RACK_SATURATION = 200  # 棚の青とみなす彩度の下限（HSV の S）
# 穴の中心は、上の板の縁の点に円を当てはめて出す（2026-10-26）。Hough の中心は、穴の奥に写る下の板の穴や
# 机の境目にも票が入って 1〜4 画素ずれ、1 画素刻みでしか出なかった。Hough は、中心の見当と穴の番号付けにだけ
# 使う。縁は、見当の中心から放射状に引いた線の上で探す（工業用画像処理の Find Circle と同じ作り）
RIM_RAYS = 72  # 放射状に引く線の数（5° おき）
# 線の外の端と内の端（穴の半径の見込みに対する比）。見当が 4 画素ずれても、外の端は上の板の上に来る
RIM_OUT, RIM_IN = 1.19, 0.58
RIM_STEP = 0.25  # 線の上で明るさを読む間隔[画素]
# 線の出だし（上の板の上）の明るさに対する割合。これだけ暗くなったら穴の中に入ったとみなす（RIM_DROP）。
# 出だしが、ほかの線の出だし（多くは上の板）よりこれだけ暗ければ、隣の穴や写り込みから始まった線として捨てる
# （RIM_START）。割合にしてあるので、露出や照明の強さが変わって全体が明るく・暗く写っても、同じように働く。
# 値は 2026-10-26 の写真（上の板の緑が 160 前後）で使っていた差 30 と 15 を、割合に直したもの
RIM_DROP, RIM_START = 0.18, 0.09
RIM_MIN_POINTS = 12  # 円を当てはめるのに要る縁の点の数
# 棚へ持っていくチューブは、蓋の側へ RACK_SHIFT_MM ずらしてつかむ。真ん中だと、底まで下ろすと爪が板に当たる。
# 放すときに斜めだと、先が下の板の穴に入らず、傾いて立つ（目で見た観察）。底まで持ったまま下ろすやり方と、
# 円錐が上の板の穴に入った所で放すやり方（--release）がある
RACK_SHIFT_MM = 20.0
RACK_ABOVE_MM = 10.0  # 穴の真上で待つとき、チューブの先を上の板からこれだけ上げる
# 縦に起こす所（前、左）と、そのあと待つ所（穴から旋回軸の側へ RACK_APPROACH_MM。0 なので穴の真上）。
# どちらも先端 RACK_APPROACH_HEIGHT の高さ。起こしきってから棚の上へ入る（倒しかけのチューブの端は、
# 上の板より下がる）。縦に起こせるのは旋回軸から 26 cm ほど先なので、起こす所は皿の奥の右寄り
# （寝たチューブの上でも 7 cm 空く）。
# 2026-10-29 までは、穴の 40 mm 手前で待っていた（10-14 に、そこで持ったチューブの蓋をカメラで見て
# 直してから差し込むつもりで置いた。そのやり方は翌日やめた）。そこでは腕を深く折りたたむので、上腕が
# 縦から 32〜40° 後ろへ倒れ、背中が台の後ろの左の角のカメラの柱から 2〜11 mm まで寄った（モデル）。
# 真上で待てば 7〜13° で、柱から 45 mm 以上
RACK_TILT_POINT, RACK_APPROACH_MM, RACK_APPROACH_HEIGHT = (255.0, -60.0), 0.0, 160.0
RACK_OPEN = 2300  # 放すときのグリッパの生値（少しだけ開く。全開の 2700 だと、動く爪が隣の穴の上まで振れる）
RACK_AWAY_MM = 8.0  # 放したあと、上へ抜く前に、固定の爪をチューブから離す量（蓋は胴より片側 3 mm 太い）
RACK_INSERT_SPEED = 1.0  # 差し込む・離れる・抜く区間の速さの上限
# 棚の穴へ、止まらずに運んで底の手前で放す（--seat）。つかんだら真上へ SEAT_LIFT_MM（つかむ所では、工具を
# 真下に向けたまま上げられるのは先端 80 mm まで。それより上は手首の上下が安全範囲を超える。2026-11-12、
# 旋回軸から 200 mm の所、モデル）→ 関節をそのままつないで、起こしながら穴の真上 SEAT_ABOVE_MM へ（旋回だけ
# SEAT_PAN_DELAY 遅らせ、先に上がってから棚の側へ回る）→ 真下へ下ろし、チューブの先が上の板の
# SEAT_DEPTH_MM 下に来たら止まって読み（SEAT_HOLD_S）、放す。経由点では止まらず、SEAT_BLEND_S かけて次の
# 動きへ移る（pick_place_run.py の --flyby）。2026-11-12 の置き方 3 の 10 番の計画（モデル、送る点その
# ものの検査と同じ計算）で、運ぶ間の持ったチューブと棚の板の間は 42.7 mm、腕とカメラの柱は 37.1 mm。
# 今までの「起こす所」を通り、穴の真上を先端 160 mm で通る道は、18.1 mm と 24.4 mm。穴の真上を 160 mm に
# すると、起こしながら棚の上へ入る所で、持ったチューブが棚の板に 8〜20 mm まで寄る（置き方 1 の 5 穴、
# 旋回を遅らせても。tests/test_pick_place.py）。SEAT_DEPTH_MM：jog で底まで下ろして座った 7 回、チューブの
# 先は腕の計算で上の板の 47.0〜52.2 mm 下。その浅い側で放す（底に押し付けず、落ちても数 mm）
SEAT_LIFT_MM, SEAT_ABOVE_MM, SEAT_DEPTH_MM = 70.0, 220.0, 48.0
SEAT_PAN_DELAY, SEAT_BLEND_S, SEAT_HOLD_S = 0.35, 0.6, 0.3
# 差し込む区間：チューブの先が上の板から SEAT_SLOW_ABOVE_MM 上の所（運ぶ）から底の手前までを、毎秒
# 3 mm × SEAT_INSERT_SPEED / 0.06 秒 = 15 mm で下ろす。そこまでの真下へ下ろす区間は、全体の速さの
# SEAT_TRAVEL 倍（3 倍 × 0.5 で毎秒 75 mm）にして、減速を板の上で終える。2026-11-12、10 番で：板の
# 10 mm 上から毎秒 50 mm では、先が穴の縁に引っかかってから入った。板の 30 mm 上から毎秒 10 mm では、
# うまく入ったが、下ろす動きが遅く見えた（どちらも目で見た観察）。jog で横に直さずに下ろして座った 3 回は、
# 毎秒 5 mm 以下
SEAT_SLOW_ABOVE_MM, SEAT_INSERT_SPEED, SEAT_TRAVEL = 10.0, 0.3, 0.5
# --seat で、送る点そのものの検査で、腕を棚の板から離す距離[mm]。底の手前まで下ろすと、爪は板に近づく
# （10 番の計画で 8 mm）。jog で底まで下ろすときの決まり（jog.JAW_CLEAR_MM、爪の下の縁を板から 5 mm）と
# 同じ値にする
SEAT_BOARD_CLEAR_MM = 5.0
RACK_LEAN_DEG = 0.5  # rack_plan で直しても、持ったチューブが縦からこれ以上傾く穴は使わない（届く穴は 0°）
# 棚に立てるときの手首のひねり。棚へ運ぶときは、これになる持ち方だけを選ぶ。+90° と −90° では、持った
# チューブが工具の左右逆に来て、腕のずれの出方が変わるので、教えた正解を混ぜない（2026-11-09 に決めた）
RACK_STAND_ROLL_DEG = -90.0
RACK_NEIGHBOUR_MM = 45.0  # これより近い穴にチューブが立っていたら、その穴は使わない（隣の穴とは胴の間 7 mm）
# 触って差し込んだあと、立ったチューブの蓋の位置を真上から読み、カメラで読んだ穴の位置と比べる（目安）。
# 見込みからこれより大きくずれた円は、蓋ではないとみなす。（2026-10-14 に考えた「穴の手前で蓋を見て直す」
# やり方は、10-15 に「触って探す」やり方に替えたので、今は動いていない）
RACK_LOOK_MAX_MM = 25.0
RACK_MOVED_MM = 0.5  # 触る前と後で、棚の穴の位置がこれより動いていたら、差し込まずに止まる
# 持ち上げた所で見た、つかむ前からのチューブの向きの変わり（held_turn）は、記録するだけで、止める判定には
# 使わない。爪に一部隠れたチューブを、皿の上と同じ色の検出で、高さを決め打ちにして読んでおり、読みの正しさを
# 確かめていない。2026-10-22 に 2° の上限で止めていたら毎回 +3.6〜+6.9° で落ち、上限を緩めて通していた
# （10-13 の「戻したあとの向き」も毎回 +4° 前後で、本当に回っているのか、読みの片寄りかは分かっていない）
# 運ぶ途中で、持ったチューブと皿のほかのチューブの表面どうしを、これより近づけない。3 倍の速さで縦に起こすと、
# 持ったチューブの端は計画より最大 15 mm 下がった（2026-10-13）。それに 5 mm 足した
TRANSPORT_CLEAR_MM = 20.0
RACK_CAP_TOP_MM = RACK_SEATED_TIP_MM + TUBE_LENGTH_MM  # 差し込み終わったときの蓋の上の高さ（手で 121 mm）
# 棚の上を通る動き（scripts/upright_look.py の行き来）で、腕が離れていたい距離[mm]。相手は棚の板と、チューブを
# 立てた穴のチューブ。チューブは、放したあと落ちきらずに止まったときの高さ（放す深さから、チューブの長さだけ
# 上。167 mm）まであるとみなす。待機の場所は、モデルで棚の板から 19 mm なので、板は 10 mm にする
RACK_BOARD_CLEAR_MM, RACK_TUBE_CLEAR_MM = 10.0, 30.0
RACK_STUCK_TOP_MM = RACK_TOP_MM - RACK_RELEASE_DEPTH_MM + TUBE_LENGTH_MM
# 動き全体を速くする倍率（--speed）。1 は、なめらかさを合わせたときの速さ（指令の上限は毎秒 400 カウント）。
# 3 は、縦に起こす試しを 3 回動かして決めた速さ（2026-10-13）。
# 皿の上のごちゃごちゃからつかむ動きは、まだ 3 倍では試していない
SPEED = 3.0
# 外へ出す・皿へ戻すときの、物から離れた区間（待機との行き来、運ぶ途中）の速さの倍率。つかむ・放す前後は同じ。
# 1.5 倍で、関節の指令は毎秒 300 カウント（上限 400）、先端は毎秒 75 mm ほど
TRAVEL_SPEED = 1.5
# 先端が旋回軸の近く（低い所で 9〜11 cm）を通ると、手首の上下が可動範囲の端を超える（2026-10-13 に、皿の側の
# 待機の場所から外のチューブの上へまっすぐ動く経路で、流す前の検査に 2 回止められた）。
# 途中でこれより軸に近づく区間のある運び方は、選ばない
AXIS_CLEAR_MM = 135.0
# 置いたチューブ同士の軸の間隔と、皿の壁・机の端からチューブの軸までの空き
OUT_GAP_MM, OUT_EDGE_MM = 45.0, 25.0
HELD_OFFSET_MM = 18.0  # つかんだあとの、先端からチューブの軸までの距離（動く爪の側へ）
# 皿の上へ戻すとき（--back）。皿の底は机から TRAY_FLOOR_MM 高い（机の上のチューブは、その分だけ低くつかむ）
TRAY_FLOOR_MM = 3.0
# 外のチューブを見るときの待機の場所。皿の上（腕が外のチューブを隠さない）。旋回軸に近すぎると、手首の上下が
# 可動範囲の端に当たる（80, 80 では、手首のひねりによって 1 カウント外れて止まった）
STANDBY_BACK = (120.0, 120.0)
# 落とす場所（先端の位置）を乱数で決める範囲：前、左、旋回軸からの距離。皿の壁から 8 cm 以上内側で、
# 工具を真下に向けたまま運ぶ高さに届く所。2026-10-12 の配置での仮の値
DROP_FORWARD_MM, DROP_LEFT_MM, DROP_REACH_MM = (100.0, 230.0), (15.0, 200.0), (AXIS_CLEAR_MM, 215.0)
LOOKS = Path.home() / "so101-looks"  # 見るたびに撮った写真を残す所。部屋が写るので、リポジトリの外
CONTEXT = LOOKS / "rack_context.json"  # 棚の穴の手前まで運んだ所の計画（止まったら --resume で続ける）
# つかむときの手首のひねりを、直す前の決め方（先端がチューブの真上にあるとして決める）にする。
# 比べる用（--roll-at-centre）。実際の先端は軸から OFFSET_MM 横にあるので、その分だけ腕の旋回が変わり、
# 爪の向きがチューブから数度ずれる
ROLL_AT_CENTRE = False
ROLL_LIMIT_DEG = 160.0  # 手首のひねりの使える範囲（実機で測った範囲から、安全検査の余裕を引いたもの）
MAX_OUT = 6  # --out で、続けて出す本数の上限
# つかむ所。真ん中がだめなら、蓋の側へずらす（正が蓋の側）。先の側へはずらさない：
# 先を持つと、穴に差し込める長さが減り、重い蓋の側が垂れて持ち方が浅くなる
# （2026-10-12 に先の側へ 20 mm ずらしてつかんだら、持ち上げる間にグリッパが 15 カウント閉じた）
GRASP_SHIFTS_MM = (0.0, 10.0, 20.0, 30.0)
HOLDING_ABOVE = 2060  # これより開いて止まっていれば、何かをはさんでいる


@dataclass
class Tube:
    centre_px: tuple[float, float]  # つかむ中心（蓋から軸に沿って CAP_TO_CENTRE_MM）
    axis_px: tuple[float, float]  # 蓋の向きの単位ベクトル（画像の x, y）
    cap_px: tuple[float, float]  # 蓋の中心を、当てはめた軸の上へ寄せた所
    sides: int  # 軸を決めた胴の縁の数（2 = 左右とも。1 = 片側だけで、胴の幅を決め打ちにした）


def camera() -> dict:
    """カメラと腕の位置関係（scripts/camera_align.py の結果）。"""
    global CAMERA
    if CAMERA is None:
        CAMERA = camera_align.latest()
    return CAMERA


def _mask(hsv: np.ndarray, limits: dict) -> np.ndarray:
    low = np.array([limits["h"][0], limits["s"][0], limits["v"][0]])
    high = np.array([limits["h"][1], limits["s"][1], limits["v"][1]])
    return cv2.inRange(hsv, low, high)


def _caps(hsv: np.ndarray, px_per_mm: float, on_tray: bool, missed: list) -> list[np.ndarray]:
    """青い蓋の中心（画素）。蓋同士がつながって写った青は、蓋 1 つずつに分ける。

    蓋 1 つの大きさで、蓋の形でない青と、蓋が多すぎてつながった青は、missed に足す（見えているのに位置の
    分からない物）。on_tray のときは、まわりが皿の色の青だけを見る（皿の外の机にある物は数えない）。
    """
    kernel = np.ones((5, 5), np.uint8)
    # 皿の上の細かい点を消したあとで、蓋の中の細いすき間を埋める（順番を逆にすると、点同士がつながってしまう）
    cap = cv2.morphologyEx(_mask(hsv, CAP), cv2.MORPH_OPEN, kernel)
    cap = cv2.morphologyEx(cap, cv2.MORPH_CLOSE, np.ones((CAP_CLOSE_PX, CAP_CLOSE_PX), np.uint8))
    count, labels, stats, centres = cv2.connectedComponentsWithStats(cap)
    found = []
    for k in range(1, count):
        area = stats[k][4] / px_per_mm**2
        if area < CAP_AREA_MM2[0]:
            continue
        region = (labels == k).astype(np.uint8)
        if on_tray:
            wide = cv2.dilate(region, np.ones((31, 31), np.uint8)) > 0
            near = cv2.dilate(region, np.ones((9, 9), np.uint8)) > 0
            around = hsv[..., 0][wide & ~near]
            if len(around) == 0 or not TRAY_HUE[0] <= np.median(around) <= TRAY_HUE[1]:
                continue
        centre = (float(centres[k][0]), float(centres[k][1]))
        if area > MERGED_CAP[2] * CAP_NOMINAL_MM2:  # 蓋 3 つ分より大きい青。数を見積もれない
            missed.append(centre)
            continue
        ys, xs = np.nonzero(region)
        pixels = np.column_stack([xs, ys]).astype(np.float32)
        # 蓋が 1 つなら、長い向きは 35〜51 mm、面積は 500〜780 mm2 に写った。それより長いか大きければ、
        # 蓋がいくつか、つながって写っている
        _, vectors = np.linalg.eigh(np.cov((pixels - pixels.mean(axis=0)).T))
        long_mm = float(np.ptp((pixels - pixels.mean(axis=0)) @ vectors[:, 1])) / px_per_mm
        if long_mm <= MERGED_CAP[0] * CAP_WIDTH_MM and area <= MERGED_CAP[1] * CAP_NOMINAL_MM2:
            contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            hull = cv2.contourArea(cv2.convexHull(max(contours, key=cv2.contourArea)))
            if stats[k][4] / max(hull, 1.0) < CAP_SOLIDITY:
                missed.append(centre)
            else:
                found.append(np.array(centre))
            continue
        # 少し離れた蓋は、間の皿に映った暗い青でつながっているだけ。明るい所だけにすれば分かれる
        parts = []
        for brighter in CAP_SPLIT_V:
            bright = ((region > 0) & (hsv[..., 2] >= brighter)).astype(np.uint8)
            n, _, part_stats, part_centres = cv2.connectedComponentsWithStats(
                cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel))
            sizes = [part_stats[j][4] / px_per_mm**2 for j in range(n)]
            big = [j for j in range(1, n) if sizes[j] >= CAP_AREA_MM2[0]]
            if len(big) >= 2 and all(sizes[j] <= MERGED_CAP[1] * CAP_NOMINAL_MM2 for j in big):
                parts = [np.array(part_centres[j], np.float64) for j in big]
                break
        if not parts:
            # 蓋同士が触れている。かたまりを蓋の数に分けて、それぞれの中心を取る
            pieces = max(2, round(area / CAP_NOMINAL_MM2 / 1.3))
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
            _, _, split = cv2.kmeans(pixels, pieces, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
            parts = [np.asarray(part, np.float64) for part in split]
        found.extend(parts)
    return found


def _calipers(image: np.ndarray, cap: np.ndarray, angle: float, px_per_mm: float) -> np.ndarray:
    """蓋の中心 cap から angle [rad] の向きに軸を置き、軸を横切る線の上の値を読む（EDGE_ALONG_MM の所ごとに
    1 行、EDGE_ACROSS_MM の所ごとに 1 列）。"""
    along = np.array([math.cos(angle), math.sin(angle)])
    across = np.array([-along[1], along[0]])
    points = (cap + EDGE_ALONG_MM[:, None, None] * px_per_mm * along
              + EDGE_ACROSS_MM[None, :, None] * px_per_mm * across).astype(np.float32)
    return cv2.remap(image, points[..., 0], points[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _edges(lines: np.ndarray) -> np.ndarray:
    """線ごとの左右の縁。(強さ, 位置 [mm], 向き) を左、右の順に並べた 6 列。

    縁は、軸から ±BODY_RADIUS_MM の前後 EDGE_WINDOW_MM の中で、明るさのいちばん急に変わる所。位置は、前後の
    3 点に放物線を当てて、画素より細かく出す。強さは、その線の上の雑音（縁を探す所の外での変わり方のばらつき。
    外れた値に引っぱられないよう、中央値で測る）の何倍か。向きは、明るくなるか暗くなるか（胴なら左右で逆）。
    """
    gradient = np.gradient(lines, axis=1)
    outside = gradient[:, np.abs(EDGE_ACROSS_MM) > BODY_RADIUS_MM + EDGE_WINDOW_MM + 1.0]
    noise = 1.4826 * np.median(np.abs(outside - np.median(outside, axis=1, keepdims=True)), axis=1) + 1e-3
    rows, step = np.arange(len(lines)), EDGE_ACROSS_MM[1] - EDGE_ACROSS_MM[0]
    columns = []
    for side in (-1.0, 1.0):
        window = np.nonzero(np.abs(EDGE_ACROSS_MM - side * BODY_RADIUS_MM) <= EDGE_WINDOW_MM)[0]
        peak = window[np.argmax(np.abs(gradient[:, window]), axis=1)]
        before, at, after = (np.abs(gradient[rows, peak + shift]) for shift in (-1, 0, 1))
        bend = before - 2 * at + after
        offset = np.divide(0.5 * (before - after), bend, out=np.zeros_like(bend), where=bend != 0)
        columns += [at / noise, EDGE_ACROSS_MM[peak] + offset * step, np.copysign(1.0, gradient[rows, peak])]
    return np.column_stack(columns)


def _score(edges: np.ndarray) -> float:
    """その向きの胴らしさ。左右の縁が逆向きにそろった線を 2、片側だけの線を 1 と数え、弱いほうの縁の強さで
    重みを付けて平均する（雑音の 15 倍で重み 1）。"""
    left, right = edges[:, 0] >= EDGE_SNR, edges[:, 3] >= EDGE_SNR
    both = left & right & (edges[:, 2] * edges[:, 5] < 0)
    counted = np.where(both, 2.0, np.where(left | right, 1.0, 0.0))
    weight = np.minimum(np.minimum(edges[:, 0], edges[:, 3]) / 30.0 + 0.5, 1.0)
    return float(np.mean(counted * weight))


def _side_line(edges: np.ndarray, side: int) -> tuple[float, float, float, int] | None:
    """片側（0 = 左、1 = 右）の縁の点に直線を当てはめ、その縁から出した軸のずれ（縁 ∓ 胴の半分の幅）として
    返す：(傾き, 蓋の中心の所での横のずれ [mm], 残差 [mm], 使った点の数)。残差が標準偏差の 3 倍（0.3 mm より
    小さければ 0.3 mm）を超える点を除いて当てはめ直すのを 2 回行う。点が 4 つより少なければ None。"""
    use = edges[:, 3 * side] >= EDGE_SNR
    xs, ys = EDGE_ALONG_MM[use], edges[use, 3 * side + 1] - (2 * side - 1) * BODY_RADIUS_MM
    for _ in range(2):
        if len(xs) < 4:
            return None
        slope, offset = np.polyfit(xs, ys, 1)
        residual = ys - (slope * xs + offset)
        keep = np.abs(residual) <= max(3 * np.std(residual), 0.3)
        xs, ys = xs[keep], ys[keep]
    if len(xs) < 4:
        return None
    slope, offset = np.polyfit(xs, ys, 1)
    return slope, offset, float(np.sqrt(np.mean((ys - (slope * xs + offset)) ** 2))), len(xs)


def _axis_from_sides(edges: np.ndarray) -> tuple[float, float, int, float] | None:
    """縁から出す、軸の直し：(傾き, 横のずれ [mm], 使った縁の数, 残差 [mm])。左右とも真っすぐで、平行で、
    同じ軸を指すなら、両方の平均。そうでなければ、真っすぐな片側だけ。どちらも真っすぐでなければ None。"""
    left, right = _side_line(edges, 0), _side_line(edges, 1)
    straight = [s for s in (left, right) if s is not None and s[2] <= SIDE_RMS_MM and s[3] >= SIDE_POINTS]
    if len(straight) == 2 and abs(math.degrees(math.atan(left[0]) - math.atan(right[0]))) <= PARALLEL_DEG \
            and abs(left[1] - right[1]) <= SIDES_AGREE_MM:
        return (left[0] + right[0]) / 2, (left[1] + right[1]) / 2, 2, max(left[2], right[2])
    if straight:
        best = min(straight, key=lambda s: (s[2], -s[3]))
        return best[0], best[1], 1, best[2]
    return None


def _tube_axis(gray: np.ndarray, value: np.ndarray, cap: np.ndarray,
               px_per_mm: float) -> tuple[np.ndarray, np.ndarray, int] | None:
    """蓋の中心 cap から伸びる胴の軸：(先への単位ベクトル, 蓋の中心を軸の上へ寄せた所, 使った縁の数)。

    1. 一周を EDGE_SEARCH_DEG 刻みで総当たりし、胴らしさ（_score）がいちばん高い向きを選ぶ。胴は蓋の片側にしか
       ないので、180° 逆の向きとは取り違えない
    2. その向きで縁の点に直線を当てはめ、向きと横のずれを直す（3 回）
    3. 直した軸で、縁がまだ真っすぐか、軸が蓋の中心から離れすぎていないか、胴が皿より明るいかを確かめる。
       どれかが外れたら、決めない（None）
    """
    angles = np.radians(np.arange(0.0, 360.0, EDGE_SEARCH_DEG))
    scores = np.array([_score(_edges(_calipers(gray, cap, a, px_per_mm))) for a in angles])
    # 縁がくっきりしていると、少し傾けても全部の線で縁が窓の中に残り、胴らしさが頭打ちのまま並ぶ。そのときは、
    # 並んだ向きの真ん中から直し始める（並びの端の向きからだと、先の線の縁が窓の外にあり、直しきれない）
    best = int(np.argmax(scores))
    tied = scores >= scores[best] - 1e-9
    low, high, half = best, best, len(angles) // 2
    while tied[(low - 1) % len(angles)] and best - low < half:
        low -= 1
    while tied[(high + 1) % len(angles)] and high - best < half:
        high += 1
    angle = float((low + high) / 2 * math.radians(EDGE_SEARCH_DEG))
    offset = 0.0
    for _ in range(3):
        across = np.array([-math.sin(angle), math.cos(angle)])
        found = _axis_from_sides(_edges(_calipers(gray, cap + offset * px_per_mm * across, angle, px_per_mm)))
        if found is None:
            return None
        angle += math.atan(found[0])
        offset += found[1]
    across = np.array([-math.sin(angle), math.cos(angle)])
    on_axis = cap + offset * px_per_mm * across
    found = _axis_from_sides(_edges(_calipers(gray, on_axis, angle, px_per_mm)))
    if found is None or abs(offset) > AXIS_OFF_CAP_MM:
        return None
    # 外側は暗いほうと比べる（反対側は、触れた隣のチューブの胴のことがある）
    lines = _calipers(value, on_axis, angle, px_per_mm)
    inside = np.median(lines[:, np.abs(EDGE_ACROSS_MM) <= 9.0])
    outside = min(np.median(lines[:, (side * EDGE_ACROSS_MM >= 16.0) & (side * EDGE_ACROSS_MM <= 24.0)])
                  for side in (-1.0, 1.0))
    if inside - outside < BODY_CONTRAST:
        return None
    return np.array([math.cos(angle), math.sin(angle)]), on_axis, found[2]


def find_tubes(image: np.ndarray, px_per_mm: float | None = None, on_tray: bool = True,
               missed: list | None = None) -> list[Tube]:
    """画像の中のチューブ。青い蓋を 1 つずつ見つけ、そこから伸びる胴の左右の縁に直線を当てはめて、軸を決める。

    missed にリストを渡すと、「蓋は見えたが、チューブとして軸を決められなかった」青の中心を足す。
    見えているのに位置の分からないチューブは、腕にとっては見えない障害物なので、呼ぶ側で止まる判断に使う。

    縁は、明るさの決め打ちではなく、皿との明るさの変わり目で拾う。軸は縁だけから決めるので、白い書き込み欄が
    どちらを向いていても引っぱられない。縁が真っすぐに並ばない蓋（腕や爪に胴が隠れている、など）は、決めずに
    missed に回す。蓋は 1 本に 1 つなので、胴が触れ合っていても分けられる。
    つかむのに要るのは中心軸だけなので、出すのは蓋の位置と軸の向きで、中心は「蓋から軸に沿って決まった長さ」の
    所とする（長さは分かっている）。
    on_tray のときは、蓋のまわりが皿の色のものだけを見る（皿の外の机に置いたチューブは数えない）。
    2026-10-30 に、色の決め打ちで胴をたどる前のやり方と入れ替えた（docs/decisions.md）。
    """
    if px_per_mm is None:
        above = camera_align.camera_position(camera())[2] - AXIS_HEIGHT_MM
        px_per_mm = camera()["focal_px"] / above
    unknown = [] if missed is None else missed
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    value = hsv[..., 2].astype(np.float32)
    tubes = []
    for cap in _caps(hsv, px_per_mm, on_tray, unknown):
        found = _tube_axis(gray, value, cap, px_per_mm)
        if found is None:
            unknown.append((float(cap[0]), float(cap[1])))
            continue
        to_tip, on_axis, sides = found
        centre = on_axis + to_tip * CAP_TO_CENTRE_MM * px_per_mm
        tubes.append(Tube((float(centre[0]), float(centre[1])), (float(-to_tip[0]), float(-to_tip[1])),
                          (float(on_axis[0]), float(on_axis[1])), sides))
    return tubes


def to_arm(pixel: tuple[float, float], height_mm: float = AXIS_HEIGHT_MM) -> tuple[float, float]:
    """画素 → 腕の座標（旋回軸から前、左）[mm]。机から height_mm の高さの点として直す。"""
    return camera_align.to_table(pixel, height_mm, camera())


def tilt_for(distance_mm: float) -> float:
    """先端を旋回軸からこの距離に下ろすとき、工具を前へ傾ける角度[度]。届かない距離なら例外。"""
    for limit, tilt in NEEDED_TILT:
        if distance_mm <= limit:
            return 0.0 if tilt == 0 else tilt + TILT_MARGIN
    raise ValueError(f"旋回軸から {distance_mm:.0f} mm は遠すぎます（{NEEDED_TILT[-1][0]} mm まで）")


def grasp_height_outside(distance_mm: float) -> str | None:
    """つかむ所の距離が、つかむ高さの表（GRASP_HEIGHT）の範囲の外なら、その説明。中なら None。"""
    low, high = GRASP_HEIGHT[0][0], GRASP_HEIGHT[-1][0]
    if low <= distance_mm <= high:
        return None
    return f"つかむ所の距離 {distance_mm:.0f} mm（つかむ高さの表は {low}〜{high} mm）"


def fit_range(name: str) -> dict | None:
    """カメラと腕の合わせ（data/raw/camera_arm_*.json）が確かめられている、工具の先端の範囲
    （camera_arm_fit.coverage）。合わせのファイルに範囲がなければ（2026-10-21 のもの）、もとの記録から
    数え直す。カメラと腕の合わせでなければ None。"""
    path = ROOT / "data" / "raw" / name
    if not name.startswith("camera_arm_") or not path.exists():
        return None
    fit = json.loads(path.read_text(encoding="utf-8"))
    if "range" in fit:
        return fit["range"]
    import camera_arm_fit

    with (ROOT / "data" / "raw" / fit["record"]).open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["cap_u"]]
    return camera_arm_fit.coverage(rows)


def outside_range(points: dict[str, tuple[float, float, float]], span: dict) -> list[str]:
    """工具の先端の点（名前 → 前、左、高さ）のうち、確かめた範囲（fit_range）の外にあるものの説明。"""
    notes = []
    for label, (forward, left, height) in points.items():
        values = {"radius_mm": math.hypot(forward, left), "height_mm": height,
                  "bearing_deg": math.degrees(math.atan2(left, forward))}
        for key, value in values.items():
            low, high = span[key]
            if not low - FIT_MARGIN[key] <= value <= high + FIT_MARGIN[key]:
                notes.append(f"{label}の{FIT_NAMES[key]} {value:.0f}"
                             f"（カメラと腕を合わせた範囲 {low:.0f}〜{high:.0f}）")
    return notes


def grasp_height(distance_mm: float) -> float:
    """つかむときの先端の高さ[mm]。試した距離の間は直線でつなぎ、外側は端の値を使う。"""
    distances, heights = zip(*GRASP_HEIGHT, strict=True)
    return float(np.interp(distance_mm, distances, heights))


def grasp_options(forward: float, left: float, yaw: float, model, data) -> list[dict]:
    """爪の軸がチューブと平行になる手首のひねりと、そのときの先端の狙い。動く爪がどちら側に来るかで 2 通り。

    yaw はチューブの蓋の向き（腕の前から左へ測った角度、ラジアン）。ひねりは、先端がチューブの真上にあるとして
    合わせた値（実際に先端を下ろす位置での合わせ直しは、plan() がする）。
    以前はひねりを 2° 刻みで総当たりしていて、Pi で 1 本あたり数秒かかっていた。
    """
    normal = np.array([-math.sin(yaw), math.cos(yaw)])  # チューブの軸に直角（蓋の向きに対して左）
    options = []
    for along in (1.0, -1.0):  # 蓋を、爪の回る軸の正の側にするか、逆にするか。手首を半回転させた 2 通り
        roll = aligned_roll(forward, left, 0.0, yaw, model, data, along)
        if abs(roll) > ROLL_LIMIT_DEG:
            continue
        side = 1 if moving_jaw(forward, left, roll, model, data) @ normal > 0 else -1
        shift = -side * OFFSET_MM  # 動く爪の反対側（固定の爪の側）へ先端をずらす
        options.append({"roll": round(roll, 1), "forward": forward + shift * normal[0],
                        "left": left + shift * normal[1]})
    return options


def in_arm(tube: Tube, height_mm: float = AXIS_HEIGHT_MM) -> dict:
    """画像の中のチューブを、腕の座標（前、左）[mm] の中心と、蓋の向き[rad]（前から左へ）に直す。

    height_mm は、チューブの軸の机からの高さ。皿の上（既定）と机の上とで、皿の底の厚みの分だけ違う。
    """
    forward, left = to_arm(tube.centre_px, height_mm)
    # 向きは、中心から蓋への向きで決める（カメラの回り方によらない）
    cap_forward, cap_left = to_arm(tube.cap_px, height_mm)
    return {"forward": forward, "left": left, "yaw": math.atan2(cap_left - left, cap_forward - forward),
            "sides": tube.sides}


def _to_segment(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    along = np.clip((point - start) @ (end - start) / ((end - start) @ (end - start)), 0.0, 1.0)
    return float(np.linalg.norm(point - (start + along * (end - start))))


def _ends(other: dict) -> tuple[np.ndarray, np.ndarray]:
    """チューブの両端（蓋の端、先の端）。"""
    along = np.array([math.cos(other["yaw"]), math.sin(other["yaw"])])
    centre = np.array([other["forward"], other["left"]])
    to_cap_end = CAP_TO_CENTRE_MM + 7.0
    return centre + along * to_cap_end, centre - along * (TUBE_LENGTH_MM - to_cap_end)


def jaws_blocked(tube: dict, shift: float, moving_side: int, others: list[dict],
                 part: str = "both") -> bool:
    """このチューブを、軸に沿って shift ずらした所でつかむと、爪がほかのチューブに当たるか。

    爪が通るのは、つかむ点からチューブの軸に直角な帯。固定の爪の側は先端のすぐ外まで、動く爪の側は、
    閉じながら掃いてくる SWEEP_MM まで。帯の中の点が、ほかのチューブの面から JAW_CLEAR_MM 以内なら当たる。
    moving_side は、動く爪が来る側（蓋の向きに対して左が +1）。part で、片側の帯だけを見られる。
    """
    axis = np.array([math.cos(tube["yaw"]), math.sin(tube["yaw"])])
    normal = np.array([-axis[1], axis[0]])
    grasp = np.array([tube["forward"], tube["left"]]) + axis * shift
    low = -(OFFSET_MM + 8.0) if part in ("both", "fixed") else 5.0
    high = SWEEP_MM if part in ("both", "moving") else 0.0
    for other in others:
        for across in np.arange(low, high + 1.0, 5.0):
            for wide in (-JAW_HALF_WIDTH_MM, 0.0, JAW_HALF_WIDTH_MM):
                point = grasp + normal * moving_side * across + axis * wide
                if _to_segment(point, *_ends(other)) < TUBE_RADIUS_MM + JAW_CLEAR_MM:
                    return True
    return False


def wedge_point(tube: dict, shift: float, moving_side: int, others: list[dict]) -> np.ndarray | None:
    """固定の爪の側に、ほぼ平行なチューブがぴったり並んでいるとき、2 本の間に爪を下ろす点。なければ None。

    触れ合った 2 本の間に固定の爪を下ろすと、爪が斜面を押して、2 本は外へ転がって離れる。
    下ろすのは 2 本の軸の真ん中。許されるずれは、軸の間隔の半分から数 mm 引いた分（約 ±12 mm）。
    並んでいるのが 1 本だけで、その点のまわりに 3 本目がないときに限る。
    """
    axis = np.array([math.cos(tube["yaw"]), math.sin(tube["yaw"])])
    normal = np.array([-axis[1], axis[0]])
    grasp = np.array([tube["forward"], tube["left"]]) + axis * shift
    to_fixed = -normal * moving_side
    beside = []
    for other in others:
        cap_end, tip_end = _ends(other)
        along = np.clip((grasp - cap_end) @ (tip_end - cap_end) / ((tip_end - cap_end) @ (tip_end - cap_end)),
                        0.0, 1.0)
        nearest = cap_end + along * (tip_end - cap_end)
        gap = float(np.linalg.norm(nearest - grasp))
        if gap > WEDGE_GAP_MM[1] or (nearest - grasp) @ to_fixed <= 0:
            continue  # 遠いか、動く爪の側にある
        parallel = abs(math.cos(other["yaw"] - tube["yaw"])) >= WEDGE_PARALLEL
        inside = 0.1 < along < 0.9  # 相手の端ではなく、胴の横に下ろす
        if gap < WEDGE_GAP_MM[0] or not (parallel and inside):
            return None
        beside.append((other, grasp + (nearest - grasp) / 2))
    if len(beside) != 1:
        return None
    neighbour, point = beside[0]
    for other in others:
        if other is not neighbour and _to_segment(point, *_ends(other)) < TUBE_RADIUS_MM + JAW_HALF_WIDTH_MM:
            return None
    return point


def pushes_neighbour(tube: dict, moving_side: int, others: list[dict]) -> bool:
    """つかむと、押されたチューブがほかのチューブを押すか。避けたいが、ほかに手がなければ選ぶ持ち方。

    閉じるとき、チューブは固定の爪のほうへ PUSH_MM ほど押される。その先にほかのチューブがあると、
    一緒に押してしまう（2026-10-12 に、触れていた 2 本を 11〜14 mm 動かした）。
    1 本ごとに見直してからつかむので、少し動いても次の 1 本には響かない。
    """
    axis = np.array([math.cos(tube["yaw"]), math.sin(tube["yaw"])])
    normal = np.array([-axis[1], axis[0]])
    cap_end, tip_end = _ends(tube)
    for other in others:
        for place in np.linspace(0.0, 1.0, 13):
            pushed = tip_end + (cap_end - tip_end) * place - normal * moving_side * PUSH_MM
            if _to_segment(pushed, *_ends(other)) < 2 * TUBE_RADIUS_MM + JAW_CLEAR_MM:
                return True
    return False


def plan(tube: dict, others: list[dict], model, data,
         shifts: tuple[float, ...] = GRASP_SHIFTS_MM, stand: float | None = None) -> dict | None:
    """1 本のチューブについて、つかむ位置、ひねり、傾き、高さを決める。つかめる向きがなければ None。

    stand（棚に立てるときのひねり。stand_roll の値）を渡すと、それになる持ち方だけを選ぶ。

    まず真ん中をつかもうとし、爪がほかのチューブに当たるなら、蓋の側へずらした所も試す。
    固定の爪の側に別のチューブがぴったり並んでいるときは、2 本の間に爪を下ろす持ち方（wedge）も候補にする。
    """
    axis = np.array([math.cos(tube["yaw"]), math.sin(tube["yaw"])])
    normal = np.array([-axis[1], axis[0]])
    found = []
    for shift in shifts:
        point = np.array([tube["forward"], tube["left"]]) + axis * shift
        for option in grasp_options(point[0], point[1], tube["yaw"], model, data):
            # 先端は固定の爪の側にあるので、動く爪はその反対側
            side = 1 if (np.array([option["forward"], option["left"]]) - point) @ normal < 0 else -1
            if jaws_blocked(tube, shift, side, others, "moving"):
                continue
            wedge = None
            if jaws_blocked(tube, shift, side, others, "fixed"):
                wedge = wedge_point(tube, shift, side, others)
                if wedge is None:
                    continue
                option = {**option, "forward": float(wedge[0]), "left": float(wedge[1])}
            if not ROLL_AT_CENTRE:
                # ひねりは、先端がチューブの真上にあるとして出してある。実際に先端を置く所で合わせ直す
                turned = aligned_roll(option["forward"], option["left"], option["roll"], tube["yaw"],
                                      model, data)
                option = {**option, "roll": round(turned, 1)}
            if abs(option["roll"]) > ROLL_LIMIT_DEG:
                continue
            if stand is not None and stand_roll({**option, "tube_yaw_deg": math.degrees(tube["yaw"])},
                                                model, data) != stand:
                continue
            off = jaw_off(option["forward"], option["left"], option["roll"], tube["yaw"], model, data)
            distance = math.hypot(option["forward"], option["left"])
            try:
                tilt = tilt_for(distance)
            except ValueError:
                continue
            # 手間の少ない順：0 = そのままつかめる、1 = 隣を押す、2 = 隣との間に爪を割り込ませる
            trouble = 2 if wedge is not None else int(pushes_neighbour(tube, side, others))
            found.append({"tube_forward": tube["forward"], "tube_left": tube["left"],
                          "tube_yaw_deg": math.degrees(tube["yaw"]), "tube_sides": tube.get("sides", ""),
                          "shift": shift, **option,
                          "side": side, "jaw_off_deg": off, "trouble": trouble, "distance": distance,
                          "tilt": tilt,
                          "height": grasp_height(distance)})
        if any(item["trouble"] == 0 for item in found):
            break  # そのままつかめる持ち方が見つかったら、それ以上はずらさない
    if not found:
        return None
    # 手間の少ないもの、真ん中に近いもの、腕に近いもの（傾きが小さくて済む）の順
    return min(found, key=lambda item: (item["trouble"], item["shift"], item["distance"]))


def reachable(forward: float, left: float, roll: float, heights: tuple[float, ...], tilt: float,
              model, data) -> bool:
    """工具をこのひねりと傾きにして、先端をこれらの高さ全部に置けるか（モデルでの逆運動学）。"""
    from arm import PAN_AXIS_X, TABLE_Z, solve_ik

    data.qpos[model.joint("wrist_roll").qposadr] = math.radians(roll)
    return all(solve_ik(model, data, [PAN_AXIS_X + forward, left, TABLE_Z + height], pitch_deg=tilt)[1] < 0.5
               for height in heights)


def _wrist(forward: float, left: float, roll: float, model, data) -> tuple[np.ndarray, np.ndarray]:
    """先端をここに置いて手首をこうひねったときの、爪の回る軸の向きと、先端から見た動く爪の位置（上から見て）。"""
    import mujoco
    from arm import JOINTS, PAN_AXIS_X, TABLE_Z, solve_ik

    data.qpos[model.joint("wrist_roll").qposadr] = math.radians(roll)
    angles, _ = solve_ik(model, data, [PAN_AXIS_X + forward, left, TABLE_Z + 20.0])
    for name, angle in zip(JOINTS, angles, strict=True):
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    mujoco.mj_forward(model, data)
    flat = data.xmat[model.body("gripper").id].reshape(3, 3)[:2, 1]
    jaw = data.xpos[model.body("moving_jaw_so101_v1").id][:2] - data.site("gripperframe").xpos[:2]
    return flat / np.linalg.norm(flat), jaw * 1000.0


def hinge(forward: float, left: float, roll: float, model, data) -> np.ndarray:
    """先端をここに置いて手首をこうひねったときの、爪の回る軸の向き（上から見た単位ベクトル）。モデルで解く。

    つかんだチューブは爪の面にならうので、チューブの軸はこの向き（か、その逆向き）になる。
    """
    return _wrist(forward, left, roll, model, data)[0]


def moving_jaw(forward: float, left: float, roll: float, model, data) -> np.ndarray:
    """先端から見た、動く爪の位置 [mm]（上から見て）。チューブのどちら側から閉じてくるかが分かる。"""
    return _wrist(forward, left, roll, model, data)[1]


_ROLL_TURN: list[float] = []  # roll_turn() の答え。腕の作りで決まるので、1 回だけ計算する


def roll_turn(model, data) -> float:
    """手首を正の向きにひねると、真下を向いた爪（と持ったチューブ）が上から見てどちらへ回るか（+1 か -1）。"""
    if not _ROLL_TURN:
        before, after = (hinge(100.0, -150.0, roll, model, data) for roll in (0.0, 20.0))
        _ROLL_TURN.append(1.0 if before[0] * after[1] - before[1] * after[0] > 0 else -1.0)
    return _ROLL_TURN[0]


def aligned_roll(forward: float, left: float, roll: float, yaw: float, model, data,
                 along: float | None = None) -> float:
    """先端をここに置いたとき、爪の回る軸がチューブの軸（yaw）と平行になるように、ひねりを直す。

    along を渡すと、蓋が爪の回る軸の正の側（+1）か逆（-1）かも合わせる。渡さなければ、近いほうへ合わせる。
    """
    turns = roll_turn(model, data)
    axis = np.array([math.cos(yaw), math.sin(yaw)])
    for _ in range(2):
        now = hinge(forward, left, roll, model, data)
        now = now * (along if along is not None else (1.0 if now @ axis > 0 else -1.0))
        roll += turns * math.degrees(math.atan2(now[0] * axis[1] - now[1] * axis[0], now @ axis))
    return (roll + 180.0) % 360.0 - 180.0


def jaw_off(forward: float, left: float, roll: float, yaw: float, model, data) -> float:
    """先端をここに置いたときの、爪の回る軸とチューブの軸のずれ[度]（モデルでの値。0 なら平行）。"""
    axis = np.array([math.cos(yaw), math.sin(yaw)])
    return math.degrees(math.acos(min(1.0, abs(float(hinge(forward, left, roll, model, data) @ axis)))))


def _apart(first: dict, second: dict) -> float:
    """2 本のチューブの軸（線分）同士の、いちばん近い所の距離[mm]。"""
    a, b = _ends(first), _ends(second)
    steps = np.linspace(0.0, 1.0, 13)
    return min(min(_to_segment(a[0] + (a[1] - a[0]) * t, *b) for t in steps),
               min(_to_segment(b[0] + (b[1] - b[0]) * t, *a) for t in steps))


def out_spot(chosen: dict, outside: list[dict], model, data) -> dict | None:
    """つかんだチューブを皿の右の外のどこに、どのひねりで放すか。置ける所がなければ None。

    向きは OUT_YAW_DEG（か、その逆向き）にそろえる。腕は旋回軸のまわりに回るので、手首をひねらなければ
    チューブは旋回と同じだけ回る。その分を、運ぶ間の手首のひねり（roll）で打ち消す。
    候補を絞る間は、旋回の角度を先端の方角で代用し（先端はひねりの軸から 8 mm 外れているので数度ずれる）、
    選んだ 1 か所について、モデルで爪の向きを出して合わせ直す。

    条件：チューブが皿の壁・机の端・腕の台から離れていること、先に置いたチューブと重ならないこと、
    開く爪が先に置いたチューブや皿の壁に当たらないこと、工具を真下に向けたまま運ぶ高さまで上げられること。
    手前から順に詰める。戻り値は、先端の位置、ひねり、放したあとのチューブの見込みの位置と向き（tube）。
    """
    turns = roll_turn(model, data)
    grasp_bearing = math.atan2(chosen["left"], chosen["forward"])
    side, shift = chosen["side"], chosen["shift"]
    # 蓋が、爪の回る軸の正の向きにあるか、逆か。つかんでいる間は変わらない
    grasped = math.radians(chosen["tube_yaw_deg"])
    jaw_axis = hinge(chosen["forward"], chosen["left"], chosen["roll"], model, data)
    along = 1.0 if jaw_axis @ np.array([math.cos(grasped), math.sin(grasped)]) > 0 else -1.0
    found = []
    for yaw in (math.radians(OUT_YAW_DEG), math.radians(OUT_YAW_DEG) + math.pi):
        axis = np.array([math.cos(yaw), math.sin(yaw)])
        normal = np.array([-axis[1], axis[0]])
        for forward in np.arange(OUT_FORWARD_MM[0], OUT_FORWARD_MM[1] + 1.0, 10.0):
            for left in np.arange(TRAY_RIGHT_MM - 30.0, TABLE_RIGHT_MM + 30.0, -10.0):
                tube = {"forward": float(forward), "left": float(left), "yaw": yaw}
                ends = _ends(tube)
                if any(not TABLE_RIGHT_MM + OUT_EDGE_MM <= end[1] <= TRAY_RIGHT_MM - OUT_EDGE_MM
                       or math.hypot(*end) < 80.0 for end in ends):
                    continue
                held = np.array([forward, left]) + axis * shift  # つかんでいる所の、チューブの軸の上の点
                tip = held - normal * side * HELD_OFFSET_MM  # 先端は、固定の爪の側
                if not OUT_REACH_MM[0] <= math.hypot(*tip) <= OUT_REACH_MM[1]:
                    continue
                # 開いた動く爪の先が、皿の壁の上に来ない
                if (held + normal * side * SWEEP_MM)[1] > TRAY_RIGHT_MM - 5.0:
                    continue
                if any(_apart(tube, other) < OUT_GAP_MM for other in outside):
                    continue
                if jaws_blocked(tube, shift, side, outside):
                    continue
                carried = math.atan2(tip[1], tip[0]) - grasp_bearing  # ひねらずに運ぶと、これだけ回る
                twist = math.degrees(yaw - grasped - carried) * turns
                roll = (chosen["roll"] + twist + 180.0) % 360.0 - 180.0
                if abs(roll) > ROLL_LIMIT_DEG:
                    continue
                # 手前から詰める。同じ手前なら、皿の壁と机の端の真ん中に近い所
                middle = abs(left - (TRAY_RIGHT_MM + TABLE_RIGHT_MM) / 2)
                found.append((float(forward), middle, float(tip[0]), float(tip[1]), roll, tube))
    for _, _, forward, left, roll, tube in sorted(found, key=lambda item: item[:4]):
        # 上のひねりは見込み。モデルで爪の向きを出して、チューブの向きに合うまで直す
        roll = round(aligned_roll(forward, left, roll, tube["yaw"], model, data, along), 1)
        if abs(roll) > ROLL_LIMIT_DEG:
            continue
        if reachable(forward, left, roll, (chosen["height"], OUT_CLEAR_MM), 0.0, model, data):
            return {"forward": forward, "left": left, "roll": roll, "tube": tube}
    return None


def cuts_near_axis(points: list[tuple[float, float]]) -> bool:
    """この順に先端をまっすぐ動かすと、途中で旋回軸に AXIS_CLEAR_MM より近づくか（両端は数えない）。"""
    for a, b in zip(points[:-1], points[1:], strict=True):
        nearest = _to_segment(np.zeros(2), np.array(a, float), np.array(b, float))
        if nearest < AXIS_CLEAR_MM and nearest < min(math.hypot(*a), math.hypot(*b)) - 5.0:
            return True
    return False


def random_drop(chosen: dict, rng, model, data) -> dict | None:
    """つかんだチューブを、皿の上のどこで、どの向きで放して落とすか。乱数で決める。決まらなければ None。

    つかみやすいかどうかは見ない。見るのは、工具を真下に向けたまま、運ぶ高さでそこへ届くことだけ。
    運ぶ高さからそのまま放すので、皿に寝ているチューブの上でも、爪は当たらない。
    戻り値は、先端の位置、手首のひねり、放す高さ、狙った蓋の向き（落ちたあとの向きではない）。
    """
    grasped = math.radians(chosen["tube_yaw_deg"])
    jaw_axis = hinge(chosen["forward"], chosen["left"], chosen["roll"], model, data)
    along = 1.0 if jaw_axis @ np.array([math.cos(grasped), math.sin(grasped)]) > 0 else -1.0
    for _ in range(60):
        forward, left = rng.uniform(*DROP_FORWARD_MM), rng.uniform(*DROP_LEFT_MM)
        yaw = rng.uniform(-math.pi, math.pi)
        if not DROP_REACH_MM[0] <= math.hypot(forward, left) <= DROP_REACH_MM[1]:
            continue
        if cuts_near_axis([OUT_VIA[:2], (forward, left), STANDBY_BACK]):
            continue
        # 手首の回る範囲に入らなければ、蓋と先を入れ替えた向きにする（軸の向きは同じ）
        for cap_way in (along, -along):
            roll = round(aligned_roll(forward, left, chosen["roll"], yaw, model, data, cap_way), 1)
            if abs(roll) <= ROLL_LIMIT_DEG:
                break
        else:
            continue
        if reachable(forward, left, roll, (OUT_CLEAR_MM,), 0.0, model, data):
            lands = yaw if cap_way == along else yaw + math.pi
            return {"forward": forward, "left": left, "roll": roll, "height": OUT_CLEAR_MM,
                    "yaw_deg": (math.degrees(lands) + 180.0) % 360.0 - 180.0}
    return None


def outside_tubes(image: np.ndarray) -> tuple[list[dict], list]:
    """皿の右の壁と机の端の間に寝ているチューブと、そこに見えるのに向きを決められない蓋（腕の座標）。

    机の上なので、軸は皿の底の厚みの分だけ低い。腕が上にあると、隠れて写らないチューブは入らない。
    """
    on_table = AXIS_HEIGHT_MM - TRAY_FLOOR_MM
    unknown: list = []
    everywhere = [in_arm(tube, on_table) for tube in find_tubes(image, on_tray=False, missed=unknown)]
    tubes = [tube for tube in everywhere if TABLE_RIGHT_MM < tube["left"] < TRAY_RIGHT_MM - TUBE_RADIUS_MM]
    caps = [to_arm(cap, on_table) for cap in unknown]
    return tubes, [cap for cap in caps if TABLE_RIGHT_MM < cap[1] < TRAY_RIGHT_MM]


def survey_outside() -> list[dict]:
    """外へ出し始める前に、皿の右の外にもうあるチューブを見ておく。腕が外を隠さない待機の場所へ動く。

    いつもの待機の場所からでは、腕が外のチューブの蓋を隠すことがあり、見えないチューブの上に置いてしまう。
    """
    print("== 皿の右の外を見に行く")
    nowhere = {"forward": 150.0, "left": 60.0, "roll": 0, "tilt": 0.0, "height": 20.0}
    call(command(nowhere, run=True, hover=True, standby=STANDBY_BACK))
    image = capture()
    save_look(image, "survey")
    tubes, unknown = outside_tubes(image)
    if unknown:
        raise SystemExit("皿の右の外に、向きを決められないチューブがあります。置く場所を決められません")
    print(f"== 皿の右の外にあるチューブ {len(tubes)} 本")
    return tubes


def _segment_distance(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """3 次元の線分 p1–q1 と p2–q2 のいちばん近い距離。"""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    denominator = a * e - b * b
    s = 0.0 if denominator < 1e-12 else float(np.clip((b * f - c * e) / denominator, 0.0, 1.0))
    t = float(np.clip((b * s + f) / e, 0.0, 1.0)) if e > 1e-12 else 0.0
    s = float(np.clip((b * t - c) / a, 0.0, 1.0)) if a > 1e-12 else 0.0
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def transport_clearance(chosen: dict, place: dict, others: list[dict], model, data,
                        samples: int = 24) -> float:
    """持ち上げてから縦に起こし、穴の手前まで行く間の、持ったチューブと皿のほかのチューブの、表面どうしの
    いちばん近い間[mm]。持ったチューブは長さ TUBE_LENGTH_MM の線分に、太さを足して見る（蓋の太さで、どちらも
    TUBE_RADIUS_MM）。寝ているチューブの軸は、皿の底から胴の半径の高さ。経路は、pick_place_run.py と同じく、
    区間ごとに先端の位置・傾き・ひねりを直線でつなぐ。"""
    import mujoco
    import pick_place_run as runner
    from arm import PAN_AXIS_X, TABLE_Z, solve_ik
    from safe_move import raw_to_angles

    grip = _grip_from_tip(chosen["shift"])  # 先の端から、つかんだ所まで
    lying = [(np.array([*a, TRAY_FLOOR_MM + 14.5]), np.array([*b, TRAY_FLOOR_MM + 14.5]))
             for a, b in (_ends(other) for other in others)]
    legs = [((chosen["forward"], chosen["left"], OUT_CLEAR_MM), chosen["tilt"], chosen["roll"]),
            ((*RACK_TILT_POINT, RACK_APPROACH_HEIGHT), place["pitch"], place["roll"]),
            ((*place["approach"], RACK_APPROACH_HEIGHT), place["pitch"], place["roll"])]
    tubes = []
    for (a, pitch_a, roll_a), (b, pitch_b, roll_b) in zip(legs[:-1], legs[1:], strict=True):
        for k in range(samples + 1):
            t = k / samples
            point = [a[i] + (b[i] - a[i]) * t for i in range(3)]
            roll, pitch = roll_a + (roll_b - roll_a) * t, pitch_a + (pitch_b - pitch_a) * t
            runner.set_roll(model, data, roll)
            angles, _ = solve_ik(model, data, [PAN_AXIS_X + point[0], point[1], TABLE_Z + point[2]],
                                 pitch_deg=pitch)
            raw = runner.to_raw(angles, GRIP_CLOSE, roll)
            for name, angle in raw_to_angles(raw).items():
                data.qpos[model.joint(name).qposadr] = math.radians(angle)
            mujoco.mj_forward(model, data)
            tubes.append(_held_from_qpos(model, data))
    # 蓋の向き：起こし終わり（最後の点）で上を向く側。爪に対する向きは、運ぶ間は変わらない
    sign = 1.0 if tubes[-1][0][2] > 0 else -1.0
    nearest = math.inf
    for axis, held in tubes:
        cap = held + sign * axis * (TUBE_LENGTH_MM - grip)
        tip = held - sign * axis * grip
        for start, end in lying:
            nearest = min(nearest, _segment_distance(cap, tip, start, end) - 2 * TUBE_RADIUS_MM)
    return nearest


def stand_roll(chosen: dict, model, data) -> float:
    """工具を外へ水平に向けて、持ったチューブを蓋を上にして縦にする、手首のひねり[度]。

    工具を水平にすると、爪の回る軸は、ひねり -90° で上、+90° で下を向く。蓋が爪の回る軸の正の側にあれば -90°。
    どちらのつかみ方でも蓋を上にできるが、動く爪が腕から見て左右どちらに来るかは、つかみ方で決まる。
    """
    grasped = math.radians(chosen["tube_yaw_deg"])
    jaw_axis = hinge(chosen["forward"], chosen["left"], chosen["roll"], model, data)
    along = 1.0 if jaw_axis @ np.array([math.cos(grasped), math.sin(grasped)]) > 0 else -1.0
    return -90.0 * along


def rack_layout(centre: np.ndarray, angle: float) -> np.ndarray:
    """千鳥の 25 穴の中心（腕の座標 mm）。angle は列の向き（前から左へ回る向きが正）[rad]。

    向きを 180° 変えると、半ピッチのずれが逆の列に移る（外形の長方形だけでは、2 つを見分けられない）。"""
    along = np.array([math.cos(angle), math.sin(angle)])
    across = np.array([-along[1], along[0]])
    middle = (RACK_GRID - 1) / 2
    holes = []
    for i in range(RACK_GRID):
        shift = (0.25 if i % 2 == 0 else -0.25) * RACK_PITCH_MM
        for j in range(RACK_GRID):
            holes.append(centre + across * (i - middle) * RACK_COLUMN_MM
                         + along * ((j - middle) * RACK_PITCH_MM + shift))
    return np.array(holes)


def fit_rack(points: np.ndarray, centre: np.ndarray, angle: float) -> dict:
    """見つけた穴の中心（mm、平らな面の上の座標ならどれでもよい）に、千鳥の並びを重ねる。中心と向きの見込みから
    始めて、近い穴どうしを組にして合わせ直すのを繰り返し、合う穴の多いほう（同じなら残差の小さいほう）を採る。

    向きは、見込みと、それを 180° 回したものの両方から試す。180° 回した並びは、列の向きに半ピッチずらすと、
    1 つおきの列の端の 1 穴ずつを除いて元の並びと重なる。そこで、どちらの向きも、半ピッチ前後にずらした所
    からも始める。採らなかった向きでいちばん合った並びも返す（other）。合う穴の数が採った向きと同じなら、
    向きを決める端の穴が見えておらず、番号を決められない。"""
    template = rack_layout(np.zeros(2), 0.0)
    by_turn = {}  # 見込みの向きから始めたもの（False）と、180° 回した向きから始めたもの（True）の、最良の並び
    starts = [(start, shift) for start in (angle, angle + math.pi) for shift in (0.0, 0.5, -0.5)]
    for start, shift in starts:
        along = np.array([math.cos(start), math.sin(start)])
        guess, turn = np.array(centre, float) + along * shift * RACK_PITCH_MM, start
        for _ in range(8):
            holes = rack_layout(guess, turn)
            gaps = np.linalg.norm(points[:, None, :] - holes[None, :, :], axis=2)
            nearest = gaps.argmin(axis=1)
            paired = gaps[np.arange(len(points)), nearest] < RACK_PITCH_MM / 3
            if paired.sum() < 3:
                break
            ours, seen = template[nearest[paired]], points[paired]
            ours_c, seen_c = ours - ours.mean(axis=0), seen - seen.mean(axis=0)
            turn = math.atan2(float(np.sum(ours_c[:, 0] * seen_c[:, 1] - ours_c[:, 1] * seen_c[:, 0])),
                              float(np.sum(ours_c * seen_c)))
            rotate = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
            guess = seen.mean(axis=0) - rotate @ ours.mean(axis=0)
        holes = rack_layout(guess, turn)
        gaps = np.linalg.norm(points[:, None, :] - holes[None, :, :], axis=2).min(axis=1)
        paired = gaps < RACK_PITCH_MM / 3
        rms = float(np.sqrt(np.mean(gaps[paired] ** 2))) if paired.any() else math.inf
        found = {"centre": guess, "angle": turn, "holes": holes, "paired": int(paired.sum()), "rms_mm": rms,
                 "turned": start != angle}
        kept = by_turn.get(found["turned"])
        if kept is None or (found["paired"], -found["rms_mm"]) > (kept["paired"], -kept["rms_mm"]):
            by_turn[found["turned"]] = found
    best = max(by_turn.values(), key=lambda found: (found["paired"], -found["rms_mm"]))
    return {**best, "other": by_turn[not best["turned"]]}


def _rack_circles(image: np.ndarray, box, hull,
                  camera: dict) -> tuple[list[tuple[float, float]], float, list[float]]:
    """棚の外接の範囲（box：x, y, 幅, 高さ）で、上の板の穴の大きさの円を探す。外形（hull）の中の円の中心
    （画素）と、棚の中心あたりの 1 画素あたりの mm（上の板の高さで。camera は机の座標のカメラ）と、
    円の半径（画素）。"""
    x, y, width, height = (int(v) for v in box)
    middle = np.array([[x + width / 2, y + height / 2], [x + width / 2 + 10, y + height / 2]])
    ends = camera_calib.to_table(middle, RACK_TOP_MM, camera)
    per_px = float(np.linalg.norm(ends[1] - ends[0])) / 10
    radius = RACK_HOLE_MM / 2 / per_px
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1.5)
    circles = cv2.HoughCircles(gray[y:y + height, x:x + width], cv2.HOUGH_GRADIENT, dp=1,
                               minDist=0.7 * RACK_COLUMN_MM / per_px, param1=80, param2=22,
                               minRadius=int(radius * 0.8), maxRadius=int(radius * 1.25) + 1)
    circles = [] if circles is None else circles[0]
    inside = [(float(cx) + x, float(cy) + y, float(r)) for cx, cy, r in circles
              if cv2.pointPolygonTest(hull, (float(cx + x), float(cy + y)), False) >= 0]
    return [(cx, cy) for cx, cy, _ in inside], per_px, [r for _, _, r in inside]


def rim_image(image: np.ndarray) -> np.ndarray:
    """縁を探すのに使う明るさ：緑を少しぼかしたもの。青は上の板の上で 255 に張り付き、縁で変わらない所が
    ある。"""
    return cv2.GaussianBlur(image[:, :, 1].astype(np.float32), (0, 0), 0.7)


def rim_points(green: np.ndarray, centre, radius: float) -> np.ndarray:
    """中心の見当から放射状に線を引き、外（上の板の上）から内へ明るさを読む。出だしから RIM_DROP の割合だけ
    暗くなる所の手前で、いちばん急に暗くなる所を縁の点とする（画素。急な所の前後に放物線を当てて、1 画素より
    細かく）。

    穴の奥の模様（下の板の穴、机の境目）は縁より内側にあるので、外から最初の縁だけを取れば拾わない。
    出だしが上の板の上でない線（隣の穴に入った）と、奥が上の板と同じ明るさに写って縁が見えない線は捨てる。"""
    rs = np.arange(RIM_OUT * radius, RIM_IN * radius, -RIM_STEP)
    angles = np.linspace(0.0, 2 * math.pi, RIM_RAYS, endpoint=False)
    xs = (centre[0] + np.outer(np.cos(angles), rs)).astype(np.float32)
    ys = (centre[1] + np.outer(np.sin(angles), rs)).astype(np.float32)
    profiles = cv2.remap(green, xs, ys, cv2.INTER_LINEAR)
    levels = np.median(profiles[:, :6], axis=1)
    plate = float(np.percentile(levels, 75))  # 多くの線は上の板の上から始まる
    points = []
    for angle, profile, level in zip(angles, profiles, levels, strict=True):
        if level < plate * (1.0 - RIM_START):
            continue
        below = np.nonzero(profile < level * (1.0 - RIM_DROP))[0]
        if len(below) == 0 or below[0] < 2:
            continue
        slope = np.diff(profile)  # 内へ進むときの変化（負 = 暗くなる）
        low = max(int(below[0]) - 12, 0)  # 暗くなり切る所の 3 画素手前まで
        k = float(low + int(np.argmin(slope[low:below[0]])))
        i = int(k)
        if 0 < i < len(slope) - 1:
            curve = slope[i - 1] - 2 * slope[i] + slope[i + 1]
            if curve > 0:  # 谷になっているときだけ。ずらすのは半目盛りまで
                k += float(np.clip(0.5 * (slope[i - 1] - slope[i + 1]) / curve, -0.5, 0.5))
        r = rs[0] - (k + 0.5) * RIM_STEP
        points.append((centre[0] + r * math.cos(angle), centre[1] + r * math.sin(angle)))
    return np.array(points).reshape(-1, 2)


def fit_circle(points: np.ndarray, guess) -> tuple[np.ndarray, float, np.ndarray]:
    """点に円を当てはめる（代数的な最小二乗）。中心、半径、使った点。まず見当の中心からの距離が 3 画素以上
    外れた点を除き、そのあとは残差がばらつきの 3 倍（少なくとも 0.75 画素）を超える点を除いて、
    当てはめ直す。"""
    distance = np.linalg.norm(points - np.asarray(guess, float), axis=1)
    use = np.abs(distance - np.median(distance)) < 3.0
    centre, radius = np.asarray(guess, float), float(np.median(distance))
    for _ in range(5):
        if use.sum() < 3:
            break
        x, y = points[use, 0], points[use, 1]
        solution, *_ = np.linalg.lstsq(np.column_stack([x, y, np.ones_like(x)]), x * x + y * y, rcond=None)
        centre = solution[:2] / 2
        radius = float(np.sqrt(solution[2] + centre @ centre))
        residual = np.linalg.norm(points - centre, axis=1) - radius
        spread = 1.4826 * float(np.median(np.abs(residual[use] - np.median(residual[use]))))
        use = np.abs(residual) < max(0.75, 3.0 * spread)
    return centre, radius, use


def refine_hole(green: np.ndarray, guess, radius: float) -> dict | None:
    """1 つの穴：縁の点を拾って円を当てはめ、当てはめた中心から拾い直す（3 回）。縁の点が足りなければ
    None。"""
    centre = np.asarray(guess, float)
    for _ in range(3):
        points = rim_points(green, centre, radius)
        if len(points) < RIM_MIN_POINTS:
            return None
        centre, fitted, use = fit_circle(points, centre)
    if use.sum() < RIM_MIN_POINTS:
        return None
    rms = float(np.sqrt(np.mean((np.linalg.norm(points[use] - centre, axis=1) - fitted) ** 2)))
    return {"centre": centre, "radius": fitted, "points": points, "used": use, "rms": rms}


def lattice_guess_px(found: dict[int, tuple[float, float]]) -> dict[int, np.ndarray]:
    """番号（0〜24）の付いた穴の画素に、千鳥の並び（rack_layout と同じ番号の振り方）を 1 次式で当てはめ、
    25 穴すべての中心の見当（画素）を出す。写真の上の縮みやゆがみも、1 次式の中で許す。"""
    def row(k: int) -> list[float]:
        i, j = divmod(k, RACK_GRID)
        middle = (RACK_GRID - 1) / 2
        return [1.0, i - middle, (j - middle) + (0.25 if i % 2 == 0 else -0.25)]
    keys = sorted(found)
    coef, *_ = np.linalg.lstsq(np.array([row(k) for k in keys]), np.array([found[k] for k in keys]),
                               rcond=None)
    return {k: np.array(row(k)) @ coef for k in range(RACK_GRID * RACK_GRID)}


def rim_holes(image: np.ndarray, guesses: list[np.ndarray], radius: float) -> list[dict]:
    """穴の中心の見当（画素）ごとに、上の板の縁に円を当てはめる。当てはまった穴だけを返す（番号は付けない。
    半径の半分より近い見当は、同じ穴として 1 回だけ探す）。半径が、ほかの穴の半径の真ん中から 10 % 以上
    違うものは、縁でない物に当てはまったとして除く。"""
    green = rim_image(image)
    unique: list[np.ndarray] = []
    for guess in guesses:
        if all(np.linalg.norm(np.subtract(guess, other)) > radius / 2 for other in unique):
            unique.append(np.asarray(guess, float))
    fitted = [hole for guess in unique if (hole := refine_hole(green, guess, radius)) is not None]
    if not fitted:
        return []
    middle = float(np.median([hole["radius"] for hole in fitted]))
    return [hole for hole in fitted if abs(hole["radius"] - middle) < 0.1 * middle]


def check_holes(points: np.ndarray, index: list[int]) -> tuple[np.ndarray, np.ndarray, float]:
    """番号つきの穴の中心（机の座標 mm）に千鳥の並びを当てはめ（間隔・向き・位置は決めずに解く）、穴を
    1 つずつ確かめる。戻り値：25 穴の並び（腕が狙う位置のもと）、穴ごとの 1 つ抜きの残差[mm]、
    そのしきい値[mm]。

    1 つ抜きの残差は、その穴を抜いた残りの穴の並びから予測した位置と、見えた中心との差。しきい値は
    CAMERA_SHARE_MM ÷（1 つの穴が、並びのどれかの穴を動かす割合の最大）で、見つけ違いがしきい値より小さい穴が
    1 つ混ざっても、狙う位置は CAMERA_SHARE_MM までしか動かない。どれかの穴がしきい値を超えたら、その穴を
    見つけ違えたとして止まる（並びの残差の平均で見ると、1 つの穴の大きなずれが薄まって通ってしまう）。
    25 穴そろうとしきい値は 7.5 mm（2026-10-26〜27 の写真 4 枚では、いちばん大きい穴で 0.26〜0.35 mm）。
    穴が少ないほど、1 つの穴の効きが大きくなり、しきい値は下がる（8 穴の例で 2.7 mm）。"""
    holes, _ = rack_pitch.lattice_fit(points, index)
    loo, reach = rack_pitch.leave_one_out(points, index)
    gate = CAMERA_SHARE_MM / float(reach.max())
    worst = int(np.argmax(loo))
    if loo[worst] > gate:
        raise SystemExit(f"{index[worst] + 1} 番の穴の中心が、ほかの穴の並びから予測した所と "
                         f"{loo[worst]:.2f} mm 違います（許すのは {gate:.2f} mm）。縁に何か写っていないか、"
                         "scripts/show_holes.py で見てください")
    return holes, loo, gate


def locate_rack(image: np.ndarray, camera: dict) -> dict:
    """写真の棚（いちばん大きい青いかたまり）の丸い穴を見つけ、千鳥の 25 穴の番号を振り、机の座標（上の板の
    高さの面）で返す。camera は、この写真に写った机の目印で求め直したカメラ（desk_camera）。腕の座標は使わない
    （腕の計算のずれや、腕に貼ったシールで合わせた古いカメラのずれが、穴の番号や位置に入らない）。

    穴は 2 段で見つける：Hough で丸い穴の見当を付け、中心は上の板の縁の点に円を当てはめて出す（rim_holes）。
    Hough で見つからなかった穴も、並びから見当を付けて縁を探す。180° 回した向きの並びでも Hough の穴がよく
    合うときは、その向きの見当でも探す（向きを決める端の穴を、どちらの向きでも探しておく）。番号は、縁から
    出した中心に並びを重ねて 1 回だけ決め、180° 回した向きでも同じ数の穴が合うとき（向きを決める端の穴が
    見えていない）は止まる。最後に、穴を 1 つずつ、ほかの穴の並びと比べる（check_holes）。

    棚が空のときに使う（立てたチューブの青い蓋や、のったチューブで、隠れる穴と外形のずれが出る）。外形は、
    上の板と下の板がずれて重なって写るので、中心と向きの見込みにだけ使う。
    """
    def on_desk(pixels) -> np.ndarray:
        return camera_calib.to_table(np.asarray(pixels, np.float64).reshape(-1, 2), RACK_TOP_MM, camera)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # 棚の青は、彩度がほぼ振り切れている（中央値 252、下位 5 % で 216〜219）。黒い皿も青みのある暗い色に写り、
    # 夜にゲインを上げると明るさ 80 を超えて、彩度 120 以上では棚より大きいかたまりになった（2026-10-15。
    # 皿の彩度は中央値 113〜137、上位 5 % で 143〜170）
    blue = cv2.morphologyEx(cv2.inRange(hsv, np.array([95, RACK_SATURATION, 80]), np.array([125, 255, 255])),
                            cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(blue)
    if count < 2:
        raise SystemExit("棚（青い板）が見つかりません")
    biggest = 1 + int(np.argmax(stats[1:, 4]))
    points = np.column_stack(np.nonzero(labels == biggest)[::-1]).astype(np.int32)
    hull = cv2.convexHull(points)
    corners = on_desk(cv2.boxPoints(cv2.minAreaRect(hull)))
    first, second = corners[1] - corners[0], corners[3] - corners[0]
    if np.linalg.norm(first) < np.linalg.norm(second):
        first, second = second, first
    inside, per_px, radii = _rack_circles(image, stats[biggest, :4], hull, camera)
    if len(inside) < 8:
        raise SystemExit(f"棚の穴が {len(inside)} 個しか見つかりません（8 個は要る）。"
                         "棚の上を空にしてください")
    seen = on_desk(inside)
    rough = fit_rack(seen, corners.mean(axis=0), math.atan2(first[1], first[0]))
    if rough["paired"] < 8 or rough["rms_mm"] > 2.0:
        raise SystemExit(f"棚の穴の並びが合いません（合った穴 {rough['paired']} 個、"
                         f"残差 {rough['rms_mm']:.1f} mm）")
    guesses = []  # 縁を探す所（画素）。Hough の穴に並びの番号を付け、その並びの 25 穴の見当を出す
    for lattice in (rough, rough["other"]):
        if lattice["paired"] < 8:
            continue
        numbered = {}  # 並びの番号 → Hough の中心（同じ番号に 2 つ来たら、並びに近いほう）
        for pixel, point in zip(inside, seen, strict=True):
            gaps = np.linalg.norm(lattice["holes"] - point, axis=1)
            k = int(np.argmin(gaps))
            if gaps[k] < RACK_PITCH_MM / 3 and (k not in numbered or gaps[k] < numbered[k][1]):
                numbered[k] = (pixel, float(gaps[k]))
        pixels = {k: pixel for k, (pixel, _) in numbered.items()}
        guesses += list((lattice_guess_px(pixels) if len(pixels) >= 6 else pixels).values())
    rims = rim_holes(image, guesses, RACK_HOLE_MM / 2 / per_px)
    if len(rims) < 8:
        raise SystemExit(f"棚の穴の縁が {len(rims)} 個しか見つかりません（8 個は要る）")
    desk = on_desk([hole["centre"] for hole in rims])
    final = fit_rack(desk, rough["centre"], rough["angle"])
    if final["other"]["paired"] >= final["paired"]:
        raise SystemExit(f"棚の向き（180° のどちらか）を決められません。どちらの向きでも {final['paired']} "
                         "個の穴が合います（向きを決める、1 つおきの列の端の穴が見えていない）")
    gaps = np.linalg.norm(desk[:, None, :] - final["holes"][None, :, :], axis=2)
    numbers = gaps.argmin(axis=1)
    if len(set(numbers.tolist())) < len(numbers) or gaps.min(axis=1).max() >= RACK_PITCH_MM / 3:
        raise SystemExit("縁に円が当てはまった所のうち、千鳥の並びの穴に 1 つずつ決められないものがあります"
                         "（同じ穴に 2 つ来たか、並びから外れた円）")
    order = np.argsort(numbers)
    keys, rims, desk = [int(numbers[i]) for i in order], [rims[i] for i in order], desk[order]
    holes, loo, gate = check_holes(desk, keys)
    spacing = rack_pitch.lattice_spacing(desk, keys)
    return {"size_mm": [round(float(np.linalg.norm(first)), 1), round(float(np.linalg.norm(second)), 1)],
            "seen_holes": len(keys), "paired": len(keys), "seen_hole": [k + 1 for k in keys],
            "seen_px": [[round(float(hole["centre"][0]), 2), round(float(hole["centre"][1]), 2)]
                        for hole in rims],
            "seen_r_px": [round(hole["radius"], 2) for hole in rims],
            "rim_points": [int(hole["used"].sum()) for hole in rims],
            "rim_rms_px": [round(hole["rms"], 2) for hole in rims],
            "hough_px": [[round(cx, 2), round(cy, 2)] for cx, cy in inside],
            "hough_r_px": [round(r, 2) for r in radii], "mm_per_px": round(per_px, 4),
            "seen_desk": [[round(float(x), 3), round(float(y), 3)] for x, y in desk],
            "holes_desk": [[round(float(x), 3), round(float(y), 3)] for x, y in holes],
            "hole_loo_mm": [round(float(v), 3) for v in loo], "hole_gate_mm": round(gate, 3),
            "rms_mm": round(spacing["rms_mm"], 2), "pitch_mm": round(spacing["pitch_mm"], 2),
            "column_mm": round(spacing["column_mm"], 2)}


CAMERA_POSE_FILE = ROOT / "data" / "raw" / "camera_pose_20261021.json"  # 格子で合わせたカメラ（机の座標）
# 机の座標 → 腕の座標。2026-10-30 に、新しい爪で合わせ直したものにした（10-21 の合わせは、10-22 に旋回の
# 取り付けがすべって付け直す前のもので、今の腕とは上から見た向きが 2.8° 違う。docs/decisions.md）
CAMERA_ARM_FILE = ROOT / "data" / "raw" / "camera_arm_20261030_1408.json"


def desk_camera(image: np.ndarray, reference: dict | None = None) -> dict:
    """この写真に写った机の目印から、カメラの位置と向きを求め直す（レンズは格子で合わせたまま）。カメラは時間と
    ともに少し動くので、測る写真ごとに求め直す。reference は格子で合わせたカメラ（既定は CAMERA_POSE_FILE）。

    記録した目印が全部写っていなければ止まる。1 枚ずつ、ほかの目印で求め直したカメラで置いた位置が、記録した
    位置から MARKER_AGREE_MM を超えてずれていても止まる（目印が動いた・はがれた・読み違えた）。"""
    reference = reference or json.loads(CAMERA_POSE_FILE.read_text(encoding="utf-8"))
    seen = camera_calib.find_markers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    missing = sorted(set(reference["markers_mm"]) - {str(key) for key in seen})
    if missing:
        raise SystemExit(f"机の目印 {'、'.join(missing)} 番が見えません。上の物をどけてください（目印は "
                         "1 枚ずつ、ほかの目印で確かめるので、全部要る）")
    offsets = camera_calib.marker_agreement(reference, seen)
    worst = max(offsets, key=offsets.get)
    if offsets[worst] > MARKER_AGREE_MM:
        # 1 枚が動くと、それを含む 3 枚で求めたカメラも狂うので、いちばんずれて見える目印が動いたとは限らない
        raise SystemExit(f"机の目印が、互いに合いません。1 枚ずつ、ほかの目印から見た位置が、記録から最大 "
                         f"{offsets[worst]:.2f} mm（{worst} 番）ずれています（許すのは {MARKER_AGREE_MM} "
                         "mm）。目印が動いたか、はがれかけていないかを見てください")
    known = {key: corners for key, corners in seen.items() if str(key) in reference["markers_mm"]}
    return {**camera_calib.repose(reference, known),
            "marker_offsets_mm": {str(key): round(value, 3) for key, value in sorted(offsets.items())}}


def locate_rack_fit(image: np.ndarray, fit: dict, name: str) -> dict:
    """棚の穴を机の座標で見つけて番号を振り（desk_camera、locate_rack）、scripts/camera_arm_fit.py の変換
    （fit。ファイルの名前は name）で腕のモデルの座標に直す。腕が狙うのは holes（25 穴の並び）。"""
    camera = desk_camera(image)
    found = locate_rack(image, camera)
    rotation = np.array(fit["desk_to_arm"]["rotation"])
    shift = np.array(fit["desk_to_arm"]["shift"])

    def to_arm_frame(points) -> np.ndarray:
        points = np.asarray(points, np.float64)
        return np.column_stack([points, np.full(len(points), RACK_TOP_MM)]) @ rotation.T + shift

    seen, holes = to_arm_frame(found["seen_desk"]), to_arm_frame(found["holes_desk"])[:, :2]
    along = holes[1] - holes[0]  # 同じ列の隣の穴（列の向き）
    return {**found, "camera": name, "desk_camera": CAMERA_POSE_FILE.name,
            "marker_offsets_mm": camera["marker_offsets_mm"], "repose_rms_px": camera["repose_rms_px"],
            "centre": [round(float(v), 2) for v in holes.mean(axis=0)],
            "angle_deg": round(math.degrees(math.atan2(along[1], along[0])), 3),
            "seen_arm": [[round(float(f), 3), round(float(left), 3)] for f, left, _ in seen],
            "plate_in_arm_mm": round(float(seen[:, 2].mean()), 1),
            "holes": [[round(float(f), 2), round(float(left), 2)] for f, left in holes], "filled": []}


def rack_state() -> dict:
    """いちばん新しく保存した棚の位置と、チューブを立てた穴。なければ、または今の読み方（机の座標で番号を振り、
    穴を 1 つずつ確かめる。2026-10-27 から）より前の記録か、別の格子のカメラで読んだ記録なら、やり方を示して
    止まる（読み方の違う記録を、知らずに使わない）。"""
    files = sorted((ROOT / "data" / "raw").glob("rack_[0-9]*.json"))
    if not files:
        raise SystemExit("棚の位置がまだありません。棚を空にして、"
                         "scripts/pick_tube.py --locate-rack を実行してください")
    state = {**json.loads(files[-1].read_text(encoding="utf-8")), "path": str(files[-1])}
    if "hole_loo_mm" not in state or state.get("desk_camera") != CAMERA_POSE_FILE.name:
        raise SystemExit(f"{files[-1].name} は、今の読み方より前の記録か、別のカメラで読んだ記録です。"
                         "棚を空にして、scripts/pick_tube.py --locate-rack で読み直してください")
    return state


def rack_shift(saved: dict, now: dict) -> float:
    """保存した棚の読みと、今の写真の読み（どちらも locate_rack の形）とで、25 穴の並び（机の座標）が
    いちばん大きく動いた量[mm]。カメラは写真ごとに机の目印で求め直してあるので、カメラが動いても、
    棚が動いた分だけが出る（腕の座標は使わない）。"""
    return float(np.linalg.norm(np.array(now["holes_desk"]) - np.array(saved["holes_desk"]), axis=1).max())


def rack_still(saved: dict, image: np.ndarray) -> float:
    """この写真で棚を読み直し、保存した読み（saved）から 25 穴の並びが CAMERA_SHARE_MM を超えて動いていれば
    止まる（読んだあとに棚に触れた、置き直した。保存した位置のまま狙うと、動いた分だけ外れる）。読み直せない
    とき（立てたチューブが穴を隠す、腕が棚や目印を隠す）も、確かめられないので止まる。戻り値は動いた量[mm]。"""
    try:
        now = locate_rack(image, desk_camera(image))
    except SystemExit as stop:
        raise SystemExit(f"棚が読んだときのままか、確かめられません：{stop}") from None
    moved = rack_shift(saved, now)
    if moved > CAMERA_SHARE_MM:
        raise SystemExit(f"棚が、読んだとき（{Path(saved.get('path', '')).name}）から最大 {moved:.2f} mm "
                         f"動いています（許すのは {CAMERA_SHARE_MM} mm）。棚を空にして --locate-rack で"
                         "読み直してください")
    print(f"== 棚は、読んだときから最大 {moved:.2f} mm（許すのは {CAMERA_SHARE_MM} mm）")
    return moved


def save_rack(state: dict, path: Path | None = None) -> Path:
    path = path or ROOT / "data" / "raw" / f"rack_{datetime.now():%Y%m%d_%H%M}.json"
    body = {key: value for key, value in state.items() if key != "path"}
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def _held_axis(forward: float, left: float, height: float, roll: float, pitch: float,
               model, data) -> tuple[np.ndarray, np.ndarray, float]:
    """先端をここに置き、工具をこの傾き・ひねりにしたとき：持ったチューブの軸の向き（爪の回る軸。単位ベクトル）、
    軸の上の、つかんでいる所の点（腕の座標 mm、高さは机から）、逆運動学の残差。"""
    import mujoco
    from arm import JOINTS, PAN_AXIS_X, TABLE_Z, solve_ik

    data.qpos[model.joint("wrist_roll").qposadr] = math.radians(roll)
    angles, error = solve_ik(model, data, [PAN_AXIS_X + forward, left, TABLE_Z + height], pitch_deg=pitch)
    for name, angle in zip(JOINTS, angles, strict=True):
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    mujoco.mj_forward(model, data)
    axis, held = _held_from_qpos(model, data)
    return axis, held, float(error)


def _held_from_qpos(model, data) -> tuple[np.ndarray, np.ndarray]:
    """モデルの今の姿勢で：持ったチューブの軸の向き（爪の回る軸）と、軸の上のつかんでいる所の点
    （腕の座標 mm）。"""
    from arm import PAN_AXIS_X, TABLE_Z

    axis = data.xmat[model.body("gripper").id].reshape(3, 3)[:, 1].copy()
    tip = data.site("gripperframe").xpos * 1000
    jaw = data.xpos[model.body("moving_jaw_so101_v1").id] * 1000 - tip
    side = jaw - (jaw @ axis) * axis
    held = tip + side / np.linalg.norm(side) * HELD_OFFSET_MM
    return axis, held - np.array([PAN_AXIS_X, 0.0, TABLE_Z])


# 持ったチューブの先の円すい（定規の値。RACK_RELEASE_DEPTH_MM の説明と同じ）：先の太さ 6.5 mm から、17 mm 上で
# 胴の 28 mm になる
CONE_TIP_RADIUS_MM, CONE_LENGTH_MM = 3.25, 17.0


def held_tube_spheres(model, data, shift: float, cap_up: float) -> tuple[np.ndarray, np.ndarray]:
    """モデルの今の姿勢で、持ったチューブを 40 個の球の並びで表す。戻り値は中心（腕の座標 mm）と半径[mm]。

    先の円すいは測った寸法で細くし、そこから上は蓋の太さ（TUBE_RADIUS_MM）で見る（胴は 3.5 mm 細いが、
    蓋の長さを測っていないので、上はまとめて太いほうにする）。shift は、つかんだ所の真ん中から蓋の側への
    ずれ。cap_up は、爪の回る軸（_held_from_qpos の軸）のどちら向きに蓋があるか（+1 か -1）。"""
    axis, held = _held_from_qpos(model, data)
    up = cap_up * axis
    tip = held - up * _grip_from_tip(shift)
    along = np.linspace(0.0, TUBE_LENGTH_MM, 40)
    cone = CONE_TIP_RADIUS_MM + (BODY_RADIUS_MM - CONE_TIP_RADIUS_MM) * along / CONE_LENGTH_MM
    radius = np.where(along < CONE_LENGTH_MM, cone, TUBE_RADIUS_MM)
    return tip + along[:, None] * up, radius


def held_from_raw(raw: dict[int, int], model, data) -> tuple[np.ndarray, np.ndarray]:
    """関節の読み（生値）から：持ったチューブの軸の上向きの単位ベクトルと、つかんでいる所の点
    （腕の座標 mm）。"""
    import mujoco
    from safe_move import raw_to_angles

    for name, angle in raw_to_angles(raw).items():
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    mujoco.mj_forward(model, data)
    axis, held = _held_from_qpos(model, data)
    return (axis if axis[2] > 0 else -axis), held


def _grip_from_tip(shift: float) -> float:
    """チューブの先から、つかむ所までの距離[mm]。shift は、真ん中から蓋の側へのずれ。"""
    return TUBE_LENGTH_MM - CAP_TO_CENTRE_MM - 6.5 + shift


def find_cap_top(image: np.ndarray, expected: np.ndarray) -> tuple[float, float] | None:
    """見込みの所（腕の座標の 3 次元の点）の近くに写った蓋の上の円を探し、その中心を、見込みと同じ高さの
    点として腕の座標（前、左）に直す。棚の青い板の上では蓋を色で分けにくいので、形（大きさの決まった円）で探す。

    見込みから RACK_LOOK_MAX_MM の内で、いちばん強い円（縁の点がいちばん多くそろった円）を採る。なければ
    None。2026-10-14 の写真（棚に傾いて立った蓋、高さ 121 mm）では、蓋の外形に合った（しきい値 20 では
    見つからず、15 で見つかった）。空の棚の写真 2 枚では、何も採らなかった。
    """
    pixel = camera_align.project(np.array([expected], float), camera())[0]
    height = float(expected[2])
    per_px = float(np.linalg.norm(np.subtract(to_arm((pixel[0] + 10, pixel[1]), height),
                                              to_arm((pixel[0], pixel[1]), height)))) / 10
    radius = TUBE_RADIUS_MM / per_px
    reach = RACK_LOOK_MAX_MM / per_px + radius
    rows, cols = image.shape[:2]
    x0, y0 = max(0, int(pixel[0] - reach)), max(0, int(pixel[1] - reach))
    x1, y1 = min(cols, int(pixel[0] + reach)), min(rows, int(pixel[1] + reach))
    if min(x1 - x0, y1 - y0) < 2 * radius:
        return None
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1.5)
    circles = cv2.HoughCircles(gray[y0:y1, x0:x1], cv2.HOUGH_GRADIENT, dp=1, minDist=radius, param1=80,
                               param2=15, minRadius=int(radius * 0.85), maxRadius=int(radius * 1.15) + 1)
    for cx, cy, _ in [] if circles is None else circles[0]:  # 強い順に並んでいる
        found = to_arm((float(cx) + x0, float(cy) + y0), height)
        if math.hypot(found[0] - expected[0], found[1] - expected[1]) <= RACK_LOOK_MAX_MM:
            return found
    return None


def rack_plan(hole: tuple[float, float], roll: float, shift: float, model, data,
              depth: float | None = None) -> dict:
    """この穴にチューブを立てるときの、先端の位置と、工具の傾き・ひねり。

    工具を水平（傾き 90°）にしてひねり ±90° にしても、モデルでは持ったチューブが縦から 2.8° 傾く
    （2026-10-08 の実機の見積もり「約 4°」に近い）。そこで、傾きとひねりを少しずつ変えて、チューブが
    縦になる所を探す（逆運動学が工具の傾きの角度を合わせるので、届く穴では縦に合う。モデル）。そのうえで、
    下ろし終わった姿勢で、チューブの軸が上の板の高さで穴の中心を通るように先端を置く（チューブが縦なので、
    穴の真上から下ろす間も、上の板の高さでの軸の位置は変わらない）。
    shift は、つかんだ所の、真ん中から蓋の側へのずれ[mm]。depth を渡すと、チューブの先を上の板の上面から
    その深さ[mm]まで下ろした所で放すときの姿勢（放すやり方。RACK_RELEASE_DEPTH_MM）。渡さなければ、底まで
    差し込んだ姿勢。どちらも height が下ろし終わりの先端の高さ。
    """
    grip = _grip_from_tip(shift)
    # 下ろし終わりの先端の高さ：底まで差し込んだ所か、先を上の板から depth だけ下ろした所
    seated = RACK_SEATED_TIP_MM + grip if depth is None else RACK_TOP_MM - depth + grip
    above = RACK_TOP_MM + RACK_ABOVE_MM + grip  # 穴の真上で待つときの先端の高さ
    target = np.array(hole, float)
    radial = target / np.linalg.norm(target)
    tangent = np.array([-radial[1], radial[0]])
    tip, pitch = target.copy(), 90.0
    for _ in range(6):
        axis, held, _ = _held_axis(float(tip[0]), float(tip[1]), seated, roll, pitch, model, data)
        up = axis if axis[2] > 0 else -axis
        lean = np.array([up[:2] @ radial, up[:2] @ tangent])  # 縦からの傾き（外向き、横向き）
        # 傾き・ひねりを少し変えたときの、傾きの変わり方を数値で出して、縦に合わせる
        columns = []
        for dp, dr in ((0.5, 0.0), (0.0, 0.5)):
            changed, _, _ = _held_axis(float(tip[0]), float(tip[1]), seated, roll + dr, pitch + dp,
                                       model, data)
            changed = changed if changed[2] > 0 else -changed
            columns.append((np.array([changed[:2] @ radial, changed[:2] @ tangent]) - lean) / 0.5)
        step = np.linalg.lstsq(np.column_stack(columns), -lean, rcond=None)[0]
        pitch, roll = pitch + float(step[0]), roll + float(step[1])
        crossing = held + up * ((RACK_TOP_MM - held[2]) / up[2])  # 軸が、上の板の高さを通る所
        tip = tip + (target - crossing[:2])
    for _ in range(3):  # 傾きとひねりを決めたあとで、位置だけもう一度合わせる
        axis, held, error = _held_axis(float(tip[0]), float(tip[1]), seated, roll, pitch, model, data)
        up = axis if axis[2] > 0 else -axis
        tip = tip + (target - (held + up * ((RACK_TOP_MM - held[2]) / up[2]))[:2])
    axis, held, error = _held_axis(float(tip[0]), float(tip[1]), seated, roll, pitch, model, data)
    jaw_side = held[:2] - tip  # 先端から見た、チューブ（動く爪の側）
    approach = tip - radial * RACK_APPROACH_MM
    # 傾きとひねりは丸めない（このまま計画に渡す。丸めると、lean_deg が渡す姿勢の値でなくなる）
    return {"forward": float(tip[0]), "left": float(tip[1]), "roll": float(roll), "pitch": float(pitch),
            "height": seated, "above": above, "approach": (float(approach[0]), float(approach[1])),
            "away": tuple(float(v) for v in -jaw_side / np.linalg.norm(jaw_side) * RACK_AWAY_MM),
            "hole": [float(v) for v in hole],
            "lean_deg": math.degrees(math.acos(min(1.0, abs(float(axis[2]))))),
            "residual_mm": error}


def taught_place(place: dict, row: dict, model, data) -> dict:
    """棚の計画（rack_plan の結果）の放す所を、jog で教えた姿勢（scripts/jog.py の記録の行 row の
    関節の読み）に置き換える。

    教えた姿勢の工具の先端の位置と高さ、工具の傾き、手首のひねりを、そのまま狙いにする（逆運動学の答えは 1 つ
    なので、計画どおりに動けば、教えた関節の角度に戻る）。穴の真上で待つ高さ（above）は計画のまま。離れる向き
    （away）は、教えた姿勢で出し直す。
    """
    import mujoco
    from arm import JOINTS, PAN_AXIS_X, TABLE_Z, tool_pitch
    from safe_move import raw_to_angles

    named = raw_to_angles({sid: int(row[f"raw{sid}"]) for sid in range(1, 7)})
    pitch = tool_pitch(model, data, [named[name] for name in JOINTS])
    for name, angle in named.items():
        data.qpos[model.joint(name).qposadr] = math.radians(angle)
    mujoco.mj_forward(model, data)
    tip = data.site("gripperframe").xpos * 1000 - np.array([PAN_AXIS_X, 0.0, TABLE_Z])
    axis, held = _held_from_qpos(model, data)
    jaw_side = held[:2] - tip[:2]
    return {**place, "forward": float(tip[0]), "left": float(tip[1]), "height": float(tip[2]),
            "pitch": float(pitch), "roll": float(named["wrist_roll"]),
            "approach": (float(tip[0]), float(tip[1])),
            "away": tuple(float(v) for v in -jaw_side / np.linalg.norm(jaw_side) * RACK_AWAY_MM),
            "lean_deg": math.degrees(math.acos(min(1.0, abs(float(axis[2]))))), "residual_mm": 0.0,
            "taught": row["measured_at"]}


def plate_top() -> float:
    """上の板の上面の高さ（机から mm）。腕の計算（held_from_raw、_held_axis）は高さを机からの値で返すので
    （TABLE_Z を引いてある）、差し込む計画（rack_plan）も、ジョグと教える道具も、これと比べる。

    カメラと腕の変換が出す上の板の高さ（棚の記録の plate_in_arm_mm）は使わない。変換は、蓋の目印の点を
    腕の計算に合わせて作ったので、腕の計算のずれを含み、同じ机からの高さで 26 mm 食い違う（2026-10-26 の棚で
    28.8 mm）。どちらが本当に近いかは、差し込む高さを含めて合わせ直すまで分からない。"""
    return RACK_TOP_MM


def rack_hole(state: dict, roll: float, shift: float, model, data, only: int | None = None,
              depth: float | None = None) -> dict | None:
    """立てに行く穴。空いていて、チューブの立った穴から RACK_NEIGHBOUR_MM 以上離れ、縦に持ったまま
    穴の上から下ろし終わり（底、または depth を渡せば放す深さ。rack_plan）まで届く穴のうち、旋回軸からいちばん
    遠いもの（立てたチューブの上を通らずに済むように、外側から詰める）。only（0 始まりの番号）を渡すと、その穴
    だけを調べる。"""
    filled = [np.array(state["holes"][k]) for k in state["filled"]]
    candidates = []
    for k, hole in enumerate(state["holes"]):
        crowded = any(np.linalg.norm(np.array(hole) - other) < RACK_NEIGHBOUR_MM for other in filled)
        if k in state["filled"] or crowded or (only is not None and k != only):
            continue
        candidates.append((math.hypot(*hole), k, hole))
    for _, k, hole in sorted(candidates, reverse=True):
        placed = rack_plan(tuple(hole), roll, shift, model, data, depth)
        twist, tilt = placed["roll"], placed["pitch"]
        if placed["lean_deg"] > RACK_LEAN_DEG or placed["residual_mm"] > 1.0:  # 縦にできない、または届かない
            continue
        tilt_ok = all(reachable_upright(placed["forward"], placed["left"], height, twist, model, data, tilt)
                      for height in (placed["height"], placed["above"], RACK_APPROACH_HEIGHT))
        waiting = [reachable_upright(*point, RACK_APPROACH_HEIGHT, twist, model, data, tilt)
                   for point in (placed["approach"], RACK_TILT_POINT)]
        if tilt_ok and all(waiting):
            return {**placed, "index": k}
    return None


def reachable_upright(forward: float, left: float, height: float, roll: float, model, data,
                      pitch: float = 90.0) -> bool:
    """工具を外へ水平に向けて、先端をここに置けるか。関節は、安全検査の範囲より 50 カウント内側に収める。"""
    import pick_place_run as runner
    from arm import PAN_AXIS_X, TABLE_Z, solve_ik
    from safe_move import RANGES

    runner.set_roll(model, data, roll)
    angles, error = solve_ik(model, data, [PAN_AXIS_X + forward, left, TABLE_Z + height], pitch_deg=pitch)
    raw = runner.to_raw(angles, GRIP_CLOSE, roll)
    inside = all(RANGES[str(j)]["min"] + 150 <= raw[j] <= RANGES[str(j)]["max"] - 150
                 for j in (1, 2, 3, 4, 5))
    return error < 1.5 and inside


def save_look(image: np.ndarray, phase: str) -> str:
    """見るたびに撮った写真を、リポジトリの外（LOOKS）に残す。記録の表には、このファイルの名前を書く。"""
    now = datetime.now()
    folder = LOOKS / f"{now:%Y%m%d}"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{now:%H%M%S}_{phase}.jpg"
    cv2.imwrite(str(folder / name), image)
    return name


def plan_push(tube: dict, others: list[dict], distance: float, model, data) -> dict | None:
    """チューブを、軸に直角な向きへ distance[mm] 押す計画。押せる側がなければ None。

    爪を閉じた先を指にして、チューブの横（軸から PUSH_START_MM）に下ろし、チューブのほうへ水平に動かす。
    指は爪の軸をチューブと平行にして当てる（面で押すので、回りにくい）。
    押す向きは、ほかのチューブから離れるほうを選ぶ。指を下ろす所と、押した先にほかのチューブがある側は選ばない。
    """
    axis = np.array([math.cos(tube["yaw"]), math.sin(tube["yaw"])])
    normal = np.array([-axis[1], axis[0]])
    middle = np.array([tube["forward"], tube["left"]])
    choices = []
    for side in (1, -1):  # 指を下ろす側。押す向きはその反対
        start = middle + normal * side * PUSH_START_MM
        end = middle - normal * side * (distance - PUSH_CONTACT_MM)
        landing_free = all(_to_segment(start, *_ends(o)) > TUBE_RADIUS_MM + PUSH_FINGER_MM for o in others)
        cap_end, tip_end = _ends(tube)
        path_free = all(
            _to_segment(tip_end + (cap_end - tip_end) * place - normal * side * moved, *_ends(o))
            > 2 * TUBE_RADIUS_MM + JAW_CLEAR_MM
            for o in others for place in np.linspace(0.0, 1.0, 9)
            for moved in np.arange(0.0, distance + 11.0, 10.0))
        if not (landing_free and path_free):
            continue
        after = middle - normal * side * distance
        nearest = min((float(np.linalg.norm(after - np.array([o["forward"], o["left"]]))) for o in others),
                      default=0.0)
        choices.append((nearest, side, start, end))
    if not choices:
        return None
    _, side, start, end = max(choices)
    options = grasp_options(start[0], start[1], tube["yaw"], model, data)
    if not options:
        return None
    reach = max(math.hypot(*start), math.hypot(*end))
    if tilt_for(reach) > 0:
        return None  # 工具を傾けないと届かない所では、まだ押さない
    return {"tube_forward": tube["forward"], "tube_left": tube["left"],
            "tube_yaw_deg": math.degrees(tube["yaw"]), "tube_sides": tube.get("sides", ""),
            "start": (float(start[0]), float(start[1])),
            "end": (float(end[0]), float(end[1])), "roll": min(options, key=lambda o: abs(o["roll"]))["roll"],
            "height": grasp_height(reach), "distance": math.hypot(*start)}


def push_command(chosen: dict, run: bool) -> list[str]:
    """scripts/pick_place_run.py に渡す引数（押す動き）。"""
    args = [sys.executable, str(ROOT / "scripts" / "pick_place_run.py"), "--smooth", "--directional",
            "--tag", "pushtube", "--push", *(f"{v:.1f}" for v in (*chosen["start"], *chosen["end"])),
            "--standby", str(STANDBY[0]), str(STANDBY[1]), "--standby-height", str(STANDBY_HEIGHT),
            "--roll", str(chosen["roll"]), "--clear", str(CLEAR_HEIGHT), "--grasp", f"{chosen['height']:.1f}",
            "--close", str(GRIP_CLOSE), "--auto-pace", "--floor", "8"]
    return args + (["--run"] if run else [])


# 模倣学習の生記録（リポジトリの外。部屋が写るので外へ出さない）
RECORD_ROOT = Path.home() / "so101-il-data" / "raw"
# --record のとき：{"folder": フォルダ, "server": カメラ係, "frames": 画像を残している最中か}
RECORD: dict = {}
# 固定した待機から始めるとき（--policy-start）の、開始の姿勢（2026-11-16。docs/decisions.md）。
# pick_place_run --start-pose に渡す
START_POSE_FILE = ROOT / "data" / "raw" / "start_pose_20261116.json"
START_READS, START_STEADY = 5, 3  # 始める前に続けて読む回数と、その最大と最小の差の上限[カウント]（仮の値）
START_TUBE_MM, START_TUBE_DEG = 3.0, 2.0  # 始める前に見直したチューブが、計画から動いていてよい量（仮の値）


def code_identity() -> dict:
    """実行したコードの版。git の HEAD と未コミットの変更の有無、
    使ったファイルの SHA-256（変更があっても区別できる）。"""
    import episode_log as el

    names = ("pick_tube.py", "pick_place_run.py", "trajectory.py", "safe_move.py", "leave_rack.py",
             "camera_record.py", "episode_log.py", "camera_lock.py", "camera_align.py", "hole_map.py",
             "arm.py", "repeatability.py", "upright_look.py")
    files = {name: el.sha256(ROOT / "scripts" / name) for name in names if (ROOT / "scripts" / name).exists()}
    home = Path.home() / "trajectory.py"  # pick_place_run.py が実際に呼ぶのは、ホームのこれ
    if home.exists():
        files["~/trajectory.py"] = el.sha256(home)

    def git(*words: str) -> str | None:
        try:
            done = subprocess.run(["git", "-C", str(ROOT), *words], capture_output=True, text=True,
                                  timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    status = git("status", "--porcelain")
    return {"git_head": git("rev-parse", "HEAD"), "git_dirty": None if status is None else bool(status),
            "files_sha256": files}


def rack_identity(rack: dict) -> dict:
    """棚の記録と、使った校正のファイル（名前と SHA-256）。"""
    import episode_log as el
    from safe_move import MAPPING_PATH, RANGES_PATH

    raw = ROOT / "data" / "raw"
    files = {MAPPING_PATH.name: el.sha256(MAPPING_PATH), RANGES_PATH.name: el.sha256(RANGES_PATH)}
    for key in ("camera", "desk_camera"):
        name = rack.get(key)
        if name and (raw / name).exists():
            files[name] = el.sha256(raw / name)
    path = Path(rack["path"])
    return {"rack_record": {"path": path.name, "sha256": el.sha256(path), "holes": len(rack["holes"])},
            "calibration_revision": files}


def start_recording(run: str, args) -> None:
    """--record：未完了の meta.json を作り、カメラ係を起動する
    （最初に撮るより前。camera_lock が中継から撮るように）。"""
    import camera_record
    import episode_log as el

    folder = el.create_episode(RECORD_ROOT, f"{datetime.now():%Y%m%d}_{run}", {
        "condition_id": args.condition, "split": args.data_split, "method": "rule_based",
        "purpose": args.purpose,
        "hole_id": args.hole, "execution_mode": "continuous", "start_ns": None, "end_ns": None,
        "code_revision": code_identity(), "command": sys.argv[1:],
        "retreat_recorded": "画像だけ（戻りの狙い・送った指令・関節は v1 では残さない）"})
    RECORD.update(folder=folder, frames=False, stage="setup")
    atexit.register(finish_recording)  # 途中で止まっても、カメラ係を止めて meta を締める
    RECORD["server"] = camera_record.start_server(max_seconds=1800)
    print(f"== 記録：{folder}（カメラ係を起動しました。撮るのは中継から）", flush=True)


def note_recording(**fields) -> None:
    if RECORD:
        import episode_log as el

        el.update_meta(RECORD["folder"], **fields)


def recording_stage(name: str) -> None:
    """今どの段階か（止まったときの meta の stop_stage。語彙は episode_log.STOP_STAGES）。"""
    if RECORD:
        RECORD["stage"] = name


def stop_fields(meta: dict, stage: str) -> dict:
    """締めるときに足す、止まった段階（stop_stage）と結果。送った狙いの数と戻りの結果から決める。

    戻れた回は止まっていない（null）。戻りで止まった回、放すまで流したのに戻りの結果がない回は retreat。
    途中まで送った回は policy。1 つも送らずに止まった回は、そのときの段階（setup か plan）。"""
    sent = (meta.get("stream_result") or {}).get("targets_sent") or 0
    retreat = meta.get("retreat_outcome", "unknown")
    if retreat == "success":
        return {"stop_stage": None}
    if retreat == "failed":
        return {"stop_stage": "retreat"}
    if sent and sent == meta.get("targets_planned"):
        return {"stop_stage": "retreat",
                "retreat_outcome": "not_attempted" if retreat == "unknown" else retreat}
    if sent:
        stage = "policy"
    elif stage == "policy":
        stage = "plan"  # 記録の区間に入る前（経路の検査など）で止まった
    out = {"stop_stage": stage, "retreat_outcome": "not_attempted"}
    if meta.get("policy_outcome") == "unknown":
        out["policy_outcome"] = "stopped"
    if not sent and not meta.get("reason"):
        out["reason"] = "方策の区間を流す前に止まった（端末の出力を見る）"
    return out


def _plain(value):
    """numpy の数を、JSON に書ける数にする。"""
    return value.item() if isinstance(value, np.generic) else value


def teacher_record(chosen: dict, looks: dict, found: int) -> dict:
    """教師（今のルールベース）が、どのチューブをどう持つと決めたか（meta の teacher_plan）。"""
    keys = ("forward", "left", "roll", "tilt", "height", "shift", "side", "jaw_off_deg", "trouble",
            "distance")
    return {"tube": {"forward": _plain(chosen["tube_forward"]), "left": _plain(chosen["tube_left"]),
                     "yaw_deg": _plain(chosen["tube_yaw_deg"]), "sides": chosen.get("tube_sides", "")},
            "grasp": {key: _plain(chosen.get(key)) for key in keys}, "looks": dict(looks),
            "tubes_found": found}


def placement_record(condition: str, planned, chosen: dict) -> dict:
    """置いた条件（meta の placement）：条件の名前、計画の値（--placement。なければ null）、
    検出した値、その差。"""
    detected = {"forward": _plain(chosen["tube_forward"]), "left": _plain(chosen["tube_left"]),
                "yaw_deg": _plain(chosen["tube_yaw_deg"])}
    out = {"condition_id": condition, "planned": None, "detected": detected, "difference": None}
    if planned is not None:
        forward, left, yaw = (float(value) for value in planned)
        out["planned"] = {"forward": forward, "left": left, "yaw_deg": yaw}
        out["difference"] = {"forward": detected["forward"] - forward, "left": detected["left"] - left,
                             "yaw_deg": (detected["yaw_deg"] - yaw + 180.0) % 360.0 - 180.0}
    return out


def brightness_action(seen: float, matched: bool, recording: bool) -> str:
    """机の基準の所の明るさ seen を見て、どうするか。ok＝そのまま。match＝この実行で 1 回だけゲインを
    合わせ直す。stop＝合わせ直したのに外れている。stop_record＝記録の回なので、合わせ直さずに止める
    （ゲインが回ごとに変わると撮り方の違う回が混ざり、学習側の照合でも別の設定として拒否される）。"""
    import camera_lock

    if abs(seen - camera_lock.REFERENCE_V) <= camera_lock.REFERENCE_TOLERANCE:
        return "ok"
    if recording:
        return "stop_record"
    return "stop" if matched else "match"


def start_pose_values() -> tuple[dict[int, int], dict[int, int]]:
    """開始の姿勢のファイルの、6 値と許容幅[カウント]。"""
    data = json.loads(START_POSE_FILE.read_text(encoding="utf-8"))
    return ({int(sid): int(value) for sid, value in data["raw"].items()},
            {int(sid): int(value) for sid, value in data["tolerance"].items()})


def start_problems(reads: list[dict[int, int]], start: dict[int, int], tolerance: dict[int, int],
                   tube: dict | None, planned: dict) -> tuple[list[str], dict]:
    """始める前の確かめ（固定した待機）。reads は続けて読んだ関節、tube は開始の写真で見直したチューブ
    （in_arm の形。見えなければ None）、planned は計画に使った持ち方（chosen）。
    戻り値は、止める理由の並び（空なら始めてよい）と、記録に残す値。"""
    mean = {sid: sum(read[sid] for read in reads) / len(reads) for sid in start}
    spread = {sid: max(read[sid] for read in reads) - min(read[sid] for read in reads) for sid in start}
    off = {sid: mean[sid] - start[sid] for sid in start}
    problems = []
    far = {sid: round(value, 1) for sid, value in off.items() if abs(value) > tolerance.get(sid, 12)}
    if far:
        problems.append(f"開始の姿勢から外れている（{far} カウント）")
    shaky = {sid: value for sid, value in spread.items() if value > START_STEADY}
    if shaky:
        problems.append(f"読みが落ち着いていない（{shaky} カウント）")
    record = {"reads": len(reads), "mean_raw": {str(k): round(v, 1) for k, v in mean.items()},
              "spread": {str(k): v for k, v in spread.items()},
              "offset": {str(k): round(v, 1) for k, v in off.items()},
              "tube": None, "tube_difference": None}
    if tube is None:
        problems.append("開始の写真で、チューブが見つからない")
    else:
        moved = math.hypot(tube["forward"] - planned["tube_forward"], tube["left"] - planned["tube_left"])
        turned = (math.degrees(tube["yaw"]) - planned["tube_yaw_deg"] + 180.0) % 360.0 - 180.0
        record["tube"] = {"forward": round(float(tube["forward"]), 2), "left": round(float(tube["left"]), 2),
                          "yaw_deg": round(math.degrees(float(tube["yaw"])), 2)}
        record["tube_difference"] = {"moved_mm": round(float(moved), 2),
                                     "turned_deg": round(float(turned), 2)}
        if moved > START_TUBE_MM or abs(turned) > START_TUBE_DEG:
            problems.append(f"チューブが、計画のときから動いている（{moved:.1f} mm、{turned:+.1f}°）")
    record["problems"] = problems
    return problems, record


def go_start(rack: dict) -> tuple[dict, Path]:
    """準備（記録の外）：pick_place_run --go-start で、手前の点を通って固定した待機へ入り、
    摩擦の補正が落ち着くまで止まる。戻り値は、meta の prep に残すものと、
    終わりの補正の状態のファイル（本体の流れに渡す）。"""
    folder = RECORD["folder"] if RECORD else Path("/tmp")
    state = folder / "prep_state.json"
    began = time.monotonic_ns()
    call([sys.executable, str(ROOT / "scripts" / "pick_place_run.py"), "--go-start",
          "--start-pose", str(START_POSE_FILE), "--state-out", str(state), "--directional",
          "--speed", str(SPEED), "--floor", "8",
          "--obstacles", json.dumps(rack_obstacles(rack), ensure_ascii=False), "--run"])
    ended = time.monotonic_ns()
    data = json.loads(state.read_text(encoding="utf-8"))
    return ({"start_ns": began, "end_ns": ended, "state_file": state.name, "holds": data.get("holds"),
             "last_command": data.get("last_command"), "current": data.get("current"),
             "elapsed_s": data.get("elapsed_s"), "late_steps": data.get("late_steps")}, state)


def start_check(chosen: dict) -> dict:
    """始める前の確かめ（固定した待機）：関節を続けて読み、開始の写真でチューブを見直す。外れていたら止める。"""
    import safe_move

    safe_move.ON_PI = ON_PI
    start, tolerance = start_pose_values()
    reads = []
    for _ in range(START_READS):
        reads.append(safe_move.read_raw())
        time.sleep(0.06)
    image = camera_lock.measuring_frame()
    seen = [in_arm(tube) for tube in find_tubes(image)]
    tube = min(seen, default=None, key=lambda t: math.hypot(t["forward"] - chosen["tube_forward"],
                                                            t["left"] - chosen["tube_left"]))
    problems, record = start_problems(reads, start, tolerance, tube, chosen)
    record["look"] = save_look(image, "rack_start")
    note_recording(start_check=record)
    if problems:
        raise SystemExit("始める前の確かめで止めました：" + "；".join(problems))
    print(f"== 始める前の確かめ：開始の姿勢との差 {record['offset']}、チューブ {record['tube_difference']}")
    return record


def recording_frames(on: bool) -> None:
    """画像を残し始める／やめる（中継は続ける）。"""
    import urllib.parse

    import camera_record

    if not RECORD or RECORD.get("frames") == on or "server" not in RECORD:
        return
    if on:
        info = camera_record.request(f"/start?dir={urllib.parse.quote(str(RECORD['folder']))}&camera_id=top")
        note_recording(start_ns=time.monotonic_ns(), cameras={"top": info})
    else:
        note_recording(camera_stop=camera_record.request("/stop", timeout=40))
    RECORD["frames"] = on


def finish_recording() -> None:
    """終わるとき（途中で止まっても）：画像の記録を閉じ、カメラ係を止め、meta を締める。"""
    import camera_record
    import episode_log as el

    if not RECORD or RECORD.get("finished"):
        return
    RECORD["finished"] = True
    folder = RECORD["folder"]
    try:
        recording_frames(False)
    except OSError as failure:
        note_recording(camera_stop={"error": str(failure)})
    log = camera_record.stop_server(RECORD["server"]) if "server" in RECORD else ""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    files = ("targets.csv", "sent.csv", "joints.csv", "frames.csv")
    fields = {"end_ns": time.monotonic_ns(), "camera_log": log.strip()[-500:],
              "recording_complete": all((folder / name).exists() for name in files)
              and bool(meta.get("camera_stop")) and "error" not in meta.get("camera_stop", {})}
    fields.update(stop_fields(meta, RECORD.get("stage", "setup")))
    el.update_meta(folder, **fields)
    print(f"== 記録を締めました：{folder}", flush=True)


def command(chosen: dict, run: bool, hover: bool = False, place: dict | None = None,
            standby: tuple[float, float] = STANDBY,
            standby_end: tuple[float, float] | None = None,
            show_roll: float | None = None, until: str | None = None, shows: list | None = None,
            start_at: str | None = None, policy_start: dict | None = None) -> list[str]:
    """scripts/pick_place_run.py に渡す引数。つかんだ場所の真上へ持ち上げ、同じ場所に戻して離す。

    place（先端の位置とひねり）を渡すと、戻さずに、皿の壁を越えてそこへ運び、ひねりを変えて放す。
    place に height があれば、その高さで放す（なければ、つかんだときと同じ高さまで下ろす）。
    standby は始めに待機する場所、standby_end は終わりに待機する場所（なければ始めと同じ）。
    show_roll を渡すと、持ち上げた所から STAND_SPOT へまっすぐ行き、工具を水平に向けてこのひねりにし、
    STAND_HEIGHTS の高さを順にたどってから、置きに行く。
    shows（(前, 左, 高さ, 傾き, ひねり, 秒) の並び）を渡すと、STAND_HEIGHTS の代わりに、その点を順にたどる
    （scripts/calib_held.py）。
    """
    spot = [f"{chosen['forward']:.1f}", f"{chosen['left']:.1f}"]
    target, clear, tilt, extra, lift_hold = spot, CLEAR_HEIGHT, chosen["tilt"], [], LIFT_HOLD_S
    if place is not None:
        target = [f"{place['forward']:.1f}", f"{place['left']:.1f}"]
        clear, tilt = OUT_CLEAR_MM, 0.0
        extra = ["--via", *(str(value) for value in OUT_VIA), "--roll-place", str(place["roll"]),
                 "--travel", str(TRAVEL_SPEED)]
        if show_roll is not None or shows is not None:
            extra = ["--roll-place", str(place["roll"]), "--travel", str(TRAVEL_SPEED)]
            points = shows if shows is not None else [(*STAND_SPOT, height, 90.0, show_roll, STAND_HOLD_S)
                                                      for height in STAND_HEIGHTS]
            for point in points:
                extra += ["--show", *(f"{value:.1f}" for value in point)]
        if "height" in place:
            extra += ["--place-height", str(place["height"])]
        if "above" in place:  # 棚：起こしきってから穴の手前へ行き、真上から、工具を水平のままゆっくり差し込む
            tilt = place["pitch"]
            extra = ["--roll-place", str(place["roll"]), "--travel", str(TRAVEL_SPEED),
                     "--place-height", f"{place['height']:.1f}"]
            for point in (RACK_TILT_POINT, place["approach"]):
                extra += ["--show", *(f"{value:.1f}" for value in point), str(RACK_APPROACH_HEIGHT),
                          str(place["pitch"]), str(place["roll"]), "0"]
            extra += ["--clear-place", f"{place['above']:.1f}", "--open-place", str(RACK_OPEN),
                      "--away", *(f"{value:.1f}" for value in place["away"]),
                      "--place-speed", str(RACK_INSERT_SPEED)]
        if "seat_above" in place:
            # 棚（--seat）：真上へ SEAT_LIFT_MM →（関節をつないで、起こしながら）穴の真上の高い所（見せる1）
            # → 真下へ「運ぶ」（先が板の SEAT_SLOW_ABOVE_MM 上）→ 放す高さ（下ろす）。持ち上げた所・見せる1・
            # 運ぶでは止まらない。運ぶは真下へ下ろす途中の点で、そこから先を差し込む速さに落とす
            clear, tilt, lift_hold = SEAT_LIFT_MM, place["pitch"], 0.0
            extra = ["--roll-place", str(place["roll"]), "--travel", str(SEAT_TRAVEL),
                     "--place-height", f"{place['height']:.1f}",
                     "--show", f"{place['forward']:.1f}", f"{place['left']:.1f}",
                     f"{place['seat_above']:.1f}", str(place["pitch"]), str(place["roll"]), "0",
                     "--clear-place", f"{place['above']:.1f}", "--open-place", str(RACK_OPEN),
                     "--away", *(f"{value:.1f}" for value in place["away"]),
                     "--place-speed", str(SEAT_INSERT_SPEED),
                     "--flyby", "持ち上げる", "見せる1", "運ぶ", "--joint-leg", "見せる1",
                     "--pan-delay", str(SEAT_PAN_DELAY), "--blend", str(SEAT_BLEND_S),
                     "--place-hold", str(SEAT_HOLD_S),
                     "--obstacles", json.dumps(place["seat_obstacles"], ensure_ascii=False),
                     "--held-shift", str(chosen["shift"]),
                     "--held-obstacles", json.dumps(place["lying"], ensure_ascii=False)]
    args = [sys.executable, str(ROOT / "scripts" / "pick_place_run.py"), "--smooth", "--directional",
            "--tag", "picktube", "--pick", *spot, "--place", *target, *extra,
            "--standby", str(standby[0]), str(standby[1]), "--standby-height", str(STANDBY_HEIGHT),
            "--roll", str(chosen["roll"]), "--clear", str(clear),
            "--grasp", f"{chosen['height']:.1f}", "--pitch-pick", str(chosen["tilt"]),
            "--pitch-place", str(tilt), "--close", str(GRIP_CLOSE), "--lift-hold", str(lift_hold),
            "--close-near", str(GRIP_NEAR), "--close-rate", str(GRIP_CLOSE_RATE),
            "--floor", "8", "--speed", str(SPEED), "--careful", str(TILT_SPEED)]
    # --record：つかんでから放すまでの 1 回の流れを記録する
    recorded = bool(RECORD) and run and until == "開く"
    if not recorded:
        # 速すぎたら、1 刻みの上限を下げて作り直す。記録の回は 12 のまま
        # （回ごとに速さが変わると混ぜられない）。通らなければ、動かす前に止まる
        args += ["--auto-pace"]
    if LOG_MOTION:
        args += ["--stream-log"]
    if standby_end is not None:
        args += ["--standby-end", str(standby_end[0]), str(standby_end[1])]
    if until is not None:  # この手順まで行って止まる（見てから続ける）
        args += ["--until", until]
    if start_at is not None:  # 止まった手順から続ける
        args += ["--from", start_at]
    if recorded:
        args += ["--record-dir", str(RECORD["folder"])]
    if policy_start is not None:  # 固定した待機から始める（--policy-start）
        args += ["--start-pose", str(policy_start["pose"])]
        if policy_start.get("state"):
            args += ["--start-state", str(policy_start["state"])]
        if policy_start.get("now") and not run:  # 確認のみ：今の姿勢を読まず、開始の姿勢にいるとして見る
            args += ["--pose-now", json.dumps({str(k): v for k, v in policy_start["now"].items()})]
    return args + (["--hover"] if hover else []) + (["--run"] if run else [])


def verdict(rows: list[dict]) -> str:
    """止まった所で読んだグリッパの位置から、つかめたかを言う。rows は pick_place_run.py の CSV の行。"""
    grip = {row["label"]: int(row["arrived"]) for row in rows if row["joint"] == "6"}
    closed, lifted, placed = grip.get("閉じる"), grip.get("持ち上げる"), grip.get("放す前")
    if closed is not None and lifted is None and placed is not None:
        # 止まらずに運んだ回（--seat）：持ち上げた所では読まず、閉じたときと、底の手前で放す前に読む
        if closed < HOLDING_ABOVE:
            return f"つかめていません（閉じたとき {closed}。何もないと 2023 付近）"
        if placed < HOLDING_ABOVE:
            return f"運ぶ途中で抜けました（閉じたとき {closed}、放す前 {placed}）"
        return f"つかんで運びました（閉じたとき {closed}、放す前 {placed}）"
    if closed is None or lifted is None:
        return "判定できません（グリッパの位置が記録にありません）"
    if closed < HOLDING_ABOVE:
        return f"つかめていません（閉じたとき {closed}。何もないと 2023 付近）"
    if lifted < HOLDING_ABOVE:
        return f"持ち上げる途中で抜けました（閉じたとき {closed}、持ち上げたあと {lifted}）"
    shown = min((value for label, value in grip.items() if label.startswith("見せる")), default=None)
    if shown is not None and shown < HOLDING_ABOVE:
        return f"起こす途中で抜けました（閉じたとき {closed}、持ち上げたあと {lifted}、起こしたとき {shown}）"
    if shown is not None:
        return f"つかんで起こしました（閉じたとき {closed}、持ち上げたあと {lifted}、起こしたとき {shown}）"
    return f"つかんで持ち上げました（閉じたとき {closed}、持ち上げたあと {lifted}）"


LOG_FIELDS = ("measured_at", "run", "phase", "look", "tubes_found", "tube_forward", "tube_left",
              "tube_yaw_deg", "tube_sides", "forward", "left", "distance", "roll", "jaw_off_deg", "tilt",
              "height",
              "place_forward", "place_left", "place_roll", "place_height", "place_yaw_deg",
              "after_forward", "after_left", "after_yaw_deg", "grip_closed", "grip_lifted", "grip_shown",
              "grip_placed",
              "look_lifted", "look_held", "probe_dx", "probe_dy", "plate_height", "probe_touches",
              "probe_seconds", "probe_residual", "rack_moved", "held_turn_deg", "outside", "speed", "seconds",
              "result")


def log(row: dict) -> Path:
    """1 回の試みを、その日の表（data/raw/pick_tube_日付.csv）に 1 行足す。見つからなかった回も残す。"""
    now = datetime.now()
    # 列を足した日は、古い列の表に混ぜずに、別の表（_b、_c、…）に書く
    for suffix in ("", "_b", "_c", "_d", "_e", "_f"):
        path = ROOT / "data" / "raw" / f"pick_tube_{now:%Y%m%d}{suffix}.csv"
        if not path.exists() or path.read_text(encoding="utf-8").splitlines()[0] == ",".join(LOG_FIELDS):
            break
    fresh = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        if fresh:
            writer.writeheader()
        cells = {key: row.get(key, "") for key in LOG_FIELDS}
        cells = {key: round(value, 1) if isinstance(value, float) else value for key, value in cells.items()}
        writer.writerow({**cells, "measured_at": now.isoformat(timespec="seconds")})
    return path


def _written(output: str) -> str:
    """pick_place_run.py の出力にある、最初に書いた記録（止まった所ごとの関節の位置）の表の場所。"""
    marker = "書きました:"
    written = [line.split(marker, 1)[1].strip() for line in output.splitlines() if marker in line]
    if not written:
        raise SystemExit("記録が書かれませんでした")
    return written[0]


def _rows(output: str) -> list[dict]:
    """pick_place_run.py の出力にある、最初に書いた記録（止まった所ごとの関節の位置）の行。"""
    with open(_written(output), newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# 棚に放した 1 回ごとの記録（--release）。走らせた時点で分かることを 1 行にする。結果（見て判定する）は
# scripts/record_outcome.py が、この行に足して data/raw/outcome_日付.csv に残す。学習と統計のために、カメラで
# 見つけた穴の位置、狙った先端の位置（補正の前と後）、放したときの関節（狙い・指令・実測）を残す
TRIAL_FIELDS = ("measured_at", "run", "rack", "hole", "release_depth_mm", "rack_moved_mm",
                "hole_desk_x", "hole_desk_y", "seen_desk_x", "seen_desk_y", "hole_forward", "hole_left",
                "target_forward", "target_left", "target_height", "target_pitch", "target_roll",
                "correction_forward", "correction_left", "correction_height", "lean_deg",
                *(f"{kind}_{joint}" for kind in ("wanted", "commanded", "arrived") for joint in range(1, 6)),
                "tip_error_mm", "grip_closed", "grip_lifted", "grip_placed", "photo", "stops_file")


def trial_row(run: str, rack: dict, place: dict, rows: list[dict], moved: float, photo: str = "",
              stops_file: str = "", depth: float = RACK_RELEASE_DEPTH_MM,
              planned: dict | None = None) -> dict | None:
    """棚に放した 1 回の、走らせた時点で分かること。rows は pick_place_run.py の止まった所ごとの行。

    - 穴：番号、並びの位置（机の座標。腕が狙う元）、縁から測った中心（見えていれば）、腕の座標での位置、
      読んだときから棚が動いた量（rack_still）
    - 狙い：放す所の先端の位置と、工具の傾き・ひねり。depth は、放したときのチューブの先の、上の板からの
      深さ。correction は、最初の計算（planned。カメラで読んだ穴からの計画）からの補正（target − planned。
      教えた穴から当てた位置にしたときなど）。planned がなければ 0（補正なし）
    - 放したときの関節（ID 1〜5）：狙い（重力の先回りなし）、指令（先回りあり）、実測。「開く」で止まった所
    - グリッパ：閉じたとき、持ち上げたあと、放す前（止まらずに運んだ回は、持ち上げたあとは読んでいない）
    放す所まで行かずに止まった回（「開く」の行がない）は、放した回として数えないので None。"""
    released = {int(row["joint"]): row for row in rows if row["label"] == "開く"}
    if not all(joint in released for joint in range(1, 6)):
        return None
    k = place["index"]
    measured = dict(zip(rack.get("seen_hole", []), rack.get("seen_desk", []), strict=True))
    seen_at = measured.get(k + 1, ["", ""])
    grip = {row["label"]: row["arrived"] for row in rows if row["joint"] == "6"}
    correction = {key: round(place[key] - planned[key], 2) if planned else 0.0
                  for key in ("forward", "left", "height")}
    row = {"run": run, "rack": Path(rack.get("path", "")).name, "hole": k + 1,
           "release_depth_mm": depth, "rack_moved_mm": round(moved, 3),
           "hole_desk_x": rack["holes_desk"][k][0], "hole_desk_y": rack["holes_desk"][k][1],
           "seen_desk_x": seen_at[0], "seen_desk_y": seen_at[1],
           "hole_forward": rack["holes"][k][0], "hole_left": rack["holes"][k][1],
           "target_forward": round(place["forward"], 2), "target_left": round(place["left"], 2),
           "target_height": round(place["height"], 2), "target_pitch": place["pitch"],
           "target_roll": place["roll"], "correction_forward": correction["forward"],
           "correction_left": correction["left"], "correction_height": correction["height"],
           "lean_deg": round(place["lean_deg"], 2),
           "tip_error_mm": released[1]["tip_error_mm"], "grip_closed": grip.get("閉じる", ""),
           "grip_lifted": grip.get("持ち上げる", ""), "grip_placed": grip.get("放す前", ""), "photo": photo,
           "stops_file": stops_file}
    for joint in range(1, 6):
        for kind in ("wanted", "commanded", "arrived"):
            row[f"{kind}_{joint}"] = released[joint][kind]
    return row


def log_trial(row: dict, folder: Path | None = None) -> Path:
    """trial_row の 1 行を、その日の表（data/raw/rack_trial_日付.csv）に足す。列の違う表には混ぜずに
    止まる。"""
    now = datetime.now()
    path = (folder or ROOT / "data" / "raw") / f"rack_trial_{now:%Y%m%d}.csv"
    if path.exists() and path.read_text(encoding="utf-8").splitlines()[0] != ",".join(TRIAL_FIELDS):
        raise SystemExit(f"{path.name} の列が、今の記録の列と違います。"
                         "古い表の名前を変えてから走らせてください")
    fresh = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRIAL_FIELDS)
        if fresh:
            writer.writeheader()
        writer.writerow({**{key: row.get(key, "") for key in TRIAL_FIELDS},
                         "measured_at": now.isoformat(timespec="seconds")})
    return path


def log_released(trial: dict, returned: bool, snap) -> Path:
    """放した 1 回（trial_row の行）を残す。腕が待機の場所へ戻れたとき（returned）だけ、上から撮った写真
    （snap() が返す名前）を付ける（棚の上に腕が残っていると、立ったかが写らない）。戻り道で止まった回も、
    放した回として残す（2026-11-12 の run 163649 は、座ったのに、戻り道で止まって記録が残らなかった）。"""
    return log_trial({**trial, "photo": snap() if returned else ""})


def rack_outline(rack: dict):
    """棚の上の板の外形（中心と列の向きから、製品の図の 200 × 170 mm）の中か、を返す関数。"""
    centre = np.array(rack["centre"], float)
    angle = math.radians(rack.get("angle_deg", 0.0))
    along = np.array([math.cos(angle), math.sin(angle)])
    across = np.array([-math.sin(angle), math.cos(angle)])

    def inside(point: np.ndarray) -> bool:
        offset = np.asarray(point, float) - centre
        return abs(offset @ along) <= 100.0 and abs(offset @ across) <= 85.0

    return inside


def rack_obstacles(rack: dict) -> list[dict]:
    """棚の記録（rack_state）から、safe_move.check_path の extra に渡す物：棚の板（rack_outline と同じ
    200 × 170 mm を、机から上の板の上面まで）と、チューブを立てた穴（filled）の、上で止まったとみなす
    チューブ。"""
    half = RACK_STUCK_TOP_MM / 2
    board = {"name": "棚の板", "type": "box", "size": (100.0, 85.0, RACK_TOP_MM / 2),
             "pos": (*rack["centre"], RACK_TOP_MM / 2), "yaw": rack.get("angle_deg", 0.0),
             "clear": RACK_BOARD_CLEAR_MM}
    tubes = [{"name": f"{k + 1} 番の穴のチューブ", "type": "cylinder", "size": (TUBE_RADIUS_MM, half),
              "pos": (*rack["holes"][k], half), "clear": RACK_TUBE_CLEAR_MM} for k in rack["filled"]]
    return [board, *tubes]


def rack_moved(before: np.ndarray, after: np.ndarray) -> float | None:
    """2 枚の写真で、棚（青い所）がどれだけずれたか[mm]（上の板の高さで）。青い所の写り方を、位相相関で
    1 画素より細かく合わせる。同じ所の差なので、カメラの誤差は消える。腕が同じ所にいれば、隠れ方も同じで、
    写っている所だけで合う。棚が見つからなければ None。

    穴の円の中心どうしを比べるやり方は、円の中心が 1 画素刻み（棚の高さで約 0.56 mm）で出るので、
    動いていなくても 0.56 mm と出た（2026-10-15）。"""
    masks = []
    for image in (before, after):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        masks.append(cv2.inRange(hsv, np.array([95, RACK_SATURATION, 80]), np.array([125, 255, 255])))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(masks[0])
    if count < 2:
        return None
    biggest = 1 + int(np.argmax(stats[1:, 4]))
    x, y, width, height = (int(v) for v in stats[biggest, :4])
    pad = 20
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(before.shape[1], x + width + pad), min(before.shape[0], y + height + pad)
    x1, y1 = x1 - (x1 - x0) % 2, y1 - (y1 - y0) % 2  # 幅と高さが奇数だと、同じ画像でも半画素ずれて出た
    # 境目が鋭すぎると、相関の山の細かい位置の推定がずれる。少しぼかしてから合わせる
    first, second = (cv2.GaussianBlur(mask[y0:y1, x0:x1].astype(np.float32), (7, 7), 2.0) for mask in masks)
    window = cv2.createHanningWindow(first.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(first, second, window)
    middle = (x + width / 2, y + height / 2)
    per_px = float(np.linalg.norm(np.subtract(to_arm((middle[0] + 10, middle[1]), RACK_TOP_MM),
                                              to_arm(middle, RACK_TOP_MM)))) / 10
    return math.hypot(dx, dy) * per_px


def probe_plan(chosen: dict, place: dict, rack: dict, model, data) -> list[str]:
    """触る計画の確認（動かさない）：板の高さを測る向き、力の上限、探す範囲の端の姿勢に届くか。"""
    import probe_rack

    hint = np.array(place["hole"], float)
    others = [np.array(h) for k, h in enumerate(rack["holes"]) if k != place["index"]]
    direction, near, far = probe_rack.solid_direction(hint, others, rack_outline(rack))
    planner = probe_rack.ProbeArm(place, chosen["shift"], None, model, data)
    lines = [f"板の高さを測る向き（前, 左）= ({direction[0]:+.2f}, {direction[1]:+.2f})、"
             f"板が続く区間 {near:.0f}〜{far:.0f} mm。触る間の力の上限は普段のまま"]
    problems = []
    for offset in ([0, 0], [20, 0], [-20, 0], [0, 20], [0, -20]):
        for height in (RACK_TOP_MM + probe_rack.SEARCH_FROM_MM, RACK_TOP_MM - probe_rack.SEARCH_TO_MM):
            try:
                planner.raw_at(np.array(offset, float), height)
            except probe_rack.NotFound as stop:
                problems.append(str(stop))
    lines.append("探す範囲の端（±20 mm）の姿勢："
                 + ("すべて届く" if not problems else "；".join(problems[:3])))
    return lines


def held_turn(image: np.ndarray, chosen: dict) -> float | None:
    """持ち上げた所の写真で、持ったチューブの向きが、つかむ前の向き（chosen の tube_yaw_deg）から何度
    変わったか。持ったチューブは、つかんだ所の近くにいちばん近いものとする。見つからなければ None。

    寝かせて持っている間の、爪の中での回りは、縦に起こしたあとの傾きになる。持ったチューブは机より高い所に
    あるので、写った位置は少しずれるが、向き（軸の角度）はほとんど変わらない。"""
    try:
        seen = [in_arm(tube, OUT_CLEAR_MM) for tube in find_tubes(image, on_tray=False)]
    except Exception:  # noqa: BLE001  腕に隠れて形が取れないときなど
        return None
    near = [tube for tube in seen if math.hypot(tube["forward"] - chosen["tube_forward"],
                                                tube["left"] - chosen["tube_left"]) < 40.0]
    if not near:
        return None
    tube = min(near, key=lambda t: math.hypot(t["forward"] - chosen["tube_forward"],
                                              t["left"] - chosen["tube_left"]))
    return (math.degrees(tube["yaw"]) - chosen["tube_yaw_deg"] + 180.0) % 360.0 - 180.0


def bring_to_hole(chosen: dict, place: dict, start, end, tag: str) -> tuple[str, dict, bool]:
    """棚：つかんで持ち上げ、爪の中でチューブが回っていないかを見てから、穴の手前（見せる2）まで運んで止まる。

    戻り値：pick_place_run.py の出力、記録の表に足す値、穴の手前まで運べたか（つかめていなければ False）。
    tag は、持ち上げた所の写真の名前に付ける語。爪の中での回り（held_turn）は、記録に残すだけで止めない。
    """
    output = call(command(chosen, run=True, place=place, standby=start, standby_end=end, until="持ち上げる"))
    if not verdict(_rows(output)).startswith("つかんで"):
        return output, {}, False
    lifted = capture()  # 持ち上げた所（まだ寝かせて持っている）。つかむ前と比べて、爪の中で回っていないか
    noted = {"look_lifted": save_look(lifted, f"{tag}_lifted")}
    turned = held_turn(lifted, chosen)
    print("== 持ち上げた所：" + ("チューブを見つけられず、向きは比べられなかった" if turned is None
                              else f"つかむ前から、向きが {turned:+.1f}° 変わって読めた（記録のみ）"))
    if turned is not None:
        noted["held_turn_deg"] = round(turned, 1)
    output += call(command(chosen, run=True, place=place, standby=start, standby_end=end,
                           start_at="持ち上げる", until="見せる2"))
    return output, noted, True


def teach_at_hole(chosen: dict, place: dict, rack: dict, start, end,
                  drop: bool = False, from_lift: bool = False) -> tuple[str, dict]:
    """棚：チューブを穴の手前（見せる2）まで運び、そこから先は人が腕を手で動かして、チューブを穴に底まで入れて
    教える（scripts/teach_holes.py の --tube）。drop なら、人が穴の真上に合わせた所で爪を開いて
    落とす（--drop）。

    終わると、腕は人が上げた所で止まっている（待機には戻らない）。教えたときはチューブを持ったままなので、手で
    受け取ってから爪を開く。そのあと、経路を確かめて腕を待機へ戻す。戻り値は insert_with_probe と同じ形。
    """
    import teach_holes

    if from_lift:  # 持ち上げた所で止まった実行の続き：つかみ直さず、持ったチューブを穴の手前へ運ぶ
        output = call(command(chosen, run=True, place=place, standby=start, standby_end=end,
                              start_at="持ち上げる", until="見せる2"))
        noted = {}
    else:
        output, noted, brought = bring_to_hole(chosen, place, start, end, "drop" if drop else "teach")
        if not brought:
            return output, {}
    if drop:
        seat = teach_holes.drop_tube(rack, chosen["shift"], snap=lambda: save_look(capture(), "drop_after"))
        return output, {**noted, "dropped": 0 if seat is None else seat["hole"] + 1}
    labels = teach_holes.teach_tube(rack, chosen["shift"], snap=lambda: save_look(capture(), "teach_seat"))
    return output, {**noted, "taught": len(labels)}


def stop_at_hole(chosen: dict, place: dict, roll: float, start, end) -> tuple[str, dict]:
    """棚：つかんで運び、穴の真上から放す深さまで下ろしたら、放さずに止まる（そこから scripts/jog.py で
    確かめ、合わせ直して残すか、落とす）。運んだ所の計画は jog.CONTEXT に残す。戻り値は insert_with_probe と
    同じ形。"""
    import jog

    output, noted, brought = bring_to_hole(chosen, place, start, end, "stop")
    if not brought:
        return output, {}
    output += call(command(chosen, run=True, place=place, standby=start, standby_end=end,
                           start_at="見せる2", until="下ろす"))
    jog.CONTEXT.parent.mkdir(parents=True, exist_ok=True)
    context = {"chosen": chosen, "place": place, "roll": roll, "start": start, "end": end}
    jog.CONTEXT.write_text(json.dumps(context, default=float, ensure_ascii=False), encoding="utf-8")
    print("== 放す深さまで下ろして止まりました（放していません）。確かめたら、自分の端末で scripts/jog.py を"
          f"動かして、合わせ直して残すか、落とす（計画：{jog.CONTEXT}）")
    return output, {**noted, "stopped": 1}


def jog_at_hole(chosen: dict, place: dict, roll: float, rack: dict, start, end,
                from_lift: bool = False) -> tuple[str, dict]:
    """棚：チューブを穴の手前（見せる2）まで運び、そこから先は、爪の向きを保ったままキーで動かす
    （scripts/jog.py）。

    運んだ所の計画を jog.CONTEXT に残すので、ジョグを抜けても scripts/jog.py だけで始め直せる。
    キーを読むので、端末から動かしていなければ（ssh で端末なしに動かしたとき）、穴の手前で止まって、
    jog.py を自分の端末で動かすよう知らせる。戻り値は insert_with_probe と同じ形。
    """
    import jog

    if from_lift:  # 持ち上げた所で止まった実行の続き：つかみ直さず、持ったチューブを穴の手前へ運ぶ
        output = call(command(chosen, run=True, place=place, standby=start, standby_end=end,
                              start_at="持ち上げる", until="見せる2"))
        noted = {}
    else:
        output, noted, brought = bring_to_hole(chosen, place, start, end, "jog")
        if not brought:
            return output, {}
    jog.CONTEXT.parent.mkdir(parents=True, exist_ok=True)
    context = {"chosen": chosen, "place": place, "roll": roll, "start": start, "end": end}
    jog.CONTEXT.write_text(json.dumps(context, default=float, ensure_ascii=False), encoding="utf-8")
    if sys.stdin.isatty():
        jog.jog(place, chosen["shift"], rack, snap=lambda: save_look(capture(), "jog"))
    else:
        print("== 穴の手前で止まりました。キーで動かすので、自分の端末で scripts/jog.py を動かしてください"
              f"（計画：{jog.CONTEXT}）")
    return output, {**noted, "jogged": 1}


def insert_with_probe(chosen: dict, place: dict, roll: float, rack: dict, start, end,
                      model, data) -> tuple[str, dict]:
    """棚：穴の手前で止まり、つかんだチューブの先で穴を上から触って中心を測り、そこへ差し込む。

    触る前と後に真上から撮り、棚が動いていたら差し込まずに止まる（チューブは持ったまま、穴の手前）。
    触った記録は data/raw/probe_日付_時刻.csv に残す。戻り値：pick_place_run.py の出力（つかむまでの記録が
    先）と、記録の表に足す値。つかめていなければ、穴の手前で止まったまま返す（判定は呼んだ側でする）。
    """
    first, noted, brought = bring_to_hole(chosen, place, start, end, "rack")
    if not brought:
        return first, {}
    # 穴の手前まで運んだ所。ここで止まっても、--resume で触る所から続けられるように、計画を残す
    context = {"chosen": chosen, "place": place, "roll": roll, "start": start, "end": end}
    CONTEXT.write_text(json.dumps(context, default=float, ensure_ascii=False), encoding="utf-8")
    second, probed = probe_and_insert(chosen, place, roll, rack, start, end, model, data)
    CONTEXT.unlink(missing_ok=True)
    return first + second, {**noted, **probed}


def probe_and_insert(chosen: dict, place: dict, roll: float, rack: dict, start, end,
                     model, data) -> tuple[str, dict]:
    """穴の手前で持っているチューブで、穴を触って中心を測り、そこへ差し込む（insert_with_probe の後半）。"""
    import probe_rack

    noted = {}
    before = capture()
    noted["look_held"] = save_look(before, "rack_probe")
    hint = np.array(place["hole"], float)
    others = [np.array(h) for k, h in enumerate(rack["holes"]) if k != place["index"]]
    solid = probe_rack.solid_direction(hint, others, rack_outline(rack))
    began = time.monotonic()
    probe = probe_rack.TouchProbe(probe_rack.NORMAL_TORQUE)
    waiting = dict(probe.goal)  # 穴の手前（見せる2）の指令。触り終わったら、ここへ戻る
    arm = probe_rack.ProbeArm(place, chosen["shift"], probe, model, data)
    found, problem, touches = None, "", []
    try:
        found = probe_rack.measure_hole(arm.touch, RACK_TOP_MM, solid, touches)
    except probe_rack.NotFound as stop:
        problem = str(stop)
    finally:
        if arm.last is not None:
            probe.go(arm.last, seconds=0.3, settle=0.1)  # 最後に触り始めた所（板より上）を通って戻る
        probe.go(waiting, seconds=1.0)
        probe.close()
    seconds = time.monotonic() - began
    path = ROOT / "data" / "raw" / f"probe_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["hole", "phase", "offset_forward", "offset_left", "hit", "tip", "point_forward",
                         "point_left"])
        for t in touches:
            writer.writerow([place["index"] + 1, t["phase"], *t["offset"], int(t["hit"]), t["tip"],
                             *t["point"]])
    steps = path.with_name(path.name.replace("probe_", "probe_steps_", 1))
    with steps.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["offset_forward", "offset_left", "start_tip", "command_tip", "tip",
                         *(f"raw{sid}" for sid in range(1, 7))])
        for t in arm.trace:
            writer.writerow([*t["offset"], t["start_tip"], t["command_tip"], t["tip"],
                             *(t["actual"].get(str(sid), "") for sid in range(1, 7))])
    settles = path.with_name(path.name.replace("probe_", "probe_settles_", 1))
    with settles.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["try", *(f"command{sid}" for sid in (1, 2, 3, 4)),
                         *(f"actual{sid}" for sid in (1, 2, 3, 4)), *(f"error{sid}" for sid in (1, 2, 3, 4))])
        for entry in arm.settles:
            writer.writerow([entry["try"], *entry["command"], *entry["actual"], *entry["error"]])
    after = capture()
    moved = rack_moved(before, after)
    print(f"== 触った：{len(touches)} 回、{seconds:.0f} 秒。棚の動き "
          + ("（読めない）" if moved is None else f"{moved:.1f} mm") + f"。書きました: {path}")
    if found is None:
        raise SystemExit(f"穴を触って測れませんでした：{problem}。チューブを持ったまま、"
                         "穴の手前で止まっています")
    if moved is not None and moved > RACK_MOVED_MM:
        raise SystemExit(f"触っている間に、棚が {moved:.1f} mm 動きました。差し込まずに、チューブを持ったまま"
                         "穴の手前で止まっています。棚を読み直してください")
    centre = found["centre"]
    redo = rack_plan(tuple(centre), roll, chosen["shift"], model, data)
    redo.update(approach=place["approach"], index=place["index"])
    ok = all(reachable_upright(redo["forward"], redo["left"], height, redo["roll"], model, data,
                               redo["pitch"]) for height in (redo["height"], redo["above"]))
    if not ok or redo["residual_mm"] > 1.0:
        raise SystemExit("触って測った穴の位置には、立てたまま届きません。チューブを持ったまま止まっています")
    miss = centre - hint
    print(f"== 穴 {place['index'] + 1}：触って測った中心は、カメラの読みから 前 {miss[0]:+.1f} "
          f"左 {miss[1]:+.1f} mm（{np.linalg.norm(miss):.1f} mm）。"
          f"板の高さ {found['plate_height']:.1f} mm（モデル）、境目の円の半径 {found['radius']:.1f} mm、"
          f"残差 {found['residual_mm']:.2f} mm")
    second = call(command(chosen, run=True, place=redo, standby=start, standby_end=end, start_at="見せる2"))
    noted.update(probe_dx=float(miss[0]), probe_dy=float(miss[1]), plate_height=found["plate_height"],
                 probe_touches=len(touches), probe_seconds=seconds, probe_residual=found["residual_mm"],
                 rack_moved="" if moved is None else moved)
    return second, noted


def resume_rack(model, data) -> None:
    """止まったところ（穴の手前で、チューブを持ったまま）から、触って差し込むまでを続ける。"""
    if not CONTEXT.exists():
        raise SystemExit("続きの計画がありません（穴の手前まで運んだ所で止まったときにだけ残る）")
    saved = json.loads(CONTEXT.read_text(encoding="utf-8"))
    rack = rack_state()
    place = {**saved["place"], "approach": tuple(saved["place"]["approach"]),
             "away": tuple(saved["place"]["away"])}
    began = datetime.now()
    _, probed = probe_and_insert(saved["chosen"], place, saved["roll"], rack, tuple(saved["start"]),
                                 tuple(saved["end"]) if saved["end"] else None, model, data)
    CONTEXT.unlink(missing_ok=True)
    rack["filled"] = sorted({*rack["filled"], place["index"]})
    save_rack(rack, Path(rack["path"]))
    where = log({**saved["chosen"], **probed, "phase": "rack", "run": f"{began:%H%M%S}",
                 "place_forward": place["forward"], "place_left": place["left"], "place_roll": place["roll"],
                 "place_height": place["height"], "place_yaw_deg": float(place["index"]),
                 "seconds": (datetime.now() - began).total_seconds(), "result": "続きから差し込んだ"})
    print(f"== 続きから差し込みました（{place['index'] + 1} 番の穴）。記録：{where}")


def call(args: list[str]) -> str:
    """pick_place_run.py を呼び、出力をそのまま見せながら集める。"""
    env = {**os.environ, "SO101_ON_PI": "1"} if ON_PI else dict(os.environ)
    done = subprocess.run(args, capture_output=True, text=True, env=env)
    print(done.stdout.strip())
    if done.returncode != 0:
        raise SystemExit(done.stderr.strip() or "pick_place_run.py が途中で止まりました")
    return done.stdout


def attempt(args, model, data, state: dict, phase: str) -> str:
    """見て、1 本を選び、計画し、（--run なら）つかむ。

    phase："pick" は元の場所に戻す。"out" は皿の上の 1 本を右の外へ並べる。"back" は外の 1 本を皿へ落とす。
    戻り値："done" は 1 本を動かせた（もう一度呼べる）。"empty" は動かす物がもうない。"stop" はここで終わり
    （計画の表示だけ、元の場所に戻した、つかめなかった）。
    state は繰り返しの間だけ持ち回る：outside は外に置いたチューブの見込みの位置、expected は、次に見たときに
    残っているはずの本数、rng は落とす場所を決める乱数、matched はゲインを合わせたか、run は実行の番号、
    at は腕が今いる待機の場所。
    """
    # 見るときは、見たい所を腕が隠さない側で待つ。動くときは、つかむ物のある側で始め、置いた側で終わる
    # （次に見る場所でもある）。こうすると、先端が腕の根元の近くを横切らない
    waiting = STANDBY_BACK if phase in ("back", "stand") else STANDBY
    start, end = {"pick": (STANDBY, None), "out": (STANDBY_BACK, STANDBY), "back": (STANDBY, STANDBY_BACK),
                  "stand": (STANDBY, None), "rack": (STANDBY_BACK, STANDBY)}[phase]
    # 前の 1 本を運び終えた所が次に見る場所なら、動かない。続き（--from-lift）のときも、持ったまま動かない
    if args.run and state["at"] != waiting and not args.from_lift:
        print("== 待機の場所へ")
        # 経路の検査を通すための、仮の狙い
        nowhere = {"forward": 150.0, "left": 60.0, "roll": 0, "tilt": 0.0, "height": 20.0}
        call(command(nowhere, run=True, hover=True, standby=waiting))
        state["at"] = waiting

    image = cv2.imread(str(args.image)) if args.image else camera_lock.measuring_frame()
    if image is None:
        raise SystemExit("画像を読めません")
    look, looks = "", {}
    if not args.image:
        # 部屋の明るさが、ゲインを合わせたときから変わっていないか（机の、物を置かない所の明るさで見る）。
        # 変わっていたら、この実行で 1 回だけ、自分で合わせ直す（記録の回は合わせ直さずに止める）
        seen = camera_lock.reference_brightness(image)
        action = brightness_action(seen, state["matched"], bool(RECORD))
        if action == "stop_record":
            raise SystemExit(f"机の基準の所の明るさが {seen:.0f} です（狙い {camera_lock.REFERENCE_V}±"
                             f"{camera_lock.REFERENCE_TOLERANCE}）。記録の回では、ゲインを自動で合わせ直しません"
                             "（撮り方が回ごとに変わると、学習の記録に混ぜられない）。照明と、基準の所に物や影が"
                             "ないかを確かめてください")
        if action == "match":
            print(f"== 机の基準の所の明るさが {seen:.0f} なので、カメラのゲインを合わせ直す")
            camera_lock.match()
            state["matched"] = True
            image = camera_lock.measuring_frame()
            seen = camera_lock.reference_brightness(image)
            action = brightness_action(seen, True, False)
        if action == "stop":
            raise SystemExit(f"机の基準の所の明るさが {seen:.0f} です（狙い {camera_lock.REFERENCE_V}）。"
                             "基準の所に物や影がないか、部屋が暗すぎないかを確かめてください")
        look = save_look(image, phase)
        looks["standby"] = look
    if args.run and not args.from_lift:  # 続きのときは、止まった実行の始めに確かめた（写真は待機のもの）
        import safe_move

        safe_move.ON_PI = ON_PI
        moved = camera_align.drift(camera(), safe_move.read_raw(), image)
        if moved is None:
            print("== 腕のシールが見えないので、カメラが動いていないかは確かめられませんでした")
        elif moved > DRIFT_LIMIT_MM:
            raise SystemExit(f"腕のシールが、見込みから {moved:.0f} mm ずれて写っています。"
                             "カメラが動いたようです。"
                             "scripts/camera_align.py --run で位置合わせをやり直してください")
        else:
            print(f"== カメラの確認：腕のシールは見込みから {moved:.1f} mm")
    if phase == "rack" and args.run and not args.from_lift and not args.image:
        # 待機の場所では、腕が棚の手前の角を隠し、棚が動いていないかを確かめられない（rack_still が止まる）。
        # チューブを探すのと棚を確かめるのは、真上に立てて撮った写真で行う（scripts/upright_look.py の道。
        # 2026-10-29 に実機で、机の目印 4 枚、棚の 25 穴、皿の上のチューブがすべて読めた）。明るさと、腕の
        # シールでカメラを確かめるのは、上の待機の場所の写真のまま（立てると、シールが写真の外に出る）
        import upright_look

        print("== 真上に立てて撮る")
        image = upright_look.round_trip(rack_obstacles(rack_state()))
        if image is None:
            raise SystemExit("真上に立てた所で、写真を撮れませんでした（腕は待機の場所へ戻しました）")
        look = save_look(image, f"{phase}_upright")
        looks["upright"] = look
    missed: list = []
    if phase in ("back", "stand"):
        seen, missed = outside_tubes(image)
        print(f"== 皿の右の外に見つけたチューブ {len(seen)} 本")
    else:
        seen = [in_arm(tube) for tube in find_tubes(image, missed=missed)]
        print(f"== 見つけたチューブ {len(seen)} 本")
    noted = {"run": state["run"], "phase": phase, "look": look, "tubes_found": len(seen)}
    if missed:
        if args.run:
            log({**noted, "result": "向きを決められない蓋がある"})
        raise SystemExit(f"蓋は見えるのに、チューブの向きを決められないものが {len(missed)} 個あります"
                         "（蓋同士がくっついている、蓋の先が隠れている、など）。離して置き直してください")
    if state["expected"] is not None and len(seen) > state["expected"]:
        log({**noted, "result": "動かしたはずのチューブが残っている"})
        raise SystemExit(f"残りは {state['expected']} 本のはずですが、{len(seen)} 本見えます。"
                         "動かしたはずのチューブが残っているか、見間違いです。止まります")
    if not seen:
        if phase != "pick":
            print("== 動かすチューブは、もうありません")
            return "empty"
        if args.run:
            log({**noted, "result": "見つからない"})
        raise SystemExit("チューブが見つかりません")
    recording_stage("plan")  # ここから先は、計画と経路の検査（送る前）
    if args.push:
        pushes = [plan_push(tube, [o for o in seen if o is not tube], args.push, model, data)
                  for tube in seen]
        possible = [p for p in pushes if p is not None]
        if not possible:
            raise SystemExit("押せるチューブがありません（指を下ろす場所か、押す先がふさがっています）")
        chosen = min(possible, key=lambda p: p["distance"])
        print(f"== 押す：前 {chosen['tube_forward']:.0f} 左 {chosen['tube_left']:.0f} mm のチューブを、"
              f"指を（前 {chosen['start'][0]:.0f}, 左 {chosen['start'][1]:.0f}）に下ろして"
              f"（前 {chosen['end'][0]:.0f}, 左 {chosen['end'][1]:.0f}）まで動かす。"
              f"高さ {chosen['height']:.1f} mm")
        call(push_command(chosen, run=args.run))
        if args.run:
            after = [in_arm(tube) for tube in find_tubes(capture())]
            print("== 押す前：" + "、".join(f"（{t['forward']:.0f}, {t['left']:.0f}）" for t in seen))
            print("== 押した後：" + "、".join(f"（{t['forward']:.0f}, {t['left']:.0f}）" for t in after))
        return "stop"
    # 棚へ持っていくときは、蓋の側へずらした所だけを試す（真ん中を持つと、底まで差し込めない）
    shifts = (RACK_SHIFT_MM, RACK_SHIFT_MM + 10.0) if phase == "rack" else GRASP_SHIFTS_MM
    # 実際につかんだ持ち方に合わせる（--from-lift で、皿の上でつかんだ 1 本を運ぶとき）
    if args.grip_shift is not None:
        shifts = (args.grip_shift,)
    stand = RACK_STAND_ROLL_DEG if phase == "rack" else None  # 棚へは、決めたひねりで立てられる持ち方だけ
    plans = [plan(tube, [other for other in seen if other is not tube], model, data, shifts, stand)
             for tube in seen]
    if phase in ("back", "stand"):
        plans = [p and {**p, "height": p["height"] - TRAY_FLOOR_MM} for p in plans]
    possible = [p for p in plans if p is not None]
    if not possible:
        if args.run:
            log({**noted, "result": "爪を入れる場所がない"})
        why = (f"（棚へは、ひねり {RACK_STAND_ROLL_DEG:+.0f}° で立てられる持ち方だけを選ぶ。"
               "チューブを半回転させて置き直すと持てることがある）") if stand is not None else ""
        raise SystemExit("どのチューブも、爪がほかのチューブに当たるか、遠すぎて、つかめません" + why)
    # 手間の少ないものを先に。次に、真ん中をつかめるもの。同じなら、腕に近いものから
    ranked = sorted(possible, key=lambda p: (p["trouble"], p["shift"], p["distance"]))
    chosen, place = ranked[0], None
    if args.tube:
        wanted = plans[args.tube - 1] if 1 <= args.tube <= len(plans) else None
        if wanted is None:
            raise SystemExit(f"{args.tube} 番目のチューブは、つかめる持ち方がありません")
        chosen = wanted
    if phase == "out":
        # 皿の外にもうあるチューブ：始める前に見た分と、この実行で置いた分（位置は覚えている）、今写っている分
        visible, unknown = outside_tubes(image)
        for cap in unknown:
            # 待機の姿勢では、腕が外のチューブの一部を隠す。覚えているチューブの蓋なら、位置は分かっている
            known = any(_to_segment(np.array(cap), *_ends(other)) < 30.0 for other in state["outside"])
            if not known:
                raise SystemExit("皿の右の外に、向きを決められないチューブがあります。"
                                 "置く場所を決められません")
        taken = state["outside"] + visible
    show_roll = None
    if phase == "rack":
        rack = rack_state()
        still = rack_still(rack, image)  # 読んだあとに棚が動いていれば、保存した穴の位置は使えない
        if (args.teach or args.drop) and args.run:
            import teach_holes

            teach_holes.check_ready_for_tube(rack)  # 教えられないのに、チューブを運び出さない
        for candidate in [chosen] if args.tube else ranked:
            roll = stand_roll(candidate, model, data)
            hole = rack_hole(rack, roll, candidate["shift"], model, data,
                             None if args.hole is None else args.hole - 1,
                             RACK_RELEASE_DEPTH_MM if (args.release or args.stop_at_hole) else None)
            grasp = (candidate["forward"], candidate["left"])
            lifts = reachable(candidate["forward"], candidate["left"], candidate["roll"],
                              (SEAT_LIFT_MM if args.seat else OUT_CLEAR_MM,), candidate["tilt"], model, data)
            # --seat は、持ち上げたあと関節をつないで穴の真上へ行く（起こす所を通らない）
            via = [start, grasp] if args.seat else [start, grasp, RACK_TILT_POINT]
            if hole is not None and lifts and not cuts_near_axis(via):
                others = [tube for tube in seen if abs(tube["forward"] - candidate["tube_forward"]) > 1.0
                          or abs(tube["left"] - candidate["tube_left"]) > 1.0]
                # 皿のほかのチューブとの間は、--seat では、送る点そのもので pick_place_run.py が見る
                # （--held-obstacles）。transport_clearance は「起こす所」を通る道を見るので、ここでは使わない
                gap = math.inf if args.seat else transport_clearance(candidate, hole, others, model, data)
                if gap < TRANSPORT_CLEAR_MM:
                    print(f"  前 {candidate['tube_forward']:.0f} 左 {candidate['tube_left']:.0f} mm の"
                          f"チューブは、運ぶ途中でほかのチューブまで {gap:.0f} mm に近づくので選ばない")
                    continue
                chosen, place, stand = candidate, hole, roll
                break
        if place is None:
            if args.run:
                log({**noted, "result": "棚に立てられる穴がない"})
            raise SystemExit("棚に、届いて空いている穴がないか、運ぶ高さまで上げられません")
        if args.taught:  # 放す所を、jog でこの穴に教えた姿勢にする
            import jog

            row = jog.taught_row(place["index"] + 1, place["roll"], rack=Path(rack["path"]).name)
            if row is None:
                raise SystemExit(f"{place['index'] + 1} 番を「{jog.LABELS['2']}」として残した記録が"
                                 f"ありません（{jog.TAUGHT_SINCE} より後で、この棚の置き方のもの。"
                                 "scripts/jog.py で残してから）")
            planned = place
            place = taught_place(place, row, model, data)
            print(f"== 放す所を、{row['measured_at']} に教えた姿勢にする（計画から 前 "
                  f"{place['forward'] - planned['forward']:+.1f} 左 {place['left'] - planned['left']:+.1f} "
                  f"高さ {place['height'] - planned['height']:+.1f} mm、ひねり "
                  f"{place['roll'] - planned['roll']:+.1f}°、傾き "
                  f"{place['pitch'] - planned['pitch']:+.1f}°）")
        if args.mapped:  # 放す所を、ほかの穴に教えた正解から当てた姿勢にする（scripts/hole_map.py）
            import hole_map

            planned = place
            clear = hole_map.CLEAR_MM if args.stop_at_hole else 0.0
            place, guessed = hole_map.mapped_place(place, rack, chosen["shift"], model, data, clear)
            print(f"== 放す所を、ほかの {place['mapped']} 穴（{guessed['points']} 番）に教えた正解から"
                  f"当てた姿勢にする（計画から 前 {place['forward'] - planned['forward']:+.1f} 左 "
                  f"{place['left'] - planned['left']:+.1f} 高さ "
                  f"{place['height'] - clear - planned['height']:+.1f} "
                  f"mm、ひねり {place['roll'] - planned['roll']:+.1f}°）"
                  + (f"。止まるのは、当てた高さの {clear:.0f} mm 上" if clear else ""))
            if args.run:  # 当てた値は、動かす前に残す（あとで教えた正解と比べる）
                print(f"== 当てた値の記録：{hole_map.log_prediction(guessed, noted['run'])}")
        if args.seat:  # 当てた横の位置・ひねり・傾きのまま、通る高さと放す高さを決める（SEAT_* の説明）
            board = {**rack_obstacles({**rack, "filled": []})[0], "clear": SEAT_BOARD_CLEAR_MM}
            lying = []
            for tube in seen:
                if abs(tube["forward"] - chosen["tube_forward"]) <= 1.0 and \
                        abs(tube["left"] - chosen["tube_left"]) <= 1.0:
                    continue  # つかむチューブ
                a, b = _ends(tube)
                lying.append({"name": f"皿のチューブ（前 {tube['forward']:.0f} 左 {tube['left']:.0f}）",
                              "type": "capsule", "size": (TUBE_RADIUS_MM,), "clear": TRANSPORT_CLEAR_MM,
                              "fromto": (*map(float, a), TRAY_FLOOR_MM + 14.5, *map(float, b),
                                         TRAY_FLOOR_MM + 14.5)})
            grip = _grip_from_tip(chosen["shift"])
            place = {**place, "height": RACK_TOP_MM - SEAT_DEPTH_MM + grip,
                     "above": RACK_TOP_MM + SEAT_SLOW_ABOVE_MM + grip,  # ここから差し込む速さに落とす
                     "seat_above": SEAT_ABOVE_MM, "seat_obstacles": [board], "lying": lying}
    if phase == "stand":
        # 起こす所にいちばん近い、つかめる 1 本を選ぶ。起こして上下させたあと、元の所に元の向きで寝かせる
        if not args.tube:
            chosen = min(possible, key=lambda p: math.hypot(p["forward"] - STAND_SPOT[0],
                                                            p["left"] - STAND_SPOT[1]))
        lying = [tube for tube in seen if abs(tube["forward"] - chosen["tube_forward"]) > 1.0]
        if any(_to_segment(np.array(STAND_SPOT), *_ends(tube)) < 45.0 for tube in lying):
            raise SystemExit("起こす所の下に、ほかのチューブがあります")
        # つかむと、チューブは固定の爪まで寄る（先端から HELD_OFFSET_MM の所に来る）。元の所に寝かせるには、
        # その分だけ、放すときの先端をチューブの軸に近づける
        yaw = math.radians(chosen["tube_yaw_deg"])
        held_at = (np.array([chosen["tube_forward"], chosen["tube_left"]])
                   + np.array([math.cos(yaw), math.sin(yaw)]) * chosen["shift"])
        away = np.array([chosen["forward"], chosen["left"]]) - held_at
        back = held_at + away / np.linalg.norm(away) * HELD_OFFSET_MM
        place = {"forward": float(back[0]), "left": float(back[1]), "roll": chosen["roll"]}
        show_roll = stand_roll(chosen, model, data)
    if phase in ("out", "back"):
        for candidate in [chosen] if args.tube else ranked:
            lifts = reachable(candidate["forward"], candidate["left"], candidate["roll"], (OUT_CLEAR_MM,),
                              candidate["tilt"], model, data)
            grasp = (candidate["forward"], candidate["left"])
            if not lifts or cuts_near_axis([start, grasp, OUT_VIA[:2]]):
                continue
            place = (out_spot(candidate, taken, model, data) if phase == "out"
                     else random_drop(candidate, state["rng"], model, data))
            if place is not None:
                chosen = candidate
                break
        if place is None:
            if args.run:
                log({**noted, "result": "運ぶ先がない"})
            raise SystemExit("運ぶ高さまで上げられないか、運ぶ先に置ける場所がありません")
    for tube, p in zip(seen, plans, strict=True):
        note = "  爪を入れる場所がない" if p is None else ("  ← これをつかむ" if p is chosen else "")
        print(f"  前 {tube['forward']:.0f} 左 {tube['left']:.0f} mm、"
              f"蓋の向き {math.degrees(tube['yaw']):.0f}°" + note)
    if chosen["trouble"] == 1:
        print("== 隣を押さない持ち方がないので、押す持ち方でつかむ（つかんだあと、もう一度見直すこと）")
    if chosen["trouble"] == 2:
        print("== 隣とぴったり並んでいるので、固定の爪を 2 本の間に下ろして、割って入る")
    if chosen["shift"]:
        print(f"== 真ん中では爪が当たるので、蓋の側へ {chosen['shift']:.0f} mm ずらした所をつかむ")
    print(f"== 計画：先端を前 {chosen['forward']:.0f} 左 {chosen['left']:.0f} mm"
          f"（旋回軸から {chosen['distance']:.0f} mm）へ、"
          f"ひねり {chosen['roll']}°、傾き {chosen['tilt']:.0f}°、高さ {chosen['height']:.1f} mm。"
          f"爪とチューブの向きのずれ {chosen['jaw_off_deg']:.1f}°（モデル）")
    spot = {}
    if phase == "stand":
        print(f"== 起こす場所：先端を前 {STAND_SPOT[0]:.0f} 左 {STAND_SPOT[1]:.0f} mm へ。"
              f"工具を外へ水平に向け、ひねり {show_roll:+.0f}°。先端の高さを "
              + " → ".join(f"{height:.0f}" for height in STAND_HEIGHTS) + " mm と動かし、元の所に寝かせる")
    if phase == "out":
        lying = place["tube"]
        print(f"== 放す場所：先端を前 {place['forward']:.0f} 左 {place['left']:.0f} mm（皿の右の外）へ、"
              f"ひねり {place['roll']}°。"
              f"チューブは前 {lying['forward']:.0f} 左 {lying['left']:.0f} mm、"
              f"蓋の向き {math.degrees(lying['yaw']):.0f}° に寝る見込み")
        spot = {"place_forward": place["forward"], "place_left": place["left"], "place_roll": place["roll"],
                "place_height": chosen["height"], "place_yaw_deg": math.degrees(lying["yaw"])}
    if phase == "rack":
        hole = place["hole"]
        how = (f"と下ろし、チューブの先が上の板の穴に {RACK_RELEASE_DEPTH_MM:.0f} mm 入った所で放す"
               if args.release else "と差し込む")
        start_mm = f"{place['above']:.0f}"
        if args.seat:
            how = f"と止まらずに下ろし、チューブの先が上の板の {SEAT_DEPTH_MM:.0f} mm 下で放す"
            start_mm = f"{place['seat_above']:.0f} → {place['above']:.0f}"
        print(f"== 立てる穴：{place['index'] + 1} 番（前 {hole[0]:.0f} 左 {hole[1]:.0f} mm、"
              f"旋回軸から {math.hypot(*hole):.0f} mm）。蓋の側へ {chosen['shift']:.0f} mm ずらして持ち、"
              f"工具を水平・ひねり {place['roll']:+.0f}° で、先端 {start_mm} → "
              f"{place['height']:.0f} mm " + how)
        spot = {"place_forward": place["forward"], "place_left": place["left"], "place_roll": place["roll"],
                "place_height": place["height"], "place_yaw_deg": float(place["index"])}
    if phase == "back":
        print(f"== 落とす場所：先端を前 {place['forward']:.0f} 左 {place['left']:.0f} mm（皿の上）へ、"
              f"ひねり {place['roll']}°、蓋の向き {place['yaw_deg']:.0f}°、高さ {place['height']:.0f} mm")
        spot = {"place_forward": place["forward"], "place_left": place["left"], "place_roll": place["roll"],
                "place_height": place["height"], "place_yaw_deg": place["yaw_deg"]}

    outside = [note for note in [grasp_height_outside(chosen["distance"])] if note]
    if phase == "rack":
        span = fit_range(rack.get("camera", ""))
        end_label = "放す所" if args.release else "差し込み終わり"
        tips = {end_label: (place["forward"], place["left"], place["height"]),
                "穴の真上": (place["forward"], place["left"], place["above"]),
                "穴の上で待つ所": (*place["approach"], RACK_APPROACH_HEIGHT)}
        if args.seat:  # 止まらずに運ぶ：待つ所はなく、穴の真上の高い所を通る
            tips = {"放す所": (place["forward"], place["left"], place["height"]),
                    "穴の真上": (place["forward"], place["left"], place["above"]),
                    "穴の真上の通る所": (place["forward"], place["left"], place["seat_above"])}
        outside += outside_range(tips, span) if span else []
    if outside:
        print("== 注意：確かめた範囲の外で動かします（" + "；".join(outside) + "）")
    spot = {**spot, "outside": "；".join(outside)}

    began = datetime.now()
    if phase == "rack" and args.run and args.stop_at_hole:
        output, stopped = stop_at_hole(chosen, place, stand, start, end)
        noted = {**noted, **stopped}
    elif phase == "rack" and args.run and args.jog:
        output, jogged = jog_at_hole(chosen, place, stand, rack, start, end, from_lift=args.from_lift)
        noted = {**noted, **jogged}
    elif phase == "rack" and args.run and (args.teach or args.drop):
        output, taught = teach_at_hole(chosen, place, rack, start, end, drop=args.drop,
                                       from_lift=args.from_lift)
        noted = {**noted, **taught}
    elif phase == "rack" and args.run and args.seat:
        # つかんでから底の手前で放すまで、1 回で流す（持ち上げた所では止まらない。--seat の説明）。放したあと
        # 爪を離して抜くのは、leave_rack の手順に任せる（下）
        if RECORD:
            note_recording(**rack_identity(rack), teacher_plan=teacher_record(chosen, looks, len(seen)),
                           placement=placement_record(args.condition, args.placement, chosen))
            recording_frames(True)
        policy_start = None
        if args.policy_start:
            # 固定した待機へ入る準備（記録の外。チューブによらない動き）→ 始める前の確かめ
            # → 本体（準備の終わりの補正の状態から始める）
            recording_stage("prep")
            prep, state_file = go_start(rack)
            note_recording(prep=prep)
            recording_stage("start_check")
            start_check(chosen)
            policy_start = {"pose": START_POSE_FILE, "state": state_file}
        recording_stage("policy")
        output = call(command(chosen, run=True, place=place, standby=start, standby_end=end, until="開く",
                              policy_start=policy_start))
    elif phase == "rack" and args.run and not args.no_probe and not args.release:
        output, probed = insert_with_probe(chosen, place, stand, rack, start, end, model, data)
        noted = {**noted, **probed}
    else:
        if phase == "rack" and args.seat:
            print(f"== 実行するときは、つかんだら止まらずに、真上へ {SEAT_LIFT_MM:.0f} mm → 起こしながら"
                  f"穴の真上 {SEAT_ABOVE_MM:.0f} mm → 真下へ下ろし、チューブの先が上の板の "
                  f"{SEAT_DEPTH_MM:.0f} mm 下で止まって読み、放す。そこから先は scripts/leave_rack.py "
                  "--seated の道（固定の爪を離す → 真上へ抜く → 待機）で戻る（下の表の「開く」より後は、"
                  "この道では動かさない）")
        elif phase == "rack" and args.stop_at_hole:
            print("== 実行するときは、放す深さまで下ろしたら、放さずに止まる（そこから scripts/jog.py で"
                  "確かめる）。下の表の「開く」から後は動かさない")
        elif phase == "rack" and args.jog:
            print("== 実行するときは、穴の手前で止まり、そこから爪の向きを保ったまま、キーで少しずつ動かす"
                  "（scripts/jog.py）")
        elif phase == "rack" and args.drop:
            print("== 実行するときは、穴の手前で止まり、腕のトルクを切って、人がチューブを"
                  "穴の真上に合わせる。そこで 3 秒止めると、爪を一気に開いて落とす"
                  "（scripts/teach_holes.py --drop）")
        elif phase == "rack" and args.teach:
            print("== 実行するときは、穴の手前で止まり、腕のトルクを切って、人がチューブを"
                  "穴に底まで入れて教える（scripts/teach_holes.py --tube）。"
                  "教え終わったら、腕はチューブを持ったまま止まっている")
        elif phase == "rack" and args.release:
            print("== 実行するときは、チューブの先が上の板の穴に入る所まで下ろして放し、離れて待機へ戻る"
                  "（docs/success_criteria.md のやり方）。結果は見て scripts/record_outcome.py で残す")
        elif phase == "rack" and args.no_probe:
            print("== 穴を触らずに、カメラで読んだ穴の位置へそのまま差し込む（比べる用）")
        elif phase == "rack":
            print("== 実行するときは、穴の手前で止まり、つかんだチューブの先で穴を上から触って中心を"
                  "測ってから差し込む（触る前と後に、棚が動いていないかを見る）")
            for line in probe_plan(chosen, place, rack, model, data):
                print("   " + line)
        dry_start = None
        if args.policy_start and not args.run:  # 確認のみ：開始の姿勢にいるとして、本体の道を見る
            dry_start = {"pose": START_POSE_FILE, "now": start_pose_values()[0]}
        output = call(command(chosen, run=args.run, place=place, standby=start, standby_end=end,
                              show_roll=show_roll,
                              until="開く" if args.seat else ("持ち上げる" if args.hold else None),
                              policy_start=dry_start))
    noted = {**noted, "speed": SPEED, "seconds": (datetime.now() - began).total_seconds()}
    if not args.run:
        return "stop"
    rows = _rows(output)
    grip = {row["label"]: int(row["arrived"]) for row in rows if row["joint"] == "6"}
    result = verdict(rows)
    if "taught" in noted:  # 教えた回は、棚に立てたことにしない（チューブは腕が持ったまま）
        result = f"教えた {noted['taught']} 回（{result}）"
    if "stopped" in noted:  # 放さずに止めた回も、棚に立てたことにしない
        result = f"放す深さで止めた（{result}）"
    if "jogged" in noted:  # ジョグの回も、棚に立てたことにしない（何をしたかは data/raw/jog_tube_日付.csv）
        result = f"ジョグ（{result}）"
    if "dropped" in noted:  # 落とした回も、立ったかどうかは目で見て決める
        result = (f"{noted['dropped']} 番の真上で落とした（{result}）" if noted["dropped"]
                  else f"落とさなかった（{result}）")
    print("== 結果：" + result)
    if phase == "rack" and "probe_dx" in noted:
        # 立てたあとの蓋の位置（腕は待機に戻っている）。カメラで読んだ穴の位置と、カメラで比べる。
        # 蓋（121 mm）と板（55 mm）は高さが違うので、カメラの高さの換算の誤差は残る（2026-10-15、手で縦に
        # 立てたチューブでも、棚を動かす前の 5 番の穴で 11.4 mm 出た）。目安として残す
        seen = find_cap_top(capture(), np.array([*place["hole"], RACK_CAP_TOP_MM]))
        if seen is None:
            print("== 立てたあと：蓋が見つかりませんでした")
        else:
            spot = {**spot, "after_forward": seen[0], "after_left": seen[1]}
            off = np.subtract(seen, place["hole"])
            print(f"== 立てたあと：蓋は、カメラで読んだ穴の中心から 前 {off[0]:+.1f} 左 {off[1]:+.1f} mm"
                  "（カメラ同士。高さの換算の誤差が残るので目安）")
    if phase == "pick" and not args.image and not args.hold:
        # 元の場所に戻したときは、もう一度見て、つかむ前からどれだけ動いたかを残す（腕は待機に戻っている）
        again = [in_arm(tube) for tube in find_tubes(capture())]
        near = min(again, default=None, key=lambda tube: math.hypot(tube["forward"] - chosen["tube_forward"],
                                                                   tube["left"] - chosen["tube_left"]))
        if near is not None:
            spot = {"after_forward": near["forward"], "after_left": near["left"],
                    "after_yaw_deg": math.degrees(near["yaw"])}
            turned = (spot["after_yaw_deg"] - chosen["tube_yaw_deg"] + 180.0) % 360.0 - 180.0
            moved = math.hypot(near["forward"] - chosen["tube_forward"], near["left"] - chosen["tube_left"])
            print(f"== 戻したあと：つかむ前から {moved:.1f} mm、向きは {turned:+.1f}° 動いた")
    where = log({**chosen, **spot, **noted, "grip_closed": grip.get("閉じる", ""),
                 "grip_lifted": grip.get("持ち上げる", ""),
                 "grip_shown": min((v for k, v in grip.items() if k.startswith("見せる")), default=""),
                 "grip_placed": grip.get("放す前", ""), "result": result.split("（")[0]})
    print(f"== 記録：{where}")
    if RECORD and phase == "rack" and args.run and args.seat and "開く" not in grip:
        recording_frames(False)
        note_recording(policy_outcome="stopped", retreat_outcome="not_attempted", reason=result)
    if phase == "rack" and args.run and (args.release or (args.seat and "開く" in grip)):
        # 放した結果は、見てから別の表に残す
        trial = trial_row(noted["run"], rack, place, rows, still, stops_file=Path(_written(output)).name,
                          depth=SEAT_DEPTH_MM if args.seat else RACK_RELEASE_DEPTH_MM,
                          planned=planned if args.seat else None)
        returned = True
        if args.seat:
            # 放したあと、腕は底の手前でチューブを放した所にいる。根本の側へ逃がして真上へ抜き、待機へ戻るのは
            # leave_rack の手順（チューブは底まで入って立っているとみなす）
            back = subprocess.run([sys.executable, str(ROOT / "scripts" / "leave_rack.py"), "--run",
                                   "--seated"], cwd=ROOT)
            returned = back.returncode == 0
            if RECORD:  # 方策の区間（放すまで）と、戻りを分けて残す。座ったかは、見てから足す
                recording_frames(False)
                note_recording(policy_outcome="unknown", retreat_outcome="success" if returned else "failed",
                               rack_trial_run=noted["run"],
                               reason="放した（座ったかは見て確かめる）"
                               + ("" if returned else "。戻りの検査で止まった"))
        if trial is None:
            print("== 放す所まで行かずに止まったので、放した回の記録には残しません")
        else:
            saved = log_released(trial, returned, lambda: save_look(capture(), "rack_trial"))
            print(f"== 放した回の記録：{saved}")
            print("== 見た結果を残してください：python scripts/record_outcome.py "
                  f"--run {noted['run']} --result seated|tilted|fell|outside")
        if not returned:
            raise SystemExit("待機の場所へ戻れませんでした。腕は棚の上で保持しています（上の出力を見て、"
                             "scripts/leave_rack.py --seated で確かめてから戻す）")
    state["at"] = end or start
    if phase in ("pick", "stand") or not result.startswith("つかんで持ち上げました"):
        return "stop"
    if phase == "out":
        state["outside"].append(place["tube"])
    if phase == "rack":
        rack["filled"] = sorted({*rack["filled"], place["index"]})
        save_rack(rack, Path(rack["path"]))
    state["expected"] = len(seen) - 1
    return "done"


def main() -> None:
    global ROLL_AT_CENTRE, SPEED, TILT_SPEED, LOG_MOTION
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="実際に動かす（既定は、計画を表示するだけ）")
    parser.add_argument("--image", type=Path, help="カメラの代わりに、この画像を使う（計画の確認用）")
    parser.add_argument("--tube", type=int, metavar="番号",
                        help="表示された順で、この番号のチューブをつかむ（既定は、手間の少ないものを自動で選ぶ）")
    parser.add_argument("--out", action="store_true",
                        help="元の場所に戻さず、皿の右の外へ運んで放す。皿が空になるまで繰り返す")
    parser.add_argument("--back", action="store_true",
                        help="皿の右の外にあるチューブを、皿の上のでたらめな所へ運んで落とす。外が空になるまで繰り返す")
    parser.add_argument("--stand", action="store_true",
                        help="皿の右の外の 1 本をつかみ、縦に起こして持ち、元の所に寝かせる")
    parser.add_argument("--rack", action="store_true",
                        help="皿の上のチューブをつかみ、縦に起こして棚の穴に立てる。皿が空になるか、穴がなくなるまで")
    parser.add_argument("--locate-rack", action="store_true",
                        help="今の画像から棚の位置を読んで保存する（腕は動かない）。棚を空にし、机の目印が"
                             "全部見える状態で。穴は格子で合わせたカメラで読み、CAMERA_ARM_FILE の変換で"
                             "腕の座標に直す")
    parser.add_argument("--locate-rack-fit", type=Path, metavar="camera_arm.json",
                        help="--locate-rack と同じだが、腕の座標に直す変換に、このファイル"
                             "（scripts/camera_arm_fit.py の結果）を使う")
    parser.add_argument("--once", action="store_true", help="1 本だけ動かして終わる")
    parser.add_argument("--teach", action="store_true",
                        help="--rack --once と一緒に：穴の手前で止まり、人が腕を手で動かして"
                             "チューブを穴に底まで入れ、その姿勢を正解として残す"
                             "（scripts/teach_holes.py --tube）")
    parser.add_argument("--drop", action="store_true",
                        help="--rack --once と一緒に：穴の手前で止まり、人が腕を手で動かして"
                             "チューブを穴の真上に合わせ、そこで止めると爪を一気に開いて落とす"
                             "（scripts/teach_holes.py --drop）")
    parser.add_argument("--grip-shift", type=float, metavar="mm",
                        help="つかむ所の、真ん中から蓋の側へのずらしを、この値だけにする"
                             "（皿の上で --hold でつかんだ 1 本を --from-lift で棚へ運ぶときは 0）")
    parser.add_argument("--hold", action="store_true",
                        help="皿の上の 1 本をつかんで持ち上げたら、元の場所に戻さず、持ったまま止まる")
    parser.add_argument("--jog", action="store_true",
                        help="--rack --once と一緒に：穴の手前で止まり、そこから爪の向きを保ったまま、"
                             "キーで少しずつ動かす（scripts/jog.py。自分の端末で ssh -t して動かす）")
    parser.add_argument("--from-lift", action="store_true",
                        help="--drop か --teach と、--image（止まった実行が待機の場所で撮った写真）と一緒に："
                             "持ち上げた所で止まった実行の続きから、つかみ直さずに穴の手前へ運ぶ")
    parser.add_argument("--no-probe", action="store_true",
                        help="--rack で、穴を触らずに、カメラで読んだ穴の位置へそのまま差し込む（比べる用）")
    parser.add_argument("--taught", action="store_true",
                        help="--rack --once と一緒に：放す所を、scripts/jog.py でその穴に教えた姿勢"
                             "（放す深さで真上として残した、いちばん新しい記録）にする")
    parser.add_argument("--mapped", action="store_true",
                        help="--rack --once と一緒に：放す所を、ほかの穴に教えた正解から当てた姿勢にする"
                             "（scripts/hole_map.py）。--stop-at-hole と一緒なら、当てた高さの 25 mm 上で"
                             "止まる")
    parser.add_argument("--stop-at-hole", action="store_true",
                        help="--rack --once と一緒に：つかんで運び、放す深さまで下ろしたら、放さずに止まる"
                             "（そこから scripts/jog.py で確かめる）")
    parser.add_argument("--seat", action="store_true",
                        help="--rack --once --mapped と一緒に：つかんだら止まらずに穴の真上へ運び、"
                             "真下へ下ろして、チューブの先が上の板の SEAT_DEPTH_MM 下で放す。そのあと "
                             "scripts/leave_rack.py --seated の道で待機へ戻る。1 回ごとに "
                             "data/raw/rack_trial_日付.csv に残し、見た結果は "
                             "scripts/record_outcome.py で足す")
    parser.add_argument("--release", action="store_true",
                        help="--rack で、チューブの先が上の板の穴に RACK_RELEASE_DEPTH_MM（5 mm）入った所まで"
                             "下ろして放す（docs/success_criteria.md のやり方。触って探さない）。1 回ごとに "
                             "data/raw/rack_trial_日付.csv に残し、見た結果は "
                             "scripts/record_outcome.py で足す")
    parser.add_argument("--resume", action="store_true",
                        help="棚の穴の手前でチューブを持ったまま止まったとき、触って差し込む所から続ける")
    parser.add_argument("--hole", type=int, metavar="番号",
                        help="--rack で、この番号の穴に立てる（表示される番号。"
                             "既定は、届く穴のうち遠いものから）")
    parser.add_argument("--cycles", type=int, default=0, metavar="回",
                        help="「全部外へ出す（--out）→ 全部落として戻す（--back）」を、この回数だけ繰り返す")
    parser.add_argument("--seed", type=int, help="落とす場所を決める乱数の種（既定は、毎回違う）")
    parser.add_argument("--speed", type=float, default=SPEED, metavar="倍",
                        help="動き全体を速くする倍率（既定 3）。止まって待つ時間は変えない")
    parser.add_argument("--tilt-speed", type=float, default=TILT_SPEED, metavar="倍",
                        help="縦に起こす区間の速さの上限（既定 3）。全体を速くしても、ここまでにする")
    parser.add_argument("--log-motion", action="store_true",
                        help="動いている最中の関節の位置を data/raw/stream_*.csv に残す（遅れを調べるとき）")
    parser.add_argument("--record", action="store_true",
                        help="模倣学習の生記録を ~/so101-il-data/raw/日付_番号/ に残す"
                             "（--seat --run のときだけ）。"
                             "カメラ係（scripts/camera_record.py）を先に起動し、つかんで放すまでの補正前の狙い・送った"
                             "指令・読んだ関節・画像を、同じ単調時計で残す。戻りは画像だけ")
    parser.add_argument("--condition", default="collect_check", help="--record：この回の条件の名前")
    parser.add_argument("--data-split", choices=("train", "dev", "eval"), default="train",
                        help="--record：使い道（既定 train）")
    import episode_log

    parser.add_argument("--purpose", default="collection_check", choices=episode_log.PURPOSES,
                        help="--record：この回の目的"
                             "（既定 collection_check＝記録の品質を調べる回。評価には混ぜない）")
    parser.add_argument("--policy-start", choices=("fixed-standby-v1",),
                        help="--seat：固定した待機（data/raw/start_pose_20261116.json）から始める。準備で同じ向きから"
                             "そこへ入り、始める前に関節とチューブを確かめてから、一続きで流す（模倣学習の学習区間）")
    parser.add_argument("--placement", type=float, nargs=3, metavar=("前", "左", "向き"),
                        help="--record：計画した置き方（チューブの中心[mm]と蓋の向き[度]）。検出した値との差を残す")
    parser.add_argument("--roll-at-centre", action="store_true",
                        help="比べる用：手首のひねりを、直す前の決め方（先端がチューブの真上にあるとして）で決める")
    parser.add_argument("--push", type=float, nargs="?", const=35.0, metavar="距離",
                        help="つかまずに、いちばん近い 1 本を横へこの距離[mm]だけ押す（既定 35）。試し用")
    args = parser.parse_args()

    import random

    from repeatability import _scene

    ROLL_AT_CENTRE, SPEED = args.roll_at_centre, args.speed
    TILT_SPEED, LOG_MOTION = args.tilt_speed, args.log_motion
    if (args.teach or args.drop or args.jog) and not (args.rack and args.once):
        raise SystemExit("--teach、--drop、--jog は --rack --once と一緒に使います"
                         "（1 本を持って、穴の手前で止まる）")
    if sum((args.teach, args.drop, args.jog)) > 1:
        raise SystemExit("--teach、--drop、--jog は、どれか 1 つだけ使います")
    others = (args.teach, args.drop, args.jog, args.no_probe, args.resume)
    if args.release and (not args.rack or any(others)):
        raise SystemExit("--release は --rack と一緒に使い、--teach、--drop、--jog、--no-probe、--resume とは"
                         "一緒に使いません")
    if (args.taught or args.mapped or args.stop_at_hole) and not (args.rack and args.once):
        raise SystemExit("--taught、--mapped、--stop-at-hole は --rack --once と一緒に使います")
    if args.taught and args.mapped:
        raise SystemExit("--taught と --mapped は、どちらか 1 つだけ使います")
    if args.stop_at_hole and any((args.teach, args.drop, args.jog, args.release, args.no_probe)):
        raise SystemExit("--stop-at-hole は、--teach、--drop、--jog、--release、--no-probe とは"
                         "一緒に使いません")
    if args.seat and not (args.rack and args.once and args.mapped):
        raise SystemExit("--seat は --rack --once --mapped と一緒に使います（放す所は、教えた穴から当てる）")
    if args.seat and any((args.teach, args.drop, args.jog, args.release, args.no_probe, args.stop_at_hole,
                          args.resume, args.hold)):
        raise SystemExit("--seat は、--teach、--drop、--jog、--release、--no-probe、--stop-at-hole、"
                         "--resume、--hold とは一緒に使いません")
    if args.record and not (args.seat and args.run):
        raise SystemExit("--record は --seat --run と一緒に使います（つかんで放すまでの 1 回を記録する）")
    if args.placement and not args.record:
        raise SystemExit("--placement は --record と一緒に使います")
    if args.policy_start and not args.seat:
        raise SystemExit("--policy-start は --seat と一緒に使います")
    if args.from_lift and not (args.image and (args.teach or args.drop or args.jog)):
        raise SystemExit("--from-lift は、--drop か --teach と、止まった実行の写真（--image）と"
                         "一緒に使います")
    model, data = _scene()
    # run は、このコマンド 1 回ぶんの番号（始めた時刻）。記録の表で、同じ並べ方からの試みをまとめるのに使う
    state = {"outside": [], "expected": None, "rng": random.Random(args.seed), "matched": False,
             "run": f"{datetime.now():%H%M%S}", "at": None}
    # 最初に撮るより前に、カメラ係を起動する（camera_lock がカメラを開いたままにしないように）
    if args.record:
        start_recording(state["run"], args)
    if args.resume:
        if not args.run:
            raise SystemExit("--resume は --run と一緒に使います（続きを動かす）")
        resume_rack(model, data)
        return
    if args.locate_rack or args.locate_rack_fit:
        source = args.locate_rack_fit or CAMERA_ARM_FILE
        image = cv2.imread(str(args.image)) if args.image else camera_lock.measuring_frame()
        found = locate_rack_fit(image, json.loads(source.read_text(encoding="utf-8")), source.name)
        where = save_rack(found)
        forward, left = found["centre"]
        print(f"== 棚：中心 前 {forward:.0f} 左 {left:.0f} mm、列の向き {found['angle_deg']:.1f}°、"
              f"上の板は腕の座標で {found['plate_in_arm_mm']:.0f} mm（変換 {source.name}）。"
              f"見つけた穴 {found['seen_holes']} 個、並びの残差 {found['rms_mm']:.2f} mm、"
              f"1 つ抜きの残差の最大 {max(found['hole_loo_mm']):.2f} mm"
              f"（許すのは {found['hole_gate_mm']:.2f}）、机の目印の食い違いの最大 "
              f"{max(found['marker_offsets_mm'].values()):.2f} mm。書きました: {where}")
        return
    single = ("rack" if args.rack else "stand" if args.stand else "back" if args.back
              else "out" if args.out else "pick")
    phases = ["out", "back"] * args.cycles or [single]
    moved, before = [], None
    for phase in phases:
        state.update(outside=[], expected=None)
        if phase == "out" and before != "back":
            if args.run:
                state["outside"] = survey_outside()  # 落として戻した直後なら、外は空だと分かっている
                state["at"] = STANDBY_BACK
            else:
                print("== 計画の表示だけなので、皿の右の外にもうあるチューブは確かめていません")
        before = phase
        count, last = 0, "done"
        limit = MAX_OUT if phase in ("out", "back", "rack") and not args.once else 1
        while last == "done" and count < limit:
            last = attempt(args, model, data, state, phase)
            count += last == "done"
        moved.append((phase, count))
        if last == "stop" or args.once:
            break
    if args.run and phases[0] in ("out", "back", "rack") and not (args.teach or args.drop or args.jog):
        names = {"out": "外へ出した", "back": "皿へ落とした", "rack": "棚に立てた"}
        print("== まとめ：" + "、".join(f"{names[phase]} {count} 本" for phase, count in moved))


def run_main() -> None:
    """main を流す。--record で止まったときは、表示した理由を記録の reason にも残す（締めるのは atexit）。"""
    try:
        main()
    except SystemExit as stop:
        if RECORD and isinstance(stop.code, str):
            note_recording(reason=stop.code)
        raise


if __name__ == "__main__":
    run_main()
