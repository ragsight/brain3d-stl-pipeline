#!/usr/bin/env python3
import argparse
import gc
import math
import os

# VTKインポート前にOSMesaオフスクリーン描画を固定（ヘッドレスDockerでのEGLエラー防止）
os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkOSOpenGLRenderWindow")

import matplotlib
import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw, ImageFont

import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
from vtkmodules.vtkCommonCore import VTK_FLOAT, VTK_UNSIGNED_CHAR
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersCore import (
    vtkCleanPolyData,
    vtkDecimatePro,
    vtkFeatureEdges,
    vtkFlyingEdges3D,
    vtkPolyDataConnectivityFilter,
    vtkPolyDataNormals,
    vtkReverseSense,
    vtkTriangleFilter,
)
from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkImagingStencil import vtkImageStencil, vtkPolyDataToImageStencil
from vtkmodules.vtkIOGeometry import vtkSTLReader, vtkSTLWriter
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkLightKit,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkRenderWindow,
    vtkWindowToImageFilter,
)
from vtkmodules.vtkRenderingOpenGL2 import vtkRenderStepsPass, vtkSSAOPass
from vtkmodules.util import numpy_support

# ==============================================================================
# 【調整パラメータ】メロンパンサイズ・フラッシュ埋め込み蝶番・磁石・スタンド設計
# ==============================================================================
AUTO_LEVEL_HEAD = True                   # True: lh_pial / rh_pial から左右傾き・首振りを自動水平補正
SDF_SPACING_MM = 0.65                    # 脳ケースのSDF内部解像度 [mm]（0.60〜0.70推奨）
STAND_SPACING_MM = 0.50                  # スタンドのSDF解像度 [mm]
PIN_SPACING_MM = 0.30                    # ピン類のSDF解像度 [mm]
DECIMATE_ERROR_MM = 0.08                 # ポリゴン削減の絶対誤差上限 [mm]（穴・平面精度を厳守）
MAX_BED_MM = 216.0                       # 1パーツの推奨最大寸法 [mm]（220mmベッド向け安全枠）

# メロンパン空洞プリセット（包装袋ごと収納できる余裕込み）
MELONPAN_PRESETS = {
    "standard": {
        "label": "標準メロンパン (包装込み φ120×H60mm対応)",
        "cav_w": 132.0,                  # 内寸幅 X [mm]
        "cav_d": 126.0,                  # 内寸奥行 Y [mm]
        "cav_h": 72.0,                   # 内寸高さ Z [mm]（下壁30mm + 45°ドーム天井42mm）
        "wall_h": 30.0,
        "corner_r": 48.0,
        "y_cut_offset": -22.0,           # 空洞中心から前方22mmで切断（開口幅131.0mm維持＋前方テーパーで蝶番を正面隠蔽）
        "min_wall": 5.0,                 # 最小シェル壁厚 [mm]
        "bread_rx": 60.0,                # プレビュー用仮想メロンパン半径 [mm]
        "bread_rz": 30.0,
    },
    "mini": {
        "label": "ミニメロンパン / 小ぶり菓子パン (包装込み φ95×H50mm対応)",
        "cav_w": 106.0,
        "cav_d": 102.0,
        "cav_h": 60.0,
        "wall_h": 25.0,
        "corner_r": 38.0,
        "y_cut_offset": -18.0,           # 開口幅105.3mm維持＋前方テーパー隠蔽
        "min_wall": 4.5,
        "bread_rx": 48.0,
        "bread_rz": 25.0,
    },
}

# 埋め込みフラッシュ・3段ナックル蝶番設定（赤道密着・正面シルエット内隠蔽＋上下45°テーパー仕上げ）
# 付属φ3.2mm Dピン または 市販 M3×40mmネジ / φ3mmステンレス・真鍮丸棒に対応（底付き段付き穴＋底面押出穴）
HINGE_HEIGHT_MM = 42.0                   # ちょうつがい総高 [mm]（赤道にピタッと収まるコンパクト設計）
HINGE_BOT_KNUCKLE_MM = 12.0              # 背面下ナックル高 [mm]
HINGE_TOP_KNUCKLE_MM = 12.0              # 背面上ナックル高 [mm]
HINGE_AXIAL_GAP_MM = 0.35                # ナックル間の上下クリアランス [mm]（扉の垂れ下がり低減）
HINGE_BARREL_R = 4.00                    # ナックル外半径 [mm]（外径φ8.0mm：肉厚2.25mm＝0.4mmノズル約5.6層）
HINGE_BORE_R = 1.75                      # ピン穴半径 [mm]（穴径 φ3.5mm：付属φ3.2mmピン・M3/φ3mm金属棒対応）
HINGE_PIN_R = 1.60                       # 印刷蝶番ピン軸半径 [mm]（軸径 φ3.2mm・片側クリアランス0.15mm）
HINGE_PIN_HEAD_R = 3.00                  # ピン頭半径 [mm]（φ6.0mm：バレルφ8.0mm内に完全収容）
HINGE_PIN_HEAD_LEN = 2.20                # ピン頭高さ [mm]
HINGE_BOT_CONE_H = 2.80                  # 下ナックル下の45°自己支持テーパー高 [mm]（サポート低減＋横顔スッキリ）
HINGE_TOP_CHAMFER_H = 1.60               # 上ナックル上の45°面取り高 [mm]
HINGE_EJECT_BORE_R = 0.95                # 底面からのピン押し出し用小穴半径 [mm]（φ1.9mm：落下防止＋分解可能）
HINGE_RELIEF_GAP = 0.65                  # 対向ナックル逃げ溝の半径余裕 [mm]

# 扉合わせ面クリアランス ＆ ネオジム磁石ポケット（100均・市販定番 φ6×3mm 用）
DOOR_MIDLINE_GAP_MM = 0.50               # 左右扉の正中隙間（片側 0.25mm）
DOOR_CORONAL_GAP_MM = 0.30               # 背面本体と扉の隙間（片側 0.15mm）
MAGNET_POCKET_R = 3.20                   # φ6.4mm ポケット（φ6.0mm磁石＋接着クリアランス）
MAGNET_POCKET_DEPTH = 3.70               # 深さ 3.7mm（3.0mm磁石を0.7mm奥へ退避し閉時ギャップ1.7mm→片手開閉OKの最適吸着力）

# スタンド ＆ ホゾ差しピンロック接合設定
STAND_BASE_RADIUS_MM = 82.0              # ベース円盤半径 [mm]（直径164mm：安定性・片手開閉耐性を大幅強化）
STAND_BASE_THICK_MM = 6.5                # 通常ベース厚 [mm]（ウエイトザグリ無し時）
STAND_BASE_CHAMFER_MM = 2.2              # 通常ベース外周面取り [mm]
STAND_MIN_HEIGHT_MM = 58.0               # ベース底面〜脳取付座面までの最小高さ [mm]

# オプション：ホームセンター定番 鉄製平ワッシャー用 底面ウエイトザグリ設計（--ballast_recess で有効化）
# 対応おもり：JIS M16並 平座金(φ32×2.6mm・穴φ17mm) × 16枚(約190g) または 建築用丸座金 M12用(φ32×3.2mm・穴φ13mm) × 16枚(約270g)
BALLAST_BASE_THICK_MM = 9.6              # ウエイトザグリ有り時のベース厚 [mm]（天井肉厚3.0mm確保）
BALLAST_BASE_CHAMFER_MM = 2.8            # ウエイトザグリ有り時の外周面取り [mm]（側面を薄く見せる）
BALLAST_POCKET_COUNT = 8                 # 円周上のポケット数
BALLAST_RING_RADIUS_MM = 58.0            # ポケット中心の配置半径 [mm]（中央φ82.4mmをID刻印用に完全温存）
BALLAST_POCKET_R = 16.8                  # ポケット外半径 [mm]（φ33.6mm：φ32mmワッシャー＋余裕）
BALLAST_PIN_R = 5.5                      # ポケット中央の支持ピン半径 [mm]（φ11mm：穴φ13/17mmに適合＋11.3mm架橋でサポート完全不要）
BALLAST_POCKET_DEPTH_MM = 6.6            # ポケット深さ [mm]（2.6〜3.2mm厚ワッシャー2枚重ねがツライチ収納）

TENON_HX = 11.0                          # ホゾ半幅 X [mm]（22mm）
TENON_HY = 8.0                           # ホゾ半奥行 Y [mm]（16mm）
TENON_CHAMFER = 3.2                      # ホゾ角面取り [mm]（回転・誤挿入防止）
TENON_HEIGHT = 14.5                      # ホゾ高さ [mm]
SOCKET_CLEARANCE = 0.16                  # ホゾ穴の片側クリアランス [mm]（ガタつき半減＆接着時にも最適）
SOCKET_DEPTH = 15.2                      # ホゾ穴深さ [mm]
BOSS_RX = 17.5                           # 脳背面底の受け座X半径 [mm]（幅35mm）
BOSS_RY = 14.5                           # 脳背面底の受け座Y半径 [mm]（奥行29mm）
LOCK_PIN_Z_OFFSET = 7.5                  # 座面からの横ロックピン高さ [mm]
LOCK_BORE_R = 2.15                       # 横ロックピン穴半径 [mm]（φ4.3mm・45°ティアドロップ形状・市販M4×40mmネジ互換）
LOCK_PIN_R = 2.00                        # 印刷スタンド固定ロックピン軸半径 [mm]（軸径 φ4.0mm・独立定義）

# プレビュー画像設定
EXPORT_PREVIEW_PNG = True
PREVIEW_PANEL_SIZE = 460
PREVIEW_BG_COLOR = (1.0, 1.0, 1.0)
PREVIEW_BRAIN_COLOR = (0.83, 0.72, 0.44)  # 「金の脳」オマージュのゴールド調（ライトグレーなら(0.76,0.78,0.80)）
PREVIEW_STAND_COLOR = (0.20, 0.22, 0.25)  # マットチャコール
PREVIEW_BREAD_COLOR = (0.86, 0.67, 0.32)  # 仮想メロンパン色
# ==============================================================================


def normalize_vec(v):
    arr = np.asarray(v, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        raise ValueError(f"ゼロベクトルは指定できません: {v}")
    return arr / norm


def read_stl(filepath):
    reader = vtkSTLReader()
    reader.SetFileName(filepath)
    reader.Update()
    poly = reader.GetOutput()
    if poly is None or poly.GetNumberOfCells() == 0:
        raise RuntimeError(f"STLの読み込みに失敗しました（空メッシュ）: {filepath}")
    return poly


def write_stl(poly, filepath):
    writer = vtkSTLWriter()
    writer.SetFileName(filepath)
    writer.SetInputData(poly)
    writer.SetFileTypeToBinary()
    if writer.Write() != 1:
        raise RuntimeError(f"STLの書き出しに失敗しました: {filepath}")


def count_mesh_defects(poly):
    fe = vtkFeatureEdges()
    fe.SetInputData(poly)
    fe.BoundaryEdgesOn()
    fe.NonManifoldEdgesOn()
    fe.FeatureEdgesOff()
    fe.ManifoldEdgesOff()
    fe.Update()
    return int(fe.GetOutput().GetNumberOfCells())


def apply_linear_transform(poly, mat3x3, offset3):
    M = np.asarray(mat3x3, dtype=np.float64)
    t = np.asarray(offset3, dtype=np.float64)
    vtk_mat = vtkMatrix4x4()
    for r in range(3):
        for c in range(3):
            vtk_mat.SetElement(r, c, float(M[r, c]))
        vtk_mat.SetElement(r, 3, float(t[r]))
    vtk_mat.SetElement(3, 0, 0.0)
    vtk_mat.SetElement(3, 1, 0.0)
    vtk_mat.SetElement(3, 2, 0.0)
    vtk_mat.SetElement(3, 3, 1.0)

    tf = vtkTransform()
    tf.SetMatrix(vtk_mat)
    f = vtkTransformPolyDataFilter()
    f.SetInputData(poly)
    f.SetTransform(tf)
    f.Update()
    return f.GetOutput()


def translate_poly(poly, dx, dy, dz):
    return apply_linear_transform(poly, np.eye(3), (dx, dy, dz))


def load_brain_component_polys(case_dir):
    """個別閉曲面STLを優先読込（重なり部の偶数パリティ穴あきを防止）。無ければWholeBrain_Combined.stlを使用。"""
    candidates = [
        "lh_pial.stl",
        "rh_pial.stl",
        "AutoBrain_ALL_Combined.stl",
        os.path.join("parts", "AutoBrain_CorpusCallosum.stl"),
    ]
    polys = [read_stl(os.path.join(case_dir, rel)) for rel in candidates if os.path.exists(os.path.join(case_dir, rel))]
    if polys:
        return polys
    whole_path = os.path.join(case_dir, "WholeBrain_Combined.stl")
    if os.path.exists(whole_path):
        return [read_stl(whole_path)]
    raise FileNotFoundError(f"脳STLファイルが見つかりません: {case_dir}")


def estimate_midline_alignment(case_dir):
    """lh_pial.stl と rh_pial.stl の大脳縦裂から正中矢状面を検出し水平補正行列と代表点を返す"""
    lh_path = os.path.join(case_dir, "lh_pial.stl")
    rh_path = os.path.join(case_dir, "rh_pial.stl")
    if not (os.path.exists(lh_path) and os.path.exists(rh_path)):
        print("  [傾き自動補正] lh_pial.stl / rh_pial.stl が見つからないためスキップします。")
        return np.eye(3, dtype=np.float64), None

    lh_pts_all = numpy_support.vtk_to_numpy(read_stl(lh_path).GetPoints().GetData()).astype(np.float64)
    rh_pts_all = numpy_support.vtk_to_numpy(read_stl(rh_path).GetPoints().GetData()).astype(np.float64)
    if len(lh_pts_all) < 100 or len(rh_pts_all) < 100:
        return np.eye(3, dtype=np.float64), None

    n_sample = 3500
    pts_l = lh_pts_all[np.linspace(0, len(lh_pts_all) - 1, min(n_sample, len(lh_pts_all)), dtype=int)].astype(np.float32)
    pts_r = rh_pts_all[np.linspace(0, len(rh_pts_all) - 1, min(n_sample, len(rh_pts_all)), dtype=int)].astype(np.float32)
    v_lr = normalize_vec(pts_l.mean(axis=0).astype(np.float64) - pts_r.mean(axis=0).astype(np.float64))

    min_sq = np.empty(len(pts_l), dtype=np.float32)
    min_idx = np.empty(len(pts_l), dtype=np.int32)
    r_sq = np.sum(pts_r * pts_r, axis=1)
    for s in range(0, len(pts_l), 500):
        pl = pts_l[s : s + 500]
        l_sq = np.sum(pl * pl, axis=1, keepdims=True)
        d2 = np.maximum(0.0, l_sq + r_sq[None, :] - 2.0 * (pl @ pts_r.T))
        mi = np.argmin(d2, axis=1)
        min_idx[s : s + 500] = mi
        min_sq[s : s + 500] = d2[np.arange(len(pl)), mi]

    min_dist = np.sqrt(min_sq)
    mask = min_dist <= 10.0
    if int(mask.sum()) < 200:
        mask = min_dist <= min(25.0, float(np.percentile(min_dist, 12.0)))

    if int(mask.sum()) < 50:
        n_msp = v_lr
        m0 = 0.5 * (pts_l.mean(axis=0).astype(np.float64) + pts_r.mean(axis=0).astype(np.float64))
    else:
        mids = 0.5 * (pts_l[mask].astype(np.float64) + pts_r[min_idx[mask]].astype(np.float64))
        m0 = mids.mean(axis=0)
        _, _, vh = np.linalg.svd(mids - m0, full_matrices=False)
        n_msp = normalize_vec(vh[-1])
        resid = np.abs((mids - m0) @ n_msp)
        inliers = mids[resid <= max(2.0, float(np.percentile(resid, 75.0)) * 1.4)]
        if len(inliers) >= 50:
            m0 = inliers.mean(axis=0)
            _, _, vh2 = np.linalg.svd(inliers - m0, full_matrices=False)
            n_msp = normalize_vec(vh2[-1])

    if float(np.dot(n_msp, v_lr)) < 0.0:
        n_msp = -n_msp

    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(n_msp[0])))))
    if ang_deg > 40.0:
        return np.eye(3, dtype=np.float64), None

    x_anat = n_msp
    z_anat = normalize_vec(np.array([0.0, 0.0, 1.0], dtype=np.float64) - x_anat[2] * x_anat)
    y_anat = normalize_vec(np.cross(z_anat, x_anat))
    R_align = np.vstack([x_anat, y_anat, z_anat])

    roll_deg = math.degrees(math.atan2(x_anat[2], x_anat[0]))
    yaw_deg = math.degrees(math.atan2(x_anat[1], x_anat[0]))
    print(f"  [傾き自動補正] 正中矢状面を検出 -> ロール {roll_deg:+.1f}°, ヨー {yaw_deg:+.1f}° を水平補正")
    return R_align, m0


def compute_combined_bounds(polys):
    mins = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    maxs = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    for p in polys:
        b = p.GetBounds()
        mins = np.minimum(mins, [b[0], b[2], b[4]])
        maxs = np.maximum(maxs, [b[1], b[3], b[5]])
    return 0.5 * (mins + maxs), mins, maxs


def rasterize_polys_to_grid(polys, origin_xyz, spacing, shape_zyx):
    """複数の閉曲面vtkPolyDataを規則直交グリッド (nz, ny, nx) へ個別にラスタライズして論理和統合する"""
    nz, ny, nx = shape_zyx
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    sp = float(spacing)
    mask = np.zeros((nz, ny, nx), dtype=bool)

    white_img = vtkImageData()
    white_img.SetSpacing(sp, sp, sp)
    white_img.SetOrigin(ox, oy, oz)
    white_img.SetExtent(0, nx - 1, 0, ny - 1, 0, nz - 1)
    white_img.AllocateScalars(VTK_UNSIGNED_CHAR, 1)
    white_arr = numpy_support.vtk_to_numpy(white_img.GetPointData().GetScalars())
    white_arr[:] = 1

    for poly in polys:
        tri = vtkTriangleFilter()
        tri.SetInputData(poly)
        tri.PassLinesOff()
        tri.PassVertsOff()
        tri.Update()

        p2s = vtkPolyDataToImageStencil()
        p2s.SetInputData(tri.GetOutput())
        p2s.SetOutputOrigin(ox, oy, oz)
        p2s.SetOutputSpacing(sp, sp, sp)
        p2s.SetOutputWholeExtent(0, nx - 1, 0, ny - 1, 0, nz - 1)
        p2s.Update()

        stenc = vtkImageStencil()
        stenc.SetInputData(white_img)
        stenc.SetStencilConnection(p2s.GetOutputPort())
        stenc.ReverseStencilOff()
        stenc.SetBackgroundValue(0)
        stenc.Update()

        arr = numpy_support.vtk_to_numpy(stenc.GetOutput().GetPointData().GetScalars()).reshape(nz, ny, nx)
        mask |= (arr > 0)

    return mask


def compute_brain_sdfs(brain_mask_zyx, spacing, close_radius_mm=4.5):
    """
    SimpleITKの線形時間ユークリッド距離変換(SignedMaurerDistanceMap)により、
    ①脳表面の滑らかな符号付き距離場 d_brain (内部>0) と
    ②深い脳溝のみ内部架橋した閉包距離場 d_closed (外周膨張ゼロ) を高速算出する。
    """
    sp = float(spacing)
    bin_img = sitk.GetImageFromArray(brain_mask_zyx.astype(np.uint8))
    bin_img.SetSpacing((sp, sp, sp))

    dist_img = sitk.SignedMaurerDistanceMap(
        bin_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True
    )
    smooth_sigma = max(0.25, sp * 0.55)
    d_brain = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(dist_img, smooth_sigma)).astype(np.float32)

    dil_img = sitk.Cast(dist_img >= -float(close_radius_mm), sitk.sitkUInt8)
    dist_dil_img = sitk.SignedMaurerDistanceMap(
        dil_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True
    )
    d_closed = (sitk.GetArrayFromImage(dist_dil_img) - float(close_radius_mm)).astype(np.float32)
    del bin_img, dist_img, dil_img, dist_dil_img
    return d_brain, d_closed


def compute_enclosed_internal_mask(brain_mask_zyx):
    """上下・前後・左右のうち2軸以上で脳実体に挟まれた内部空隙（小脳テント隙間等）を抽出"""
    has_below = np.maximum.accumulate(brain_mask_zyx, axis=0)
    has_above = np.maximum.accumulate(brain_mask_zyx[::-1, :, :], axis=0)[::-1, :, :]
    encl_z = has_below & has_above
    has_front = np.maximum.accumulate(brain_mask_zyx, axis=1)
    has_back = np.maximum.accumulate(brain_mask_zyx[:, ::-1, :], axis=1)[:, ::-1, :]
    encl_y = has_front & has_back
    has_r = np.maximum.accumulate(brain_mask_zyx, axis=2)
    has_l = np.maximum.accumulate(brain_mask_zyx[:, :, ::-1], axis=2)[:, :, ::-1]
    encl_x = has_r & has_l
    return (encl_z & encl_x) | (encl_y & encl_x) | (encl_z & encl_y)


# ==============================================================================
# 正確な解析的 SDF プリミティブ（すべて内部 > 0, 外部 < 0, 単位 mm, ブロードキャスト対応）
# ==============================================================================
def sdf_box(X, Y, Z, x0, x1, y0, y1, z0, z1):
    return np.minimum(
        np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Y - y0, y1 - Y)),
        np.minimum(Z - z0, z1 - Z),
    )


def sdf_hinge_gusset(X, Y, Z, x_in, x_out, y0, y1, z0, z1, side_sgn, slope_drop=5.0):
    """
    ナックルと脳側壁を繋ぐ内部ガセット（slope_drop > 0 のときは下端に45°斜めリブ付き）。
    バレル外径より内側に収まるため、横から角張った板が浮き出ない。
    side_sgn = +1 (左 +X側) / -1 (右 -X側)
    """
    xa, xb = (x_in, x_out) if x_in < x_out else (x_out, x_in)
    if slope_drop > 0.05:
        dist_from_out = np.maximum(0.0, (x_out - X) if side_sgn > 0 else (X - x_out))
        z_bot = float(z0) - np.minimum(dist_from_out, float(slope_drop))
    else:
        z_bot = float(z0)
    d_xy = np.minimum(np.minimum(X - xa, xb - X), np.minimum(Y - y0, y1 - Y))
    d_z = np.minimum(Z - z_bot, z1 - Z)
    return np.minimum(d_xy, d_z)


def sdf_cylinder_z(X, Y, Z, cx, cy, r, z0, z1):
    return np.minimum(r - np.hypot(X - cx, Y - cy), np.minimum(Z - z0, z1 - Z))


def sdf_tapered_barrel_z(X, Y, Z, cx, cy, r, z0, z1, bot_cone_h=0.0, top_chamfer_h=0.0, r_bot_tip=2.0, r_top_tip=3.0):
    """
    上下に45°テーパー／面取りを備えたスタイリッシュな蝶番バレル（Z in [z0 - bot_cone_h, z1]）。
    - 下端：z0 から z0 - bot_cone_h へ r -> r_bot_tip の45°自己支持テーパー（サポート低減＋横顔スッキリ）
    - 上端：z1 - top_chamfer_h から z1 へ r -> r_top_tip の45°面取り（ピン頭と一体化）
    """
    rho = np.hypot(X - cx, Y - cy)
    r_f = float(r)
    r_eff = np.full(Z.shape, r_f, dtype=np.float32)

    if bot_cone_h > 0.05:
        u_b = np.clip((float(z0) - Z) / float(bot_cone_h), 0.0, 1.0)
        r_b = r_f + (min(float(r_bot_tip), r_f) - r_f) * u_b
        r_eff = np.where(Z < float(z0), r_b, r_eff)

    if top_chamfer_h > 0.05:
        z_t0 = float(z1) - float(top_chamfer_h)
        u_t = np.clip((Z - z_t0) / float(top_chamfer_h), 0.0, 1.0)
        r_t = r_f + (min(float(r_top_tip), r_f) - r_f) * u_t
        r_eff = np.where(Z > z_t0, r_t, r_eff)

    return np.minimum(r_eff - rho, np.minimum(Z - (float(z0) - float(bot_cone_h)), float(z1) - Z))


def sdf_cylinder_y(X, Y, Z, cx, cz, r, y0, y1):
    return np.minimum(r - np.hypot(X - cx, Z - cz), np.minimum(Y - y0, y1 - Y))


def sdf_chamfered_rect_prism_z(X, Y, Z, cx, cy, hx, hy, chamfer, z0, z1):
    ax = np.abs(X - cx)
    ay = np.abs(Y - cy)
    d_xy = np.minimum(
        np.minimum(hx - ax, hy - ay),
        (hx + hy - chamfer - (ax + ay)) * (1.0 / math.sqrt(2.0)),
    )
    return np.minimum(d_xy, np.minimum(Z - z0, z1 - Z))


def sdf_teardrop_bore_x(X, Y, Z, cy, cz, r, x0, x1):
    """サポート不要で綺麗に印刷できる45°ティアドロップ屋根付き横穴（X軸貫通）"""
    dy = np.abs(Y - cy)
    dz = Z - cz
    d_circ = r - np.hypot(dy, dz)
    d_roof = (r * math.sqrt(2.0) - (dz + dy)) * (1.0 / math.sqrt(2.0))
    d_tri = np.minimum(d_roof, np.minimum(dz + r * 0.5, r - dy))
    return np.minimum(np.maximum(d_circ, d_tri), np.minimum(X - x0, x1 - X))


def sdf_melonpan_cavity(X, Y, Z, cy, z_floor, cav_w, cav_d, cav_h, wall_h=30.0, corner_r=48.0):
    """
    包装メロンパン用の空洞SDF（内部 > 0）:
    - 平坦な水平棚 (z = z_floor)
    - 切断面をフル幅で通す丸角長方形フットプリント（出し入れ時の引っかかりゼロ）
    - 下部垂直壁 wall_h の上を 45〜50° 楕円ドーム天井で覆い、内部サポートほぼ不要＆メロンパン形状に合致
    """
    hx, hy = 0.5 * cav_w, 0.5 * cav_d
    cr = min(corner_r, hx - 2.0, hy - 2.0)
    qx = np.abs(X) - (hx - cr)
    qy = np.abs(Y - cy) - (hy - cr)
    d_xy = cr - (np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0))

    dome_h = max(10.0, cav_h - wall_h)
    u = np.clip(np.maximum(0.0, Z - (z_floor + wall_h)) / dome_h, 0.0, 1.0)
    max_shrink = max(10.0, min(hx, hy) - 18.0)
    shrink = max_shrink * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - u * u)))
    return np.minimum(np.minimum((d_xy - shrink) * 0.85, Z - z_floor), (z_floor + cav_h) - Z)


def smax(a, b, k=2.0):
    """滑らかなフィレット付き和集合（内部 > 0）"""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.maximum(a, b) + h * h * k * 0.25


def extract_watertight_part(
    sdf_zyx,
    origin_xyz,
    spacing,
    keep_largest=True,
    decimate_reduction=0.72,
    max_error_mm=DECIMATE_ERROR_MM,
):
    """
    SDFボリューム(nz, ny, nx)から0.0等値面を抽出し、
    ・外周1層を負値固定して閉曲面(defects=0)を数学的に保証
    ・Taubin平滑化は一切かけず（平面・穴径・ホゾ精度を厳守）、トポロジー保持DecimateProのみで軽量化
    ・発散定理により外向き法線へ統一
    """
    s = np.ascontiguousarray(sdf_zyx, dtype=np.float32).copy()
    # 格子点上の厳密な0.0踏みによる等値面縮退・非多様体エッジを根本防止
    s = np.where(np.abs(s) < 1e-4, 1e-4, s).astype(np.float32)
    s[[0, -1], :, :] = -5.0
    s[:, [0, -1], :] = -5.0
    s[:, :, [0, -1]] = -5.0

    nz, ny, nx = s.shape
    sp = float(spacing)
    vtk_img = vtkImageData()
    vtk_img.SetDimensions(nx, ny, nz)
    vtk_img.SetSpacing(sp, sp, sp)
    vtk_img.SetOrigin(float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2]))
    vtk_arr = numpy_support.numpy_to_vtk(s.ravel(order="C"), deep=True, array_type=VTK_FLOAT)
    vtk_img.GetPointData().SetScalars(vtk_arr)

    iso = vtkFlyingEdges3D()
    iso.SetInputData(vtk_img)
    iso.SetValue(0, 0.0)
    iso.ComputeNormalsOff()
    iso.Update()
    poly = iso.GetOutput()
    if poly is None or poly.GetNumberOfCells() == 0:
        raise RuntimeError("SDF等値面抽出の結果が空になりました。")

    clean = vtkCleanPolyData()
    clean.SetInputData(poly)
    clean.Update()
    poly = clean.GetOutput()

    if keep_largest:
        conn = vtkPolyDataConnectivityFilter()
        conn.SetInputData(poly)
        conn.SetExtractionModeToLargestRegion()
        conn.Update()
        poly = conn.GetOutput()

    tri = vtkTriangleFilter()
    tri.SetInputData(poly)
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()
    poly = tri.GetOutput()

    if decimate_reduction > 0.0 and poly.GetNumberOfCells() > 30_000:
        n0 = poly.GetNumberOfCells()
        target_faces = max(30_000, int(round(n0 * (1.0 - min(float(decimate_reduction), 0.88)))))
        for _ in range(3):
            cur = poly.GetNumberOfCells()
            if cur <= int(target_faces * 1.03):
                break
            rem_r = min(0.82, 1.0 - (float(target_faces) / float(cur)))
            if rem_r <= 0.02:
                break

            dec = vtkDecimatePro()
            dec.SetInputData(poly)
            dec.SetTargetReduction(rem_r)
            dec.PreserveTopologyOn()
            dec.SplittingOff()
            dec.BoundaryVertexDeletionOff()
            dec.SetErrorIsAbsolute(1)
            dec.SetAbsoluteError(float(max_error_mm))
            dec.Update()
            out = dec.GetOutput()
            if out is None or out.GetNumberOfCells() == 0:
                break

            tri_p = vtkTriangleFilter()
            tri_p.SetInputData(out)
            tri_p.PassLinesOff()
            tri_p.PassVertsOff()
            tri_p.Update()
            clean_p = vtkCleanPolyData()
            clean_p.SetInputData(tri_p.GetOutput())
            clean_p.Update()
            next_poly = clean_p.GetOutput()
            next_n = next_poly.GetNumberOfCells()
            if next_n == 0 or next_n >= cur:
                break
            poly = next_poly
            if (cur - next_n) / float(cur) < 0.03:
                break

    pts = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
    polys_vtk = poly.GetPolys()
    conn_arr = numpy_support.vtk_to_numpy(polys_vtk.GetConnectivityArray())
    offs_arr = numpy_support.vtk_to_numpy(polys_vtk.GetOffsetsArray())
    if len(conn_arr) > 0 and np.all(np.diff(offs_arr) == 3):
        tris = conn_arr.reshape(-1, 3)
        p = pts - pts.mean(axis=0)
        sv = float(np.sum(np.einsum("ij,ij->i", p[tris[:, 0]], np.cross(p[tris[:, 1]], p[tris[:, 2]]))) / 6.0)
        if sv < 0.0:
            rev = vtkReverseSense()
            rev.SetInputData(poly)
            rev.ReverseCellsOn()
            rev.ReverseNormalsOff()
            rev.Update()
            poly = rev.GetOutput()

    nf = vtkPolyDataNormals()
    nf.SetInputData(poly)
    nf.ConsistencyOff()
    nf.AutoOrientNormalsOff()
    nf.SplittingOff()
    nf.ComputePointNormalsOn()
    nf.ComputeCellNormalsOff()
    nf.Update()
    return nf.GetOutput()


def sample_field_zyx(field_zyx, pts_xyz, origin_xyz, spacing):
    nz, ny, nx = field_zyx.shape
    inv_sp = 1.0 / float(spacing)
    ix = np.clip(np.round((pts_xyz[:, 0] - origin_xyz[0]) * inv_sp).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.round((pts_xyz[:, 1] - origin_xyz[1]) * inv_sp).astype(np.int32), 0, ny - 1)
    iz = np.clip(np.round((pts_xyz[:, 2] - origin_xyz[2]) * inv_sp).astype(np.int32), 0, nz - 1)
    return field_zyx[iz, iy, ix]


def build_cavity_probe_points(cav_w, cav_d, cav_h, wall_h):
    """空洞の代表表面点群を生成（最適配置＆自動スケール算出用）"""
    th = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    hx, hy = 0.5 * cav_w, 0.5 * cav_d
    dome_h = max(10.0, cav_h - wall_h)
    max_shrink = max(10.0, min(hx, hy) - 18.0)

    pts = []
    for z_off in (0.0, wall_h * 0.5, wall_h, wall_h + dome_h * 0.45, wall_h + dome_h * 0.78, cav_h):
        u = max(0.0, min(1.0, (z_off - wall_h) / dome_h)) if z_off > wall_h else 0.0
        sh = max_shrink * (1.0 - math.sqrt(max(0.0, 1.0 - u * u)))
        rx = max(6.0, hx - sh)
        ry = max(6.0, hy - sh)
        for t in th:
            pts.append((rx * math.cos(t), ry * math.sin(t), z_off))
    return np.array(pts, dtype=np.float64)


def optimize_cavity_placement(d_closed, origin_xyz, spacing, bounds_brain, preset):
    """閉包済み脳SDF内で最小壁厚が最大になる空洞中心 (y_cav, z_floor) を探索"""
    probe = build_cavity_probe_points(preset["cav_w"], preset["cav_d"], preset["cav_h"], preset["wall_h"])
    y0, y1, z0, z1 = bounds_brain[2], bounds_brain[3], bounds_brain[4], bounds_brain[5]

    cy_min = max(y0 + preset["cav_d"] * 0.5 + 3.0, -25.0)
    cy_max = min(y1 - preset["cav_d"] * 0.5 - 3.0, 30.0)
    if cy_min > cy_max:
        cy_min = cy_max = 0.5 * (y0 + y1)

    zf_min = z0 + 18.0
    zf_max = z1 - preset["cav_h"] - 4.0
    if zf_min > zf_max:
        zf_min = zf_max = z0 + max(10.0, 0.5 * (z1 - z0 - preset["cav_h"]))

    best_score = -1e9
    best_pos = (0.5 * (cy_min + cy_max), 0.5 * (zf_min + zf_max))

    for cy in np.linspace(cy_min, cy_max, 17):
        for zf in np.linspace(zf_min, zf_max, 19):
            p = probe.copy()
            p[:, 1] += cy
            p[:, 2] += zf
            w_min = float(sample_field_zyx(d_closed, p, origin_xyz, spacing).min())
            score = w_min - 0.04 * abs(cy - 4.0)
            if score > best_score:
                best_score = score
                best_pos = (float(cy), float(zf))

    p_best = probe.copy()
    p_best[:, 1] += best_pos[0]
    p_best[:, 2] += best_pos[1]
    exact_min_wall = float(sample_field_zyx(d_closed, p_best, origin_xyz, spacing).min())
    return best_pos[0], best_pos[1], exact_min_wall


def estimate_auto_scale(leveled_polys_100, preset):
    """
    100%脳を2.0mm粗グリッドで素早く解析し、指定メロンパン空洞＋最小壁厚が
    余裕を持って収まりつつ220mmベッドに収まる最適倍率を自動算出する。
    """
    _, bmin, bmax = compute_combined_bounds(leveled_polys_100)
    w0 = float(bmax[0] - bmin[0])
    d0 = float(bmax[1] - bmin[1])
    h0 = float(bmax[2] - bmin[2])

    sp = 2.0
    pad = 8.0
    ox, oy, oz = float(bmin[0] - pad), float(bmin[1] - pad), float(bmin[2] - pad)
    nx = int(math.ceil((w0 + 2 * pad) / sp)) + 1
    ny = int(math.ceil((d0 + 2 * pad) / sp)) + 1
    nz = int(math.ceil((h0 + 2 * pad) / sp)) + 1
    mask = rasterize_polys_to_grid(leveled_polys_100, (ox, oy, oz), sp, (nz, ny, nx))
    _, d_closed = compute_brain_sdfs(mask, sp, close_radius_mm=3.5)

    # フラッシュ蝶番は脳シルエット内に収まるため、ベッド上限判定も余裕が広がる
    max_scale_bed = min(1.65, (MAX_BED_MM - 8.0) / max(w0, 1.0))
    min_scale_try = max(1.00, (preset["cav_w"] + 2.0 * preset["min_wall"]) / max(w0, 1.0))

    chosen = min(max_scale_bed, max(min_scale_try, 1.05))
    for s_try in np.arange(min_scale_try, max_scale_bed + 0.001, 0.025):
        sub_preset = {
            "cav_w": preset["cav_w"] / s_try,
            "cav_d": preset["cav_d"] / s_try,
            "cav_h": preset["cav_h"] / s_try,
            "wall_h": preset["wall_h"] / s_try,
        }
        b_arr = [bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2]]
        _, _, w_min_100 = optimize_cavity_placement(d_closed, (ox, oy, oz), sp, b_arr, sub_preset)
        if w_min_100 * s_try >= preset["min_wall"] + 1.0:
            chosen = float(s_try)
            break
    else:
        chosen = float(max_scale_bed)

    chosen = min(max_scale_bed, round(chosen * 100.0) / 100.0)
    return max(1.00, chosen)


def choose_optimal_hinge_z_band(closed_mask, xs, ys, zs, y_cut, z_floor, cav_h):
    """
    閉包済み外形マスク(closed_mask)を使い、シルビウス裂等の切れ込みに影響されず
    切断面 Y=y_cut における真の赤道（最大幅帯域）へ蝶番Z帯域 [z_h0, z_h1] を確実に密着させる。
    """
    iy_c = int(np.argmin(np.abs(ys - y_cut)))
    sl = closed_mask[:, max(0, iy_c - 2) : min(len(ys), iy_c + 3), :]
    has_y = np.any(sl, axis=1)

    widths = np.zeros(len(zs), dtype=np.float64)
    for iz in range(len(zs)):
        ix_on = np.where(has_y[iz])[0]
        if len(ix_on) >= 2:
            widths[iz] = float(xs[ix_on[-1]] - xs[ix_on[0]])

    h_len = float(HINGE_HEIGHT_MM)
    z_peak = float(zs[int(np.argmax(widths))]) if float(widths.max()) > 0 else (z_floor + 36.0)
    z_search_lo = max(float(zs[0]) + 12.0, z_floor - 4.0, z_peak - h_len * 0.85)
    z_search_hi = min(float(zs[-1]) - h_len - 10.0, z_floor + cav_h - 6.0, z_peak + 8.0)
    if z_search_lo >= z_search_hi:
        z_h0 = max(float(zs[0]) + 10.0, z_peak - 0.5 * h_len)
        return z_h0, z_h0 + h_len

    best_score = -1e9
    best_z0 = z_peak - 0.5 * h_len
    for z0_cand in np.linspace(z_search_lo, z_search_hi, 31):
        z1_cand = z0_cand + h_len
        iz_rng = (zs >= z0_cand) & (zs <= z1_cand)
        if not np.any(iz_rng):
            continue
        w_min = float(widths[iz_rng].min())
        w_mean = float(widths[iz_rng].mean())
        iz_above = zs > (z1_cand + 1.0)
        w_at_top = float(widths[int(np.argmin(np.abs(zs - z1_cand)))])
        overhang_above = max(0.0, float(widths[iz_above].max()) - w_at_top) if np.any(iz_above) else 0.0
        sc = 0.70 * w_min + 0.30 * w_mean - 2.2 * overhang_above
        if sc > best_score:
            best_score = sc
            best_z0 = float(z0_cand)

    return best_z0, best_z0 + h_len


def optimize_flush_hinge_x_positions(
    brain_mask,
    closed_mask,
    d_brain_reinf,
    d_shell,
    xs,
    ys,
    zs,
    origin_xyz,
    spacing,
    y_cut,
    z_h0,
    z_h1,
    r_barrel,
    cav_w,
):
    """
    正面から左右に飛び出さないフラッシュ埋め込み蝶番の最適X軸位置を内側優先で自動探索する。
    各候補位置について以下3条件をすべて実メッシュで厳密検証する：
      1) 空洞内壁を絶対に貫通しない (|x_h| >= cav_w/2 + r_barrel + 2.5)
      2) 扉を 0°〜130°以上開いた際に背面本体と干渉しない
      3) 上方(+Z)から蝶番ピン軸(r=HINGE_BORE_R)およびピン頭(r=HINGE_PIN_HEAD_R)を干渉なく差し込める
    """
    ix_all = np.where(np.any(brain_mask, axis=(0, 1)))[0]
    x_sil_R, x_sil_L = float(xs[ix_all.min()]), float(xs[ix_all.max()])

    iy_loc = (ys >= y_cut - 3.5) & (ys <= y_cut + 3.5)
    iz_loc = (zs >= z_h0) & (zs <= z_h1)
    sub_loc = closed_mask[iz_loc, :, :][:, iy_loc, :]
    ix_loc = np.where(np.any(sub_loc, axis=(0, 1)))[0]
    if len(ix_loc) == 0:
        x_skin_R, x_skin_L = x_sil_R, x_sil_L
    else:
        x_skin_R, x_skin_L = float(xs[ix_loc.min()]), float(xs[ix_loc.max()])

    iy_front_max = int(np.searchsorted(ys, y_cut - 0.5))
    ix_mid_L = int(np.searchsorted(xs, 0.5))
    ix_mid_R = int(np.searchsorted(xs, -0.5))
    min_abs_xh = 0.5 * float(cav_w) + float(r_barrel) + 2.5

    iz_above = np.where(zs > (z_h1 + 1.0))[0]
    zs_above = zs[iz_above] if len(iz_above) > 0 else np.empty(0, dtype=np.float32)
    zs_head = zs[(zs >= z_h1 + 0.5) & (zs <= z_h1 + float(HINGE_PIN_HEAD_LEN) + 1.2)]

    def check_top_pin_clear(cand_xh):
        ang8 = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        if len(zs_above) > 0:
            r_chk = float(HINGE_BORE_R) + 0.35
            pts_chk = np.column_stack([
                np.repeat(cand_xh + r_chk * np.cos(ang8), len(zs_above)),
                np.repeat(y_cut + r_chk * np.sin(ang8), len(zs_above)),
                np.tile(zs_above, len(ang8)),
            ])
            if float(sample_field_zyx(d_brain_reinf, pts_chk, origin_xyz, spacing).max()) >= 0.6:
                return False
        if len(zs_head) > 0:
            r_hd = float(HINGE_PIN_HEAD_R) + 0.30
            pts_hd = np.column_stack([
                np.repeat(cand_xh + r_hd * np.cos(ang8), len(zs_head)),
                np.repeat(y_cut + r_hd * np.sin(ang8), len(zs_head)),
                np.tile(zs_head, len(ang8)),
            ])
            if float(sample_field_zyx(d_brain_reinf, pts_hd, origin_xyz, spacing).max()) >= 0.7:
                return False
        return True

    def search_side(side_sgn, x_sil, x_skin):
        if side_sgn > 0:
            sub = d_shell[:, :iy_front_max, ix_mid_L:] >= 0.0
            pts_idx = np.argwhere(sub)[::22]
            pts = np.column_stack([xs[pts_idx[:, 2] + ix_mid_L], ys[pts_idx[:, 1]], zs[pts_idx[:, 0]]])
        else:
            sub = d_shell[:, :iy_front_max, :ix_mid_R] >= 0.0
            pts_idx = np.argwhere(sub)[::22]
            pts = np.column_stack([xs[pts_idx[:, 2]], ys[pts_idx[:, 1]], zs[pts_idx[:, 0]]])

        abs_start = max(min_abs_xh, min(abs(x_sil) - r_barrel - 2.0, abs(x_skin) - 2.5))
        abs_end = min(0.5 * MAX_BED_MM - r_barrel - 1.0, max(abs(x_sil) + 2.0, abs(x_skin) + 3.0))

        if len(pts) == 0:
            cand = side_sgn * max(min_abs_xh, abs(x_sil) - r_barrel)
            return cand, 145.0, (abs(cand) + r_barrel) - abs(x_sil), True

        best_fallback = None
        for abs_xh in np.arange(abs_start, abs_end + 0.01, 1.0):
            cand_xh = side_sgn * float(abs_xh)
            top_ok = check_top_pin_clear(cand_xh)

            clear_ang = 0.0
            for deg in range(15, 146, 5):
                rad = side_sgn * math.radians(deg)
                c, s_a = math.cos(rad), math.sin(rad)
                dx = pts[:, 0] - cand_xh
                dy = pts[:, 1] - y_cut
                rx = cand_xh + dx * c - dy * s_a
                ry = y_cut + dx * s_a + dy * c
                rz = pts[:, 2]

                in_back = ry >= (y_cut + 1.0)
                if np.any(in_back):
                    tp = np.column_stack([rx[in_back], ry[in_back], rz[in_back]])
                    in_rel = (
                        (np.hypot(tp[:, 0] - cand_xh, tp[:, 1] - y_cut) <= r_barrel + 0.9)
                        & (tp[:, 2] >= z_h0 - HINGE_BOT_CONE_H - 1.0)
                        & (tp[:, 2] <= z_h1 + 1.0)
                    )
                    tp = tp[~in_rel]
                    if len(tp) > 0:
                        vals = sample_field_zyx(d_brain_reinf, tp, origin_xyz, spacing)
                        if float(vals.max()) > 0.75:
                            break
                clear_ang = float(deg)

            front_prot = (abs_xh + r_barrel) - abs(x_sil)
            cand_tuple = (cand_xh, clear_ang, front_prot, top_ok)
            if best_fallback is None or (cand_tuple[3], cand_tuple[1]) > (best_fallback[3], best_fallback[1]):
                best_fallback = cand_tuple
            if clear_ang >= 130.0 and top_ok:
                return cand_tuple

        return best_fallback

    xh_L, ang_L, prot_L, top_L = search_side(+1, x_sil_L, x_skin_L)
    xh_R, ang_R, prot_R, top_R = search_side(-1, x_sil_R, x_skin_R)
    return xh_R, xh_L, min(ang_L, ang_R), max(prot_L, prot_R), (top_L and top_R)


def find_magnet_positions(d_brain_reinf, d_cav, xs, ys, zs, y_cut, z_floor, cav_h, x_h_R, x_h_L):
    """
    背面本体と扉の双方で壁厚が十分に確保でき、埋め込み蝶番とも干渉しない安全な磁石ポケット位置（計4ペア）を自動検出。
    """
    iy_b = int(np.argmin(np.abs(ys - (y_cut + MAGNET_POCKET_DEPTH + 0.5))))
    iy_f = int(np.argmin(np.abs(ys - (y_cut - MAGNET_POCKET_DEPTH - 0.5))))
    iy_c = int(np.argmin(np.abs(ys - y_cut)))

    wall_zx = np.minimum(
        np.minimum(
            np.minimum(d_brain_reinf[:, iy_b, :], d_brain_reinf[:, iy_f, :]),
            d_brain_reinf[:, iy_c, :],
        ),
        np.minimum(
            np.minimum(-d_cav[:, iy_b, :], -d_cav[:, iy_f, :]),
            -d_cav[:, iy_c, :],
        ),
    )

    req_margin = MAGNET_POCKET_R + 1.3
    mag_pts = []

    for side_sgn, s_tag in [(+1, "L"), (-1, "R")]:
        x_lim_out = (x_h_L if side_sgn > 0 else abs(x_h_R)) - HINGE_BARREL_R - 8.5
        regions = [
            ("Top", [(z_floor + cav_h * 0.55, float(zs[-1]) - 5.0)], z_floor + cav_h + 7.0),
            ("Bot", [(z_floor - 24.0, z_floor - MAGNET_POCKET_R - 1.5), (float(zs[0]) + 8.0, z_floor - MAGNET_POCKET_R - 1.5)], z_floor - 9.0),
        ]
        for r_tag, z_bands, z_pref in regions:
            found = None
            for z_lo, z_hi in z_bands:
                best_sc = -1e9
                for ix, xv in enumerate(xs):
                    if xv * side_sgn < 8.5 or abs(xv) > x_lim_out:
                        continue
                    for iz, zv in enumerate(zs):
                        if not (z_lo <= zv <= z_hi):
                            continue
                        w = float(wall_zx[iz, ix])
                        if w >= req_margin:
                            sc = -0.35 * abs(xv) - 0.12 * abs(zv - z_pref) + 0.45 * min(w, 8.0)
                            if sc > best_sc:
                                best_sc = sc
                                found = (float(xv), float(zv), f"{s_tag}-{r_tag}")
                if found is not None:
                    break
            if found is not None:
                mag_pts.append(found)
    return mag_pts


def compute_safe_boss_bottom_z(brain_mask, xs, ys, zs, y_mount, z_brain_min, z_floor):
    """
    横ロックピン（z = z_boss_bot + LOCK_PIN_Z_OFFSET）の挿抜経路（|X| >= BOSS_RX, Y ≈ y_mount）に
    小脳・延髄が干渉しない最高位置を自動算出し、スタイリッシュなシルエットと確実な挿抜性を両立する。
    """
    z_limit_floor = float(z_floor) - float(SOCKET_DEPTH) - 6.0
    z_default = min(float(z_brain_min) - 2.5, z_limit_floor)

    iy_rng = (ys >= y_mount - 5.0) & (ys <= y_mount + 5.0)
    ix_out = np.abs(xs) >= (float(BOSS_RX) - 1.0)
    if np.any(iy_rng) and np.any(ix_out):
        corridor = brain_mask[:, iy_rng, :][:, :, ix_out]
        iz_hit = np.where(np.any(corridor, axis=(1, 2)))[0]
        if len(iz_hit) > 0:
            z_corridor_min = float(zs[iz_hit[0]])
            z_boss_clear = z_corridor_min - (float(LOCK_PIN_Z_OFFSET) + float(LOCK_BORE_R) + 2.5)
            z_default = min(z_default, z_boss_clear)

    return max(float(zs[0]) + 3.5, z_default)


def render_bottom_label_mask(lines, width_px, height_px):
    ttf_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    font_path = os.path.join(ttf_dir, "DejaVuSans-Bold.ttf")
    tmp = ImageDraw.Draw(Image.new("L", (1, 1), 0))
    avail_w = int(width_px * 0.90)
    avail_h = int(height_px * 0.82)
    n_lines = len(lines)
    gap = max(2, int(height_px * 0.10)) if n_lines > 1 else 0

    best = None
    for fs in range(max(10, avail_h // n_lines), 6, -1):
        fnt = ImageFont.truetype(font_path, fs) if os.path.exists(font_path) else ImageFont.load_default()
        bbs = [tmp.textbbox((0, 0), s, font=fnt) for s in lines]
        ws = [b[2] - b[0] for b in bbs]
        hs = [b[3] - b[1] for b in bbs]
        th = sum(hs) + gap * (n_lines - 1)
        if max(ws) <= avail_w and th <= avail_h:
            best = (fnt, bbs, ws, hs, th)
            break

    if best is None:
        return np.zeros((height_px, width_px), dtype=bool)

    fnt, bbs, ws, hs, tot_h = best
    pil = Image.new("L", (width_px, height_px), 0)
    drw = ImageDraw.Draw(pil)
    cy = (height_px - tot_h) // 2
    for s, bb, tw, th in zip(lines, bbs, ws, hs):
        tx = (width_px - tw) // 2 - bb[0]
        ty = cy - bb[1]
        drw.text((tx, ty), s, fill=255, font=fnt)
        cy += th + gap
    mask = np.asarray(pil, dtype=np.uint8) > 120
    # 対角チェッカーボード接触を除去し、文字刻印部の非多様体エッジ発生を根本防止
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False
    for _ in range(10):
        c1 = mask[:-1, :-1] & (~mask[:-1, 1:]) & (~mask[1:, :-1]) & mask[1:, 1:]
        c2 = (~mask[:-1, :-1]) & mask[:-1, 1:] & mask[1:, :-1] & (~mask[1:, 1:])
        if not (np.any(c1) or np.any(c2)):
            break
        y1, x1 = np.where(c1)
        mask[y1, x1 + 1] = True
        y2, x2 = np.where(c2)
        mask[y2, x2] = True
        mask[0, :] = False
        mask[-1, :] = False
        mask[:, 0] = False
        mask[:, -1] = False
    return mask


def build_stand_poly(y_mount, stand_height, label_lines=None, ballast_recess=False):
    """
    100%サポート不要のスイープ支柱＋φ164mm面取り大型ベース＋回転防止ホゾ＋ティアドロップ横ピン穴
    を備えた専用スタンドSTLを正確なSDF CSGから生成する（Z_min = 0.0）。
    """
    sp = float(STAND_SPACING_MM)
    base_r = float(STAND_BASE_RADIUS_MM)
    base_h = float(BALLAST_BASE_THICK_MM if ballast_recess else STAND_BASE_THICK_MM)
    base_ch = float(BALLAST_BASE_CHAMFER_MM if ballast_recess else STAND_BASE_CHAMFER_MM)
    z_collar = float(stand_height)
    tenon_top = z_collar + float(TENON_HEIGHT)

    pad = 4.0
    xs = np.arange(-(base_r + pad), base_r + pad + sp * 0.5, sp, dtype=np.float32)
    ys = np.arange(-(base_r + pad), max(base_r, y_mount + BOSS_RY + 4.0) + pad + sp * 0.5, sp, dtype=np.float32)
    zs = np.arange(-pad + sp * 0.5, tenon_top + pad + sp * 0.5, sp, dtype=np.float32)

    X = xs[None, None, :]
    Y = ys[None, :, None]
    Z = zs[:, None, None]

    r_xy = np.hypot(X, Y)
    d_base = np.minimum(
        np.minimum(base_r - r_xy, (base_r + base_h - base_ch - (r_xy + Z)) * (1.0 / math.sqrt(2.0))),
        np.minimum(Z, base_h - Z),
    )

    t_col = np.clip((Z - base_h) / max(z_collar - base_h, 1.0), 0.0, 1.0)
    s_col = 0.78 * t_col + 0.22 * (3.0 * t_col**2 - 2.0 * t_col**3)
    cy_col = float(y_mount) * s_col
    rx_col = 23.5 * (1.0 - t_col) ** 2 + 14.5 * 2.0 * t_col * (1.0 - t_col) + BOSS_RX * t_col**2
    ry_col = 18.5 * (1.0 - t_col) ** 2 + 12.0 * 2.0 * t_col * (1.0 - t_col) + BOSS_RY * t_col**2
    norm_e = np.hypot(X / np.maximum(rx_col, 1.0), (Y - cy_col) / np.maximum(ry_col, 1.0))
    d_col = np.minimum((1.0 - norm_e) * np.minimum(rx_col, ry_col), np.minimum(Z - (base_h - 1.5), z_collar - Z))

    d_tenon_body = sdf_chamfered_rect_prism_z(
        X, Y, Z, 0.0, y_mount, TENON_HX, TENON_HY, TENON_CHAMFER, z_collar - 2.0, tenon_top
    )
    d_tenon_chx = (TENON_HX + tenon_top - 1.8 - (np.abs(X) + Z)) * (1.0 / math.sqrt(2.0))
    d_tenon_chy = (TENON_HY + tenon_top - 1.8 - (np.abs(Y - y_mount) + Z)) * (1.0 / math.sqrt(2.0))
    d_tenon = np.minimum(d_tenon_body, np.minimum(d_tenon_chx, d_tenon_chy))

    d_lock = sdf_teardrop_bore_x(X, Y, Z, y_mount, z_collar + LOCK_PIN_Z_OFFSET, LOCK_BORE_R, -24.0, 24.0)

    d_stand = np.minimum(np.maximum(smax(d_base, d_col, k=2.5), d_tenon), -d_lock)
    d_stand = np.minimum(d_stand, Z).astype(np.float32)

    if ballast_recess:
        n_p = int(BALLAST_POCKET_COUNT)
        r_ring = float(BALLAST_RING_RADIUS_MM)
        r_out = float(BALLAST_POCKET_R)
        r_pin = float(BALLAST_PIN_R)
        p_depth = float(BALLAST_POCKET_DEPTH_MM)
        iz_bal = zs <= (p_depth + 1.0)
        if np.any(iz_bal):
            Zb = zs[iz_bal][:, None, None]
            d_pockets = np.full((int(iz_bal.sum()), len(ys), len(xs)), -10.0, dtype=np.float32)
            for k in range(n_p):
                ang = (2.0 * math.pi * k) / n_p + (math.pi / n_p)
                px = r_ring * math.cos(ang)
                py = r_ring * math.sin(ang)
                rp = np.hypot(X - px, Y - py)
                d_ann = np.minimum(r_out - rp, rp - r_pin)
                d_pk = np.minimum(d_ann, p_depth - Zb)
                d_pockets = np.maximum(d_pockets, d_pk.astype(np.float32))
            d_stand[iz_bal, :, :] = np.minimum(d_stand[iz_bal, :, :], -d_pockets)

    if label_lines:
        if ballast_recess:
            hw, hh = 32.0, 16.5
        else:
            hw, hh = base_r * 0.52, base_r * 0.24

        ix0 = int(np.searchsorted(xs, -hw))
        ix1 = int(np.searchsorted(xs, hw))
        iy0 = int(np.searchsorted(ys, -hh))
        iy1 = int(np.searchsorted(ys, hh))
        iz_cut = zs <= 0.85
        if ix1 > ix0 + 20 and iy1 > iy0 + 10 and np.any(iz_cut):
            mask_2d = render_bottom_label_mask(label_lines, ix1 - ix0, iy1 - iy0)
            sub_z = zs[iz_cut]
            d_eng = np.where(mask_2d[None, :, :], 0.55 - sub_z[:, None, None], -5.0).astype(np.float32)
            d_stand[iz_cut, iy0:iy1, ix0:ix1] = np.minimum(d_stand[iz_cut, iy0:iy1, ix0:ix1], -d_eng)

    return extract_watertight_part(
        d_stand,
        (float(xs[0]), float(ys[0]), float(zs[0])),
        sp,
        keep_largest=True,
        decimate_reduction=0.70,
        max_error_mm=0.05,
    )


def build_hardware_pins_poly(hinge_pin_len, lock_pin_len):
    """
    左右のちょうつがいピン×2本（軸φ3.2mm・バレル内に収まる低背φ6.0mm頭）＋
    スタンド固定ロックピン×1本（軸φ4.0mm・φ4.3mmティアドロップ穴用）を、
    層間強度最大・サポート不要の『D断面平置き (Z_min=0)』で1枚のSTLに生成。
    """
    sp = float(PIN_SPACING_MM)
    max_len = max(hinge_pin_len, lock_pin_len) + 12.0
    xs = np.arange(-0.5 * max_len - 4.0, 0.5 * max_len + 4.0, sp, dtype=np.float32)
    ys = np.arange(-24.0, 24.1, sp, dtype=np.float32)
    zs = np.arange(-1.5 + sp * 0.5, 7.5, sp, dtype=np.float32)

    X = xs[None, None, :]
    Y = ys[None, :, None]
    Z = zs[:, None, None]

    def sdf_d_pin(yc, length, r_shaft, r_head, head_len, flat_cut):
        zc = float(r_shaft) - float(flat_cut)
        x0 = -0.5 * float(length)
        x1 = 0.5 * float(length)
        r_eff = np.where(X > x1 - 2.4, r_shaft - 0.38 * np.maximum(0.0, X - (x1 - 2.4)), r_shaft)
        d_sh = np.minimum(r_eff - np.hypot(Y - yc, Z - zc), np.minimum(X - x0, x1 - X))
        x_hd0 = x0 - float(head_len)
        r_hd_eff = np.where(X < x_hd0 + 0.9, r_head - 0.72 * np.maximum(0.0, (x_hd0 + 0.9) - X), r_head)
        d_hd = np.minimum(r_hd_eff - np.hypot(Y - yc, Z - zc), np.minimum(X - x_hd0, (x0 + 0.5) - X))
        return np.minimum(np.maximum(d_sh, d_hd), Z)

    d_pins = np.maximum(
        np.maximum(
            sdf_d_pin(-13.0, hinge_pin_len, r_shaft=HINGE_PIN_R, r_head=HINGE_PIN_HEAD_R, head_len=HINGE_PIN_HEAD_LEN, flat_cut=0.28),
            sdf_d_pin(0.0, hinge_pin_len, r_shaft=HINGE_PIN_R, r_head=HINGE_PIN_HEAD_R, head_len=HINGE_PIN_HEAD_LEN, flat_cut=0.28),
        ),
        sdf_d_pin(13.0, lock_pin_len, r_shaft=LOCK_PIN_R, r_head=3.8, head_len=3.0, flat_cut=0.35),
    )

    return extract_watertight_part(
        d_pins,
        (float(xs[0]), float(ys[0]), float(zs[0])),
        sp,
        keep_largest=False,
        decimate_reduction=0.60,
        max_error_mm=0.04,
    )


def build_virtual_melonpan_poly(cx, cy, z_floor, rx, rz):
    """プレビュー専用の仮想メロンパン（フラット底＋ドーム上面）メッシュを生成"""
    sph = vtkSphereSource()
    sph.SetThetaResolution(48)
    sph.SetPhiResolution(32)
    sph.SetRadius(1.0)
    sph.Update()
    poly = sph.GetOutput()
    pts = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64).copy()
    pts[:, 0] *= float(rx)
    pts[:, 1] *= float(rx)
    pts[:, 2] = np.where(
        pts[:, 2] >= 0.0,
        pts[:, 2] * (float(rz) * 1.65) + float(rz) * 0.35,
        pts[:, 2] * (float(rz) * 0.35) + float(rz) * 0.35,
    )
    pts[:, 0] += float(cx)
    pts[:, 1] += float(cy)
    pts[:, 2] += float(z_floor)
    poly.GetPoints().SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(pts, dtype=np.float32), deep=True))
    nf = vtkPolyDataNormals()
    nf.SetInputData(poly)
    nf.ComputePointNormalsOn()
    nf.Update()
    return nf.GetOutput()


def load_font(size, bold=False):
    ttf_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = os.path.join(ttf_dir, name)
    return ImageFont.truetype(path, int(size)) if os.path.exists(path) else ImageFont.load_default()


def render_assembly_preview_4panel(
    back_asm,
    doorL_asm,
    doorR_asm,
    stand_asm,
    bread_asm,
    x_h_R,
    x_h_L,
    y_cut,
    open_deg,
    preview_path,
    footer_text,
):
    """正面(0°：飛び出しゼロ確認)・仏壇全開(メロンパン入り)・右側面(フラッシュ蝶番確認)・3/4斜めの4面完成予想図PNGをレンダリング"""
    def mk_actor(poly, color, spec=0.16):
        m = vtkPolyDataMapper()
        m.SetInputData(poly)
        m.ScalarVisibilityOff()
        a = vtkActor()
        a.SetMapper(m)
        p = a.GetProperty()
        p.SetColor(*color)
        p.SetAmbient(0.18)
        p.SetDiffuse(0.78)
        p.SetSpecular(spec)
        p.SetSpecularPower(22.0)
        p.SetInterpolationToPhong()
        return a

    a_back = mk_actor(back_asm, PREVIEW_BRAIN_COLOR, spec=0.22)
    a_dL = mk_actor(doorL_asm, PREVIEW_BRAIN_COLOR, spec=0.22)
    a_dR = mk_actor(doorR_asm, PREVIEW_BRAIN_COLOR, spec=0.22)
    a_stand = mk_actor(stand_asm, PREVIEW_STAND_COLOR, spec=0.22)
    a_bread = mk_actor(bread_asm, PREVIEW_BREAD_COLOR, spec=0.06)

    tf_L = vtkTransform()
    tf_R = vtkTransform()
    a_dL.SetUserTransform(tf_L)
    a_dR.SetUserTransform(tf_R)

    def set_doors(deg):
        tf_L.Identity()
        tf_R.Identity()
        if abs(deg) > 1e-3:
            tf_L.PostMultiply()
            tf_L.Translate(-x_h_L, -y_cut, 0.0)
            tf_L.RotateZ(+deg)
            tf_L.Translate(x_h_L, y_cut, 0.0)
            tf_R.PostMultiply()
            tf_R.Translate(-x_h_R, -y_cut, 0.0)
            tf_R.RotateZ(-deg)
            tf_R.Translate(x_h_R, y_cut, 0.0)
        tf_L.Update()
        tf_R.Update()

    center, bmin, bmax = compute_combined_bounds([back_asm, doorL_asm, doorR_asm, stand_asm])
    max_r = float(0.5 * np.linalg.norm(bmax - bmin))
    scene_size = max(2.0 * max_r, 1.0)

    panel_sz = int(PREVIEW_PANEL_SIZE)
    renderer = vtkRenderer()
    renderer.AutomaticLightCreationOff()
    for a in (a_back, a_dL, a_dR, a_stand, a_bread):
        renderer.AddActor(a)
    renderer.SetBackground(*PREVIEW_BG_COLOR)

    lk = vtkLightKit()
    lk.SetKeyLightIntensity(0.88)
    lk.SetKeyToFillRatio(2.6)
    lk.SetKeyToHeadRatio(3.0)
    lk.SetKeyToBackRatio(2.2)
    lk.SetKeyLightWarmth(0.50)
    lk.SetFillLightWarmth(0.50)
    lk.SetBackLightWarmth(0.50)
    lk.SetHeadLightWarmth(0.50)
    lk.AddLightsToRenderer(renderer)

    rw = vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(panel_sz, panel_sz)
    rw.SetMultiSamples(0)
    rw.AddRenderer(renderer)

    ssao_active = False
    try:
        bp = vtkRenderStepsPass()
        ssao = vtkSSAOPass()
        ssao.SetRadius(0.05 * scene_size)
        ssao.SetBias(0.002 * scene_size)
        ssao.SetKernelSize(32)
        ssao.BlurOn()
        ssao.SetDelegatePass(bp)
        renderer.SetPass(ssao)
        ssao_active = True
    except Exception:
        pass

    fov_deg = 30.0
    dist_base = (max_r / math.sin(math.radians(fov_deg * 0.5))) * 1.15
    cam = renderer.GetActiveCamera()
    cam.SetViewAngle(fov_deg)
    cam.SetFocalPoint(float(center[0]), float(center[1]), float(center[2]))
    cam.SetViewUp(0.0, 0.0, 1.0)
    cam.SetClippingRange(max(5.0, dist_base * 0.2), dist_base + max_r * 3.5)

    w2i = vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()

    specs = [
        ("Front View (Hidden Hinge Check)", 0.0, 6.0, 0.0, False, 1.00),
        (f"Altar Open ({int(open_deg)} deg) + Melonpan", 0.0, 12.0, open_deg, True, 1.38),
        ("Right Lateral (Flush Tapered Hinge)", -90.0, 6.0, 0.0, False, 1.05),
        ("Closed (3/4 Front Perspective)", -30.0, 14.0, 0.0, False, 1.03),
    ]
    panels = []
    try:
        for idx, (lbl, az_d, el_d, op_d, show_br, dm) in enumerate(specs):
            set_doors(op_d)
            a_bread.SetVisibility(1 if show_br else 0)
            dist = dist_base * dm
            az, el = math.radians(az_d), math.radians(el_d)
            rh = dist * math.cos(el)
            cam.SetPosition(
                float(center[0] + rh * math.sin(az)),
                float(center[1] - rh * math.cos(az)),
                float(center[2] + dist * math.sin(el)),
            )
            rw.Render()
            w2i.Modified()
            w2i.Update()
            vi = w2i.GetOutput()
            w, h, _ = vi.GetDimensions()
            sc = vi.GetPointData().GetScalars()
            nc = sc.GetNumberOfComponents()
            fr = np.ascontiguousarray(numpy_support.vtk_to_numpy(sc).reshape(h, w, nc)[:, :, :3][::-1, :, :], dtype=np.uint8)
            if idx == 0 and ssao_active and float(fr.std()) < 1.0:
                renderer.SetPass(None)
                ssao_active = False
                rw.Render()
                w2i.Modified()
                w2i.Update()
                vi = w2i.GetOutput()
                sc = vi.GetPointData().GetScalars()
                fr = np.ascontiguousarray(numpy_support.vtk_to_numpy(sc).reshape(h, w, nc)[:, :, :3][::-1, :, :], dtype=np.uint8)

            pil = Image.fromarray(fr)
            drw = ImageDraw.Draw(pil, "RGBA")
            fnt = load_font(16, bold=True)
            bb = drw.textbbox((0, 0), lbl, font=fnt)
            drw.rounded_rectangle([10, 10, 22 + (bb[2] - bb[0]), 18 + (bb[3] - bb[1])], radius=5, fill=(255, 255, 255, 225))
            drw.text((16, 13), lbl, fill=(38, 44, 54, 255), font=fnt)
            panels.append(np.asarray(pil, dtype=np.uint8))
    finally:
        rw.Finalize()

    div = 3
    footer_h = 48
    out_w = panel_sz * 2 + div
    out_h = panel_sz * 2 + div + footer_h
    canvas = np.full((out_h, out_w, 3), 230, dtype=np.uint8)
    canvas[0:panel_sz, 0:panel_sz] = panels[0]
    canvas[0:panel_sz, panel_sz + div : out_w] = panels[1]
    canvas[panel_sz + div : panel_sz * 2 + div, 0:panel_sz] = panels[2]
    canvas[panel_sz + div : panel_sz * 2 + div, panel_sz + div : out_w] = panels[3]
    canvas[panel_sz * 2 + div :, :] = 248

    pil_all = Image.fromarray(canvas)
    drw = ImageDraw.Draw(pil_all)
    f_foot = load_font(15, bold=True)
    bb = drw.textbbox((0, 0), footer_text, font=f_foot)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    drw.text(((out_w - tw) // 2, panel_sz * 2 + div + (footer_h - th) // 2 - 1), footer_text, fill=(35, 42, 52), font=f_foot)
    pil_all.save(preview_path)


def generate_melonpan_case(
    case_dir,
    preset_key="standard",
    scale_arg="auto",
    enable_magnets=True,
    engrave_stand=True,
    ballast_recess=False,
    out_dir=None,
):
    if preset_key not in MELONPAN_PRESETS:
        raise ValueError(f"不明なメロンパンサイズです: {preset_key} ({', '.join(MELONPAN_PRESETS.keys())})")
    preset = MELONPAN_PRESETS[preset_key]
    case_name = os.path.basename(os.path.normpath(case_dir))
    save_dir = out_dir or os.path.join(case_dir, "melonpan_case")
    os.makedirs(save_dir, exist_ok=True)

    base_thick_eff = float(BALLAST_BASE_THICK_MM if ballast_recess else STAND_BASE_THICK_MM)
    ballast_desc = (
        f"ON (底面8箇所 φ33.6×深{BALLAST_POCKET_DEPTH_MM:.1f}mm / JIS M16平座金φ32×2.6mm×16枚≈190g対応・サポート不要)"
        if ballast_recess
        else "OFF (通常フラット底面 φ164×厚6.5mm)"
    )

    print("============================================================")
    print(f" 脳メロンパン入れ（フラッシュ蝶番・仏壇開き＋専用スタンド）: {case_name}")
    print(f"   サイズプリセット : {preset['label']}")
    print(f"   空洞内寸         : 幅{preset['cav_w']:.0f} x 奥行{preset['cav_d']:.0f} x 高{preset['cav_h']:.0f} mm (45°ドーム天井)")
    print(
        f"   蝶番デザイン     : 赤道密着フラッシュφ{HINGE_BARREL_R*2:.1f}mm×H{HINGE_HEIGHT_MM:.0f}mm "
        f"(穴φ{HINGE_BORE_R*2:.1f}mm・正面シルエット隠蔽)"
    )
    print(f"   ネオジム磁石穴   : {'ON (φ6×3mm・深3.7mm退避ポケット×4ペア)' if enable_magnets else 'OFF'}")
    print(f"   底面ウエイト溝   : {ballast_desc}")
    print("============================================================")

    # 1. 脳メッシュ読込 ＆ 正中水平補正 (100%座標)
    raw_polys = load_brain_component_polys(case_dir)
    if AUTO_LEVEL_HEAD:
        R_align, m0 = estimate_midline_alignment(case_dir)
    else:
        R_align, m0 = np.eye(3, dtype=np.float64), None

    c_box, _, _ = compute_combined_bounds(raw_polys)
    if m0 is not None:
        x_a, y_a, z_a = R_align[0], R_align[1], R_align[2]
        orig_align = float(np.dot(m0, x_a)) * x_a + float(np.dot(c_box, y_a)) * y_a + float(np.dot(c_box, z_a)) * z_a
    else:
        orig_align = c_box
    t_align = -(R_align @ orig_align)
    leveled_100 = [apply_linear_transform(p, R_align, t_align) for p in raw_polys]

    # 2. スケール決定（auto または 手動倍率）
    if str(scale_arg).lower() == "auto":
        scale = estimate_auto_scale(leveled_100, preset)
        print(f"  [自動スケール] 包装メロンパン収納＆220mmベッド収容の最適倍率を算出 -> {scale * 100:.1f}%")
    else:
        v = float(str(scale_arg).replace("%", ""))
        scale = v / 100.0 if v > 3.0 else v
        if not (0.80 <= scale <= 1.80):
            raise ValueError(f"倍率は 80%〜180% の範囲で指定してください: {scale_arg}")
        print(f"  [手動スケール] 指定倍率 -> {scale * 100:.1f}%")

    scaled_tmp = [apply_linear_transform(p, np.eye(3) * scale, np.zeros(3)) for p in leveled_100]
    _, bmin_s, bmax_s = compute_combined_bounds(scaled_tmp)
    brain_polys = [translate_poly(p, 0.0, 0.0, -float(bmin_s[2])) for p in scaled_tmp]
    _, bmin, bmax = compute_combined_bounds(brain_polys)
    print(f"  [脳外形サイズ] X={bmax[0]-bmin[0]:.1f}mm x Y={bmax[1]-bmin[1]:.1f}mm x Z={bmax[2]-bmin[2]:.1f}mm")

    # 3. 高解像度SDFグリッド構築 (0.65mm)
    sp = float(SDF_SPACING_MM)
    pad_x = HINGE_BARREL_R + 14.0
    pad_y = 10.0
    pad_z_bot = max(SOCKET_DEPTH + 14.0, LOCK_PIN_Z_OFFSET + 16.0)
    pad_z_top = 8.0

    ox = float(bmin[0] - pad_x)
    oy = float(bmin[1] - pad_y)
    oz = float(bmin[2] - pad_z_bot)
    nx = int(math.ceil((bmax[0] - bmin[0] + 2.0 * pad_x) / sp)) + 1
    ny = int(math.ceil((bmax[1] - bmin[1] + 2.0 * pad_y) / sp)) + 1
    nz = int(math.ceil((bmax[2] - bmin[2] + pad_z_bot + pad_z_top) / sp)) + 1

    xs = ox + np.arange(nx, dtype=np.float32) * sp
    ys = oy + np.arange(ny, dtype=np.float32) * sp
    zs = oz + np.arange(nz, dtype=np.float32) * sp

    print(f"  [SDFボリューム] 構築中 ({nx}x{ny}x{nz}, {sp}mm)...")
    brain_mask = rasterize_polys_to_grid(brain_polys, (ox, oy, oz), sp, (nz, ny, nx))
    d_brain, d_closed = compute_brain_sdfs(brain_mask, sp, close_radius_mm=4.5)

    # 4. メロンパン空洞の最適配置 ＆ 前方寄り冠状断面の決定
    b_arr = [bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2]]
    y_cav, z_floor, exact_min_wall = optimize_cavity_placement(d_closed, (ox, oy, oz), sp, b_arr, preset)
    y_cut = y_cav + float(preset["y_cut_offset"])
    print(
        f"  [空洞配置] 中心Y={y_cav:+.1f}mm, 棚床Z={z_floor:.1f}mm, 仏壇切断面Y={y_cut:+.1f}mm "
        f"(推定最小壁厚={exact_min_wall:.1f}mm)"
    )
    if exact_min_wall < 3.0:
        print("  [警告] 壁厚が薄くなっています。スケールを 5〜10% 上げるか 'mini' プリセットを検討してください。")

    # 5. 空洞SDF ＆ 深脳溝・小脳テント隙間の内部壁補強（外観の脳溝は100%無加工で維持）
    X_full = xs[None, None, :]
    Y_full = ys[None, :, None]
    Z_full = zs[:, None, None]
    d_cav = sdf_melonpan_cavity(
        X_full, Y_full, Z_full, y_cav, z_floor,
        preset["cav_w"], preset["cav_d"], preset["cav_h"],
        wall_h=preset["wall_h"], corner_r=preset["corner_r"],
    ).astype(np.float32)

    w_reinf = float(preset["min_wall"])
    d_brain_reinf = np.where(
        d_cav >= -w_reinf,
        np.maximum(d_brain, np.minimum(d_closed, w_reinf)),
        d_brain,
    ).astype(np.float32)

    # 小脳テント隙間等による空洞奥壁の逆U字貫通穴を脳内部限定でソリッド裏打ち
    closed_mask = d_closed >= 0.0
    encl_mask = compute_enclosed_internal_mask(brain_mask | closed_mask)
    liner_zone = encl_mask & (d_cav >= -4.5)
    d_brain_reinf = np.where(liner_zone, np.maximum(d_brain_reinf, d_cav + 4.5), d_brain_reinf).astype(np.float32)
    del encl_mask, liner_zone

    d_shelf_pad = np.minimum(
        sdf_box(X_full, Y_full, Z_full, -0.5 * preset["cav_w"], 0.5 * preset["cav_w"], y_cut, y_cav + 0.5 * preset["cav_d"], z_floor - 4.5, z_floor),
        d_closed,
    ).astype(np.float32)
    d_brain_reinf = np.maximum(d_brain_reinf, d_shelf_pad)
    del d_brain, d_closed, d_shelf_pad
    d_shell = np.minimum(d_brain_reinf, -d_cav)

    # 6. フラッシュ埋め込み蝶番の最適位置決定（閉包外形ベースで赤道へ密着＋130°以上開角＋上方ピン挿入クリア）
    z_h0, z_h1 = choose_optimal_hinge_z_band(closed_mask, xs, ys, zs, y_cut, z_floor, preset["cav_h"])
    k_bot = (z_h0, z_h0 + HINGE_BOT_KNUCKLE_MM)
    k_mid = (z_h0 + HINGE_BOT_KNUCKLE_MM + HINGE_AXIAL_GAP_MM, z_h1 - HINGE_TOP_KNUCKLE_MM - HINGE_AXIAL_GAP_MM)
    k_top = (z_h1 - HINGE_TOP_KNUCKLE_MM, z_h1)

    x_h_R, x_h_L, max_open_deg, front_prot, top_clear_ok = optimize_flush_hinge_x_positions(
        brain_mask, closed_mask, d_brain_reinf, d_shell, xs, ys, zs, (ox, oy, oz), sp, y_cut, z_h0, z_h1, HINGE_BARREL_R, preset["cav_w"]
    )
    del closed_mask
    prot_str = f"正面から完全非露出 ({front_prot:+.1f}mm)" if front_prot <= 0.1 else f"正面飛び出し {front_prot:+.1f}mm"
    print(
        f"  [フラッシュ蝶番] 右軸X={x_h_R:+.1f}mm / 左軸X={x_h_L:+.1f}mm / 切断面Y={y_cut:+.1f}mm / "
        f"Z=[{z_h0:.1f},{z_h1:.1f}]mm | {prot_str} | 開角={max_open_deg:.0f}° | 上方ピン挿入={'OK' if top_clear_ok else '逃げ穴追加'}"
    )

    # 7. ネオジム磁石ポケット自動配置
    mag_pts = []
    if enable_magnets:
        mag_pts = find_magnet_positions(
            d_brain_reinf, d_cav, xs, ys, zs, y_cut, z_floor, preset["cav_h"], x_h_R, x_h_L
        )
        print(f"  [磁石ポケット] {len(mag_pts)}箇所を自動配置: " + ", ".join(f"{t}({x:+.1f},{z:.1f})" for x, z, t in mag_pts))

    # 8. 背面本体の底面スタンド受け座位置を決定
    z_brain_min = float(bmin[2])
    y_mount_hi = min(y_cav + preset["cav_d"] * 0.5 - BOSS_RY - 4.0, float(bmax[1]) - BOSS_RY - 18.0)
    y_mount_lo = y_cut + BOSS_RY + 12.0
    if y_mount_lo > y_mount_hi:
        y_mount = 0.5 * (y_cut + y_cav + preset["cav_d"] * 0.5)
    else:
        y_mount = max(y_mount_lo, min(y_cav + 18.0, y_mount_hi))

    z_boss_bot = compute_safe_boss_bottom_z(brain_mask, xs, ys, zs, y_mount, z_brain_min, z_floor)
    stand_height = max(
        float(STAND_MIN_HEIGHT_MM),
        (abs(y_mount) / math.tan(math.radians(30.0))) + base_thick_eff + 6.0,
    )
    print(
        f"  [スタンド接合] 背面受け座 Y={y_mount:+.1f}mm, 底Z={z_boss_bot:.1f}mm, ホゾ隙間={SOCKET_CLEARANCE:.2f}mm "
        f"(棚床との肉厚={z_floor - (z_boss_bot + SOCKET_DEPTH):.1f}mm, スタンド高={stand_height:.1f}mm)"
    )

    del brain_mask, d_brain_reinf
    gc.collect()

    half_cor = 0.5 * float(DOOR_CORONAL_GAP_MM)
    half_mid = 0.5 * float(DOOR_MIDLINE_GAP_MM)
    x_gus_in = max(24.0, preset["cav_w"] * 0.5 - 16.0)
    gus_y_depth = HINGE_BARREL_R * 0.78
    x_gus_out_L = x_h_L - 1.0
    x_gus_out_R = x_h_R + 1.0
    r_bot_tip = max(HINGE_EJECT_BORE_R + 1.0, HINGE_BARREL_R - HINGE_BOT_CONE_H * 0.78)
    r_top_tip = max(HINGE_BORE_R + 1.25, HINGE_BARREL_R - HINGE_TOP_CHAMFER_H * 0.68)

    # ==========================================================================
    # PART 1: MelonpanBrain_BackBody.stl (背面本体＋フラッシュ上下テーパーナックル＋底面ホゾ穴)
    # ==========================================================================
    print("\n  [1/5] 背面本体 (MelonpanBrain_BackBody.stl) を生成中...")
    iy_b0 = max(0, int(np.searchsorted(ys, y_cut - HINGE_BARREL_R - 3.0)))
    xs_b, ys_b, zs_b = xs, ys[iy_b0:], zs
    Xb, Yb, Zb = xs_b[None, None, :], ys_b[None, :, None], zs_b[:, None, None]
    d_sh_b = d_shell[:, iy_b0:, :]
    d_cv_b = d_cav[:, iy_b0:, :]

    # 下ナックルのみ下端45°支持リブ(5mm)を付け、上ナックルは水平カットで対向ナックル帯域へ垂れないようにする
    gus_bL = np.maximum(
        sdf_hinge_gusset(Xb, Yb, Zb, x_gus_in, x_gus_out_L, y_cut + half_cor, y_cut + gus_y_depth, k_bot[0], k_bot[1], +1, slope_drop=5.0),
        sdf_hinge_gusset(Xb, Yb, Zb, x_gus_in, x_gus_out_L, y_cut + half_cor, y_cut + gus_y_depth, k_top[0], k_top[1], +1, slope_drop=0.0),
    )
    gus_bR = np.maximum(
        sdf_hinge_gusset(Xb, Yb, Zb, -x_gus_in, x_gus_out_R, y_cut + half_cor, y_cut + gus_y_depth, k_bot[0], k_bot[1], -1, slope_drop=5.0),
        sdf_hinge_gusset(Xb, Yb, Zb, -x_gus_in, x_gus_out_R, y_cut + half_cor, y_cut + gus_y_depth, k_top[0], k_top[1], -1, slope_drop=0.0),
    )
    boss_ell = (1.0 - np.hypot(Xb / BOSS_RX, (Yb - y_mount) / BOSS_RY)) * BOSS_RY
    d_boss = np.minimum(boss_ell, np.minimum(Zb - z_boss_bot, (z_floor - 1.0) - Zb))

    d_back = np.minimum(smax(np.maximum(d_sh_b, np.maximum(gus_bL, gus_bR)), d_boss, k=2.0), Yb - (y_cut + half_cor))
    d_back = np.minimum(d_back, -d_cv_b)

    rel_b = np.maximum(
        sdf_cylinder_z(Xb, Yb, Zb, x_h_L, y_cut, HINGE_BARREL_R + HINGE_RELIEF_GAP, k_mid[0] - 0.35, k_mid[1] + 0.35),
        sdf_cylinder_z(Xb, Yb, Zb, x_h_R, y_cut, HINGE_BARREL_R + HINGE_RELIEF_GAP, k_mid[0] - 0.35, k_mid[1] + 0.35),
    )
    d_back = np.minimum(d_back, -rel_b)

    bar_b = np.maximum(
        np.maximum(
            sdf_tapered_barrel_z(Xb, Yb, Zb, x_h_L, y_cut, HINGE_BARREL_R, k_bot[0], k_bot[1], bot_cone_h=HINGE_BOT_CONE_H, r_bot_tip=r_bot_tip),
            sdf_tapered_barrel_z(Xb, Yb, Zb, x_h_L, y_cut, HINGE_BARREL_R, k_top[0], k_top[1], top_chamfer_h=HINGE_TOP_CHAMFER_H, r_top_tip=r_top_tip),
        ),
        np.maximum(
            sdf_tapered_barrel_z(Xb, Yb, Zb, x_h_R, y_cut, HINGE_BARREL_R, k_bot[0], k_bot[1], bot_cone_h=HINGE_BOT_CONE_H, r_bot_tip=r_bot_tip),
            sdf_tapered_barrel_z(Xb, Yb, Zb, x_h_R, y_cut, HINGE_BARREL_R, k_top[0], k_top[1], top_chamfer_h=HINGE_TOP_CHAMFER_H, r_top_tip=r_top_tip),
        ),
    )
    d_back = np.maximum(d_back, bar_b)

    # 底付き段付きピン穴（主穴φ3.5mmは z_h0 で止まりピン落下ゼロ＋底面φ1.9mm押出穴で分解も自在）
    z_bore_top_end = (z_h1 + 16.0) if not top_clear_ok else (z_h1 + 4.0)
    bores_main = np.maximum(
        sdf_cylinder_z(Xb, Yb, Zb, x_h_L, y_cut, HINGE_BORE_R, z_h0, z_bore_top_end),
        sdf_cylinder_z(Xb, Yb, Zb, x_h_R, y_cut, HINGE_BORE_R, z_h0, z_bore_top_end),
    )
    bores_eject = np.maximum(
        sdf_cylinder_z(Xb, Yb, Zb, x_h_L, y_cut, HINGE_EJECT_BORE_R, z_h0 - HINGE_BOT_CONE_H - 2.0, z_h0 + 1.0),
        sdf_cylinder_z(Xb, Yb, Zb, x_h_R, y_cut, HINGE_EJECT_BORE_R, z_h0 - HINGE_BOT_CONE_H - 2.0, z_h0 + 1.0),
    )
    d_back = np.minimum(d_back, -np.maximum(bores_main, bores_eject))
    if not top_clear_ok:
        # 万一上方挿入が狭い症例でもピン頭が確実に収まる座ぐり空間を確保
        hd_rel = np.maximum(
            sdf_cylinder_z(Xb, Yb, Zb, x_h_L, y_cut, HINGE_PIN_HEAD_R + 0.5, z_h1, z_h1 + HINGE_PIN_HEAD_LEN + 2.0),
            sdf_cylinder_z(Xb, Yb, Zb, x_h_R, y_cut, HINGE_PIN_HEAD_R + 0.5, z_h1, z_h1 + HINGE_PIN_HEAD_LEN + 2.0),
        )
        d_back = np.minimum(d_back, -hd_rel)
        del hd_rel

    for mx, mz, _ in mag_pts:
        d_back = np.minimum(d_back, -sdf_cylinder_y(Xb, Yb, Zb, mx, mz, MAGNET_POCKET_R, y_cut - 1.0, y_cut + half_cor + MAGNET_POCKET_DEPTH))
    d_sock = sdf_chamfered_rect_prism_z(
        Xb, Yb, Zb, 0.0, y_mount,
        TENON_HX + SOCKET_CLEARANCE, TENON_HY + SOCKET_CLEARANCE, TENON_CHAMFER,
        z_boss_bot - 2.0, z_boss_bot + SOCKET_DEPTH,
    )
    d_lock_b = sdf_teardrop_bore_x(Xb, Yb, Zb, y_mount, z_boss_bot + LOCK_PIN_Z_OFFSET, LOCK_BORE_R, -(BOSS_RX + 6.0), BOSS_RX + 6.0)
    d_back = np.minimum(d_back, -np.maximum(d_sock, d_lock_b))

    back_raw = extract_watertight_part(d_back, (float(xs_b[0]), float(ys_b[0]), float(zs_b[0])), sp, keep_largest=True)
    del d_back, gus_bL, gus_bR, d_boss, rel_b, bar_b, bores_main, bores_eject, d_sock, d_lock_b
    gc.collect()

    bb_b = back_raw.GetBounds()
    back_print = translate_poly(back_raw, -0.5 * (bb_b[0] + bb_b[1]), -0.5 * (bb_b[2] + bb_b[3]), -bb_b[4])
    write_stl(back_print, os.path.join(save_dir, "MelonpanBrain_BackBody.stl"))
    _log_stl_info("MelonpanBrain_BackBody.stl", back_print, save_dir)

    # ==========================================================================
    # PART 2: MelonpanBrain_DoorLeft.stl (左前扉 X >= +0.25)
    # ==========================================================================
    print("  [2/5] 左前扉 (MelonpanBrain_DoorLeft.stl) を生成中...")
    iy_f1 = min(ny, int(np.searchsorted(ys, y_cut + HINGE_BARREL_R + 3.0)) + 1)
    ix_l0 = max(0, int(np.searchsorted(xs, -3.0)))
    xs_l, ys_l, zs_l = xs[ix_l0:], ys[:iy_f1], zs
    Xl, Yl, Zl = xs_l[None, None, :], ys_l[None, :, None], zs_l[:, None, None]
    d_sh_l = d_shell[:, :iy_f1, ix_l0:]
    d_cv_l = d_cav[:, :iy_f1, ix_l0:]

    gus_dL = sdf_hinge_gusset(Xl, Yl, Zl, x_gus_in, x_gus_out_L, y_cut - gus_y_depth, y_cut - half_cor, k_mid[0], k_mid[1], +1, slope_drop=0.0)
    d_doorL = np.minimum(np.maximum(d_sh_l, gus_dL), np.minimum((y_cut - half_cor) - Yl, Xl - half_mid))
    d_doorL = np.minimum(d_doorL, -d_cv_l)
    rel_dL = np.maximum(
        sdf_tapered_barrel_z(
            Xl, Yl, Zl, x_h_L, y_cut, HINGE_BARREL_R + HINGE_RELIEF_GAP,
            k_bot[0], k_bot[1] + 0.35, bot_cone_h=HINGE_BOT_CONE_H + 0.5, r_bot_tip=r_bot_tip + HINGE_RELIEF_GAP,
        ),
        sdf_tapered_barrel_z(
            Xl, Yl, Zl, x_h_L, y_cut, HINGE_BARREL_R + HINGE_RELIEF_GAP,
            k_top[0] - 0.35, k_top[1] + HINGE_PIN_HEAD_LEN + 0.6, top_chamfer_h=HINGE_TOP_CHAMFER_H, r_top_tip=HINGE_PIN_HEAD_R + 0.7,
        ),
    )
    d_doorL = np.minimum(d_doorL, -rel_dL)
    if not top_clear_ok:
        d_doorL = np.minimum(d_doorL, -sdf_cylinder_z(Xl, Yl, Zl, x_h_L, y_cut, HINGE_BORE_R + 0.3, z_h1, z_h1 + 16.0))
    d_doorL = np.maximum(d_doorL, sdf_cylinder_z(Xl, Yl, Zl, x_h_L, y_cut, HINGE_BARREL_R, k_mid[0], k_mid[1]))
    d_doorL = np.minimum(d_doorL, -sdf_cylinder_z(Xl, Yl, Zl, x_h_L, y_cut, HINGE_BORE_R, k_mid[0] - 2.0, k_mid[1] + 2.0))
    for mx, mz, _ in mag_pts:
        if mx > 0:
            d_doorL = np.minimum(d_doorL, -sdf_cylinder_y(Xl, Yl, Zl, mx, mz, MAGNET_POCKET_R, y_cut - half_cor - MAGNET_POCKET_DEPTH, y_cut + 1.0))

    doorL_raw = extract_watertight_part(d_doorL, (float(xs_l[0]), float(ys_l[0]), float(zs_l[0])), sp, keep_largest=True)
    del d_doorL, gus_dL, rel_dL
    gc.collect()

    bb_l = doorL_raw.GetBounds()
    doorL_print = translate_poly(doorL_raw, -0.5 * (bb_l[0] + bb_l[1]), -0.5 * (bb_l[2] + bb_l[3]), -bb_l[4])
    write_stl(doorL_print, os.path.join(save_dir, "MelonpanBrain_DoorLeft.stl"))
    _log_stl_info("MelonpanBrain_DoorLeft.stl", doorL_print, save_dir)

    # ==========================================================================
    # PART 3: MelonpanBrain_DoorRight.stl (右前扉 X <= -0.25)
    # ==========================================================================
    print("  [3/5] 右前扉 (MelonpanBrain_DoorRight.stl) を生成中...")
    ix_r1 = min(nx, int(np.searchsorted(xs, 3.0)) + 1)
    xs_r, ys_r, zs_r = xs[:ix_r1], ys[:iy_f1], zs
    Xr, Yr, Zr = xs_r[None, None, :], ys_r[None, :, None], zs_r[:, None, None]
    d_sh_r = d_shell[:, :iy_f1, :ix_r1]
    d_cv_r = d_cav[:, :iy_f1, :ix_r1]

    gus_dR = sdf_hinge_gusset(Xr, Yr, Zr, -x_gus_in, x_gus_out_R, y_cut - gus_y_depth, y_cut - half_cor, k_mid[0], k_mid[1], -1, slope_drop=0.0)
    d_doorR = np.minimum(np.maximum(d_sh_r, gus_dR), np.minimum((y_cut - half_cor) - Yr, -half_mid - Xr))
    d_doorR = np.minimum(d_doorR, -d_cv_r)
    rel_dR = np.maximum(
        sdf_tapered_barrel_z(
            Xr, Yr, Zr, x_h_R, y_cut, HINGE_BARREL_R + HINGE_RELIEF_GAP,
            k_bot[0], k_bot[1] + 0.35, bot_cone_h=HINGE_BOT_CONE_H + 0.5, r_bot_tip=r_bot_tip + HINGE_RELIEF_GAP,
        ),
        sdf_tapered_barrel_z(
            Xr, Yr, Zr, x_h_R, y_cut, HINGE_BARREL_R + HINGE_RELIEF_GAP,
            k_top[0] - 0.35, k_top[1] + HINGE_PIN_HEAD_LEN + 0.6, top_chamfer_h=HINGE_TOP_CHAMFER_H, r_top_tip=HINGE_PIN_HEAD_R + 0.7,
        ),
    )
    d_doorR = np.minimum(d_doorR, -rel_dR)
    if not top_clear_ok:
        d_doorR = np.minimum(d_doorR, -sdf_cylinder_z(Xr, Yr, Zr, x_h_R, y_cut, HINGE_BORE_R + 0.3, z_h1, z_h1 + 16.0))
    d_doorR = np.maximum(d_doorR, sdf_cylinder_z(Xr, Yr, Zr, x_h_R, y_cut, HINGE_BARREL_R, k_mid[0], k_mid[1]))
    d_doorR = np.minimum(d_doorR, -sdf_cylinder_z(Xr, Yr, Zr, x_h_R, y_cut, HINGE_BORE_R, k_mid[0] - 2.0, k_mid[1] + 2.0))
    for mx, mz, _ in mag_pts:
        if mx < 0:
            d_doorR = np.minimum(d_doorR, -sdf_cylinder_y(Xr, Yr, Zr, mx, mz, MAGNET_POCKET_R, y_cut - half_cor - MAGNET_POCKET_DEPTH, y_cut + 1.0))

    doorR_raw = extract_watertight_part(d_doorR, (float(xs_r[0]), float(ys_r[0]), float(zs_r[0])), sp, keep_largest=True)
    del d_doorR, gus_dR, rel_dR, d_shell, d_cav
    gc.collect()

    bb_r = doorR_raw.GetBounds()
    doorR_print = translate_poly(doorR_raw, -0.5 * (bb_r[0] + bb_r[1]), -0.5 * (bb_r[2] + bb_r[3]), -bb_r[4])
    write_stl(doorR_print, os.path.join(save_dir, "MelonpanBrain_DoorRight.stl"))
    _log_stl_info("MelonpanBrain_DoorRight.stl", doorR_print, save_dir)

    # ==========================================================================
    # PART 4: MelonpanBrain_Stand.stl (φ164mm専用スイープスタンド・サポート不要)
    # ==========================================================================
    stand_fname = "MelonpanBrain_Stand_Ballast.stl" if ballast_recess else "MelonpanBrain_Stand.stl"
    print(f"  [4/5] 専用スタンド ({stand_fname}) を生成中...")
    label_lines = ["MELONPAN BRAIN", f"{case_name[:16]} {int(round(scale*100))}%"] if engrave_stand else None
    stand_poly = build_stand_poly(
        y_mount=y_mount,
        stand_height=stand_height,
        label_lines=label_lines,
        ballast_recess=ballast_recess,
    )
    write_stl(stand_poly, os.path.join(save_dir, stand_fname))
    _log_stl_info(stand_fname, stand_poly, save_dir)

    # ==========================================================================
    # PART 5: MelonpanBrain_HardwarePins.stl (D断面ピン3本セット・サポート不要)
    # ==========================================================================
    print("  [5/5] 蝶番ピン×2(φ3.2)＋スタンド固定ピン×1(φ4.0) (MelonpanBrain_HardwarePins.stl) を生成中...")
    hinge_pin_len = float(HINGE_HEIGHT_MM) - 0.8
    lock_pin_len = float(BOSS_RX * 2.0) + 4.0
    pins_poly = build_hardware_pins_poly(hinge_pin_len=hinge_pin_len, lock_pin_len=lock_pin_len)
    write_stl(pins_poly, os.path.join(save_dir, "MelonpanBrain_HardwarePins.stl"))
    _log_stl_info("MelonpanBrain_HardwarePins.stl", pins_poly, save_dir)

    # ==========================================================================
    # 4面完成予想プレビューPNG出力（正面0°・仏壇全開・右側面・3/4斜め）
    # ==========================================================================
    if EXPORT_PREVIEW_PNG:
        print("  -> 4面完成予想プレビュー画像 (MelonpanBrain_Preview.png) をレンダリング中...")
        dz_asm = stand_height - z_boss_bot
        back_asm = translate_poly(back_raw, 0.0, 0.0, dz_asm)
        doorL_asm = translate_poly(doorL_raw, 0.0, 0.0, dz_asm)
        doorR_asm = translate_poly(doorR_raw, 0.0, 0.0, dz_asm)
        bread_asm = build_virtual_melonpan_poly(0.0, y_cav, z_floor + dz_asm + 0.5, preset["bread_rx"], preset["bread_rz"])
        preview_open = min(135.0, max_open_deg)
        ballast_tag = " | Ballast: 8x2 M16" if ballast_recess else ""
        prot_tag = "Flush Hinge (0mm Front)" if front_prot <= 0.1 else f"Flush Hinge ({front_prot:+.1f}mm)"
        footer = (
            f"Melonpan Brain | {case_name} ({int(round(scale*100))}%) | "
            f"{prot_tag} | Base Dia {STAND_BASE_RADIUS_MM*2:.0f}mm{ballast_tag}"
        )
        render_assembly_preview_4panel(
            back_asm, doorL_asm, doorR_asm, stand_poly, bread_asm,
            x_h_R, x_h_L, y_cut, preview_open,
            os.path.join(save_dir, "MelonpanBrain_Preview.png"),
            footer,
        )
        print("  [プレビュー出力] MelonpanBrain_Preview.png")

    print(f"\n=== 全5パーツ＋プレビュー生成完了: {save_dir} ===\n")


def _log_stl_info(fname, poly, save_dir):
    b = poly.GetBounds()
    sx, sy, sz = b[1] - b[0], b[3] - b[2], b[5] - b[4]
    defects = count_mesh_defects(poly)
    mb = os.path.getsize(os.path.join(save_dir, fname)) / (1024 * 1024)
    warn = " [注意: 220mmベッド超過]" if max(sx, sy, sz) > 218.0 else ""
    print(
        f"    -> {fname} ({mb:.2f} MB, faces={poly.GetNumberOfCells():,}, "
        f"defects={defects}, size={sx:.1f}x{sy:.1f}x{sz:.1f}mm){warn}"
    )


def interactive_select(output_root):
    if not os.path.isdir(output_root):
        raise FileNotFoundError(f"出力フォルダが見つかりません: {output_root}")
    cases = sorted([
        d for d in os.listdir(output_root)
        if not d.startswith(".")
        and d != "longitudinal"
        and os.path.isdir(os.path.join(output_root, d))
    ])
    if not cases:
        raise RuntimeError("output/ 内に生成済みの症例フォルダがありません。先に run_mac.command 等でSTLを生成してください。")

    print("============================================================")
    print(" 脳メロンパン入れ（フラッシュ蝶番・仏壇開き＋専用スタンド）")
    print("============================================================")
    for idx, c in enumerate(cases, 1):
        print(f"   [{idx}] {c}")
    print("")
    c_raw = input("症例番号を入力 (Enterで [1]): ").strip() or "1"
    if not c_raw.isdigit() or not (1 <= int(c_raw) <= len(cases)):
        raise ValueError("無効な症例番号です。")
    target_case = cases[int(c_raw) - 1]

    print("")
    print(" 入れたいメロンパンのサイズを選択してください（包装袋ごと収納）:")
    print(f"   [1] {MELONPAN_PRESETS['standard']['label']}")
    print(f"   [2] {MELONPAN_PRESETS['mini']['label']}")
    p_raw = input(" 番号を入力 (Enterで [1]): ").strip() or "1"
    preset_key = "mini" if p_raw == "2" else "standard"

    print("")
    s_raw = input("脳モデルの倍率 [%] を入力 (Enterで 'auto'=自動最適倍率 / 例: 125 / 137): ").strip() or "auto"

    print("")
    m_raw = input("扉合わせ面にネオジム磁石ポケット (φ6×3mm・退避深さ3.7mm) を開けますか？ (Y/n): ").strip()
    enable_magnets = not (m_raw.lower() == "n")

    print("")
    b_raw = input("スタンド底面に市販ワッシャー用おもりザグリ（JIS M16平座金×16枚用・サポート不要）を追加しますか？ [通常は N] (y/N): ").strip()
    ballast_recess = (b_raw.lower() == "y")

    print("")
    e_raw = input("スタンド底面に文字刻印を入れますか？ (Y/n): ").strip()
    engrave_stand = not (e_raw.lower() == "n")

    return {
        "case_dir": os.path.join(output_root, target_case),
        "preset": preset_key,
        "scale": s_raw,
        "magnets": enable_magnets,
        "ballast": ballast_recess,
        "engrave": engrave_stand,
    }


def main():
    parser = argparse.ArgumentParser(
        description="脳3Dモデルから正面飛び出しゼロのフラッシュ蝶番・仏壇開きメロンパン入れ一式を自動生成"
    )
    parser.add_argument("--case_dir", default=None, help="症例のSTL出力ディレクトリ (例: output/0001_PLAN_11y)")
    parser.add_argument("--output_root", default="/stl_out", help="対話選択時のoutputルート")
    parser.add_argument("--interactive", action="store_true", help="対話メニューで設定を選択")
    parser.add_argument("--preset", choices=["standard", "mini"], default="standard", help="メロンパン空洞サイズ")
    parser.add_argument("--scale", default="auto", help="脳の倍率 ('auto' または 125 / 137 等の数値)")
    parser.add_argument("--no_magnets", action="store_true", help="ネオジム磁石ポケットを無効化")
    parser.add_argument("--ballast_recess", action="store_true", help="スタンド底面にホームセンター平ワッシャー用(φ32mm×2段×8箇所)おもりザグリを追加")
    parser.add_argument("--no_engrave", action="store_true", help="スタンド底面の刻印を無効化")
    parser.add_argument("--out_dir", default=None, help="出力先フォルダ（省略時は <case_dir>/melonpan_case）")
    args = parser.parse_args()

    if args.interactive or not args.case_dir:
        cfg = interactive_select(args.output_root)
        generate_melonpan_case(
            case_dir=cfg["case_dir"],
            preset_key=cfg["preset"],
            scale_arg=cfg["scale"],
            enable_magnets=cfg["magnets"],
            engrave_stand=cfg["engrave"],
            ballast_recess=cfg["ballast"],
        )
        return

    generate_melonpan_case(
        case_dir=args.case_dir,
        preset_key=args.preset,
        scale_arg=args.scale,
        enable_magnets=(not args.no_magnets),
        engrave_stand=(not args.no_engrave),
        ballast_recess=args.ballast_recess,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()