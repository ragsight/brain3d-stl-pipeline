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
from vtkmodules.vtkFiltersSources import vtkCubeSource, vtkCylinderSource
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
# 【調整パラメータ】モニター上ギャラリー用 脳モデル（汎用レール＋φ4mm円形ピン対応）
# ==============================================================================
AUTO_LEVEL_HEAD = True                   # True: lh_pial / rh_pial から左右傾き・首振りを自動水平補正
DEFAULT_SCALE_PCT = 30.0                 # 推奨縮尺 30%（前後約51mm・約19g・0.4mmノズルで脳溝鮮明）

# 汎用レールピン仕様（cad/monitor_pins.scad と完全同期）
PIN_STICKOUT_MM = 22.0                   # レール天面(Z=0)からのピン露出高 [mm]（全長27mm中 5mmレール内）
PIN_BORE_DIA_MM = 4.35                   # 脳側円形ピン穴径 [mm]（φ4.0mm印刷ピン/金属丸棒で360°回転可）
PIN_BORE_CHAMFER_MM = 1.0                # 穴入口の45°差し込みガイド面取り [mm]
PIN_BORE_TOP_MARGIN_MM = 0.30            # ピン先端の上部クリアランス [mm]（さらに45°円錐天井で垂れゼロ）
MIN_FLOAT_CLEARANCE_MM = 4.0             # 脳最下端（延髄/小脳）とレール天面との最小隙間 [mm]
TARGET_ENGAGEMENT_MM = 10.0              # 脳実質内への理想差し込み深さ [mm]
MIN_ROOF_THICKNESS_MM = 5.0              # ピン先端〜脳頂までの最小安全肉厚 [mm]
BORE_WALL_REINF_MM = 1.6                 # 穴壁周囲の深脳溝裏打ち肉厚 [mm]（外観の脳溝は無加工維持）

# 2色カットモデルの灰白質外殻保護設定（30%縮小時の皮質薄殻破れ・白質飛び出しを完全防止）
MIN_CORTICAL_GM_MM = 0.62                # 外側皮質表面で保証する最小灰白質厚 [mm]（0.4mmノズルで破れ・白質露出ゼロ）
MIN_ISLAND_VOL_MM3 = 0.60                # 浮遊微細片の自動除去しきい値 [mm^3]（視床・基底核・海馬は完全保持）

# メッシュ品質・表面平滑化設定
SURFACE_SMOOTH_VOX = 1.35                # SDFガウス平滑化強度 [ボクセル]（1.15=脳溝くっきり / 1.35=標準滑らか / 1.60=さらに滑らか）
DECIMATE_ERROR_MM = 0.03                 # 全脳向け高精度軽量化誤差上限 [mm]
CUT_DECIMATE_ERROR_MM = 0.025            # 2色カット接合面向け超高精度誤差上限 [mm]

# プレビュー画像設定
EXPORT_PREVIEW_PNG = True
PREVIEW_PANEL_SIZE = 440
PREVIEW_BG_COLOR = (1.0, 1.0, 1.0)
PREVIEW_BRAIN_COLOR = (0.80, 0.82, 0.85)  # 全脳：マットライトグレー
PREVIEW_GM_COLOR = (0.80, 0.82, 0.85)     # 2色カット灰白質
PREVIEW_WM_COLOR = (0.94, 0.86, 0.72)     # 2色カット白質（ウォームアイボリー）
PREVIEW_RAIL_COLOR = (0.16, 0.18, 0.21)   # マットブラックレール＆ピン
PREVIEW_MON_COLOR = (0.28, 0.30, 0.34)    # 仮想モニターベゼル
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


def load_whole_brain_polys(case_dir):
    """個別閉曲面STLを優先読込（重なり部の偶数パリティ穴あき防止）。無ければWholeBrain_Combined.stlを使用。"""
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


def load_cut_model_polys(case_dir):
    """
    2色カット用STLを読み込む。
    CutReady_WholeBrain_HollowVentricles.stl（脳室空洞付き厚肉ソリッド）が存在すれば併せて返し、
    薄殻灰白質のラスタライズ欠損を根本防止する。
    """
    gm_path = os.path.join(case_dir, "cut_models", "CutReady_GrayMatter.stl")
    wm_path = os.path.join(case_dir, "cut_models", "CutReady_WhiteMatter.stl")
    hollow_path = os.path.join(case_dir, "cut_models", "CutReady_WholeBrain_HollowVentricles.stl")
    if not (os.path.exists(gm_path) and os.path.exists(wm_path)):
        raise FileNotFoundError(
            f"2色カット用STLが見つかりません: {gm_path} / {wm_path}\n"
            "先にメインパイプライン [1] で cut_models/ を生成してください。"
        )
    hollow_poly = read_stl(hollow_path) if os.path.exists(hollow_path) else None
    return read_stl(gm_path), read_stl(wm_path), hollow_poly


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


def compute_sdfs(mask_zyx, spacing, close_radius_mm=1.8, smooth_factor=SURFACE_SMOOTH_VOX):
    """
    SimpleITK SignedMaurerDistanceMap + 厳密離散ガウス (DiscreteGaussianImageFilter) により、
    ボクセル階段状アーティファクトを完全に除去しつつ脳溝の立体感を保つ符号付き距離場 d_obj を算出する。
    """
    sp = float(spacing)
    bin_img = sitk.GetImageFromArray(mask_zyx.astype(np.uint8))
    bin_img.SetSpacing((sp, sp, sp))

    dist_img = sitk.SignedMaurerDistanceMap(
        bin_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True
    )
    # SignedMaurerDistanceMap の境界規約に依存せず、内外境界の厳密な中点を 0.0 へ自動補正
    d_raw = sitk.GetArrayFromImage(dist_img).astype(np.float32)
    if np.any(mask_zyx) and np.any(~mask_zyx):
        mid_shift = np.float32(0.5 * (float(d_raw[mask_zyx].min()) + float(d_raw[~mask_zyx].max())))
    else:
        mid_shift = np.float32(0.0)
    del d_raw

    smooth_sigma = max(sp * 0.65, sp * float(smooth_factor))
    gf = sitk.DiscreteGaussianImageFilter()
    gf.SetVariance(float(smooth_sigma * smooth_sigma))
    gf.SetUseImageSpacing(True)
    gf.SetMaximumKernelWidth(32)
    d_obj = (sitk.GetArrayFromImage(gf.Execute(dist_img)).astype(np.float32) - mid_shift)

    if close_radius_mm > 0.0:
        dil_img = sitk.Cast(dist_img >= -float(close_radius_mm), sitk.sitkUInt8)
        dist_dil_img = sitk.SignedMaurerDistanceMap(
            dil_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True
        )
        d_closed = (sitk.GetArrayFromImage(dist_dil_img).astype(np.float32) - np.float32(close_radius_mm) - mid_shift)
        del dil_img, dist_dil_img
    else:
        d_closed = d_obj

    del bin_img, dist_img
    return d_obj, d_closed


def compute_exterior_depth_sdf(whole_mask_zyx, spacing, seal_radius_mm=1.2):
    """
    脳の「外側大気」からの距離場 d_from_ext（外側大気<0、脳表=0、脳内部>0）を算出する。
    ・事前に seal_radius_mm で小孔や細い大脳縦裂を軽く閉じてから外側連結成分を特定するため、
      脳室空洞や脳梁内側へ外側大気が侵入せず、脳室壁・脳梁を一切削らない。
    """
    sp = float(spacing)
    _, d_sealed = compute_sdfs(whole_mask_zyx, sp, close_radius_mm=float(seal_radius_mm), smooth_factor=0.75)
    sealed_bg = (d_sealed < 0.0).astype(np.uint8)
    del d_sealed

    bg_img = sitk.GetImageFromArray(sealed_bg)
    cc_img = sitk.ConnectedComponent(bg_img)
    cc_arr = sitk.GetArrayFromImage(cc_img)
    ext_label = int(cc_arr[0, 0, 0])
    not_ext_mask = (cc_arr != ext_label)
    del bg_img, cc_img, cc_arr, sealed_bg

    d_from_ext, _ = compute_sdfs(not_ext_mask, sp, close_radius_mm=0.0, smooth_factor=1.15)
    del not_ext_mask
    return d_from_ext


def compute_near_mask(mask_zyx, spacing, radius_mm=1.2):
    """指定マスクから radius_mm 以内にあるボクセルのブールマスクをSimpleITKで高速算出"""
    sp = float(spacing)
    bin_img = sitk.GetImageFromArray(mask_zyx.astype(np.uint8))
    bin_img.SetSpacing((sp, sp, sp))
    dist_img = sitk.SignedMaurerDistanceMap(
        bin_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True
    )
    near = sitk.GetArrayFromImage(dist_img) >= -float(radius_mm)
    del bin_img, dist_img
    return near


def remove_small_sdf_islands(sdf_zyx, spacing, min_vol_mm3=MIN_ISLAND_VOL_MM3):
    """
    浮遊する極小ノイズ片（< min_vol_mm3）のみを除去し、
    皮質本体および視床・基底核・海馬などの真正な解剖学的島構造は100%保持する。
    """
    sp = float(spacing)
    min_vox = max(8, int(round(float(min_vol_mm3) / (sp ** 3))))
    bin_img = sitk.GetImageFromArray((sdf_zyx >= 0.0).astype(np.uint8))
    cc_img = sitk.ConnectedComponent(bin_img)
    relabeled = sitk.RelabelComponent(cc_img, minimumObjectSize=min_vox)
    keep_mask = sitk.GetArrayFromImage(relabeled) > 0
    del bin_img, cc_img, relabeled
    return np.where(keep_mask, sdf_zyx, np.minimum(sdf_zyx, -sp)).astype(np.float32)


def sdf_pin_socket_vertical(X, Y, Z, cx, cy, z_entry, z_tip, r_bore, chamfer_mm=1.0):
    """
    脳底から垂直に掘る円形ブラインドソケットSDF（内部 > 0）:
    - 入口 (z_entry 付近): 45°ガイド面取り（差し込みやすく縁欠け防止）
    - 主軸円筒: z <= z_tip で半径 r_bore（φ4.35mm）
    - 天井 (z > z_tip): 45°円錐天井（サポート不要＆垂れゼロで深さ精度を厳守）
    """
    rho = np.hypot(X - float(cx), Y - float(cy))
    r_b = float(r_bore)
    ch = float(chamfer_mm)
    zt = float(z_tip)
    ze = float(z_entry)

    r_cham = r_b + np.maximum(0.0, (ze + ch) - Z)
    r_low = np.minimum(r_b + ch, np.maximum(r_b, r_cham))
    r_top = r_b - np.maximum(0.0, Z - zt)
    r_eff = np.where(Z > zt, r_top, r_low)

    return np.minimum(r_eff - rho, (zt + r_b) - Z).astype(np.float32)


def find_optimal_pin_placement(solid_mask, d_closed, xs, ys, zs, pin_stickout=PIN_STICKOUT_MM):
    """
    脳（全脳またはカット済み半割）の3D体積重心 (cx, cy) 周辺を探索し、
    ・レール天面(Z=0)との最小浮き隙間 >= MIN_FLOAT_CLEARANCE_MM (4.0mm)
    ・脳実質へのピン差し込み深さ ≈ TARGET_ENGAGEMENT_MM (10.0mm、最低 6.0mm)
    ・ピン先端上の安全肉厚 >= MIN_ROOF_THICKNESS_MM (5.0mm)
    ・穴周囲の壁厚が十分にあること
    をすべて満たす最適ピン軸 (x_pin, y_pin) と配置高さ z_shift を自動決定する。
    """
    idx = np.argwhere(solid_mask)
    if len(idx) == 0:
        raise RuntimeError("有効な脳ボクセルが存在しません。")
    z_min_raw = float(zs[idx[:, 0].min()])
    z_max_raw = float(zs[idx[:, 0].max()])
    com_x = float(xs[idx[:, 2]].mean())
    com_y = float(ys[idx[:, 1]].mean())

    r_bore = 0.5 * float(PIN_BORE_DIA_MM)
    sp = float(xs[1] - xs[0])
    ox, oy = float(xs[0]), float(ys[0])
    nz, ny, nx = solid_mask.shape

    best = None
    for dx in np.linspace(-3.0, 3.0, 7):
        for dy in np.linspace(-2.5, 4.5, 8):
            px = com_x + float(dx)
            py = com_y + float(dy)
            ix = int(np.clip(round((px - ox) / sp), 0, nx - 1))
            iy = int(np.clip(round((py - oy) / sp), 0, ny - 1))
            col = solid_mask[:, iy, ix]
            iz_on = np.where(col)[0]
            if len(iz_on) < 10:
                continue

            z_ent_raw = float(zs[iz_on[0]])
            z_top_raw = float(zs[iz_on[-1]])
            if (z_top_raw - z_ent_raw) < 12.0:
                continue

            z_ent_rel = z_ent_raw - z_min_raw
            z_top_rel = z_top_raw - z_min_raw

            z_float = max(float(MIN_FLOAT_CLEARANCE_MM), float(pin_stickout) - float(TARGET_ENGAGEMENT_MM) - z_ent_rel)
            roof = (z_float + z_top_rel) - float(pin_stickout)
            if roof < float(MIN_ROOF_THICKNESS_MM):
                z_float += (float(MIN_ROOF_THICKNESS_MM) - roof)
                roof = (z_float + z_top_rel) - float(pin_stickout)

            eng = float(pin_stickout) - (z_float + z_ent_rel)
            if eng < 6.0 or roof < 4.0:
                continue

            z_shift = z_float - z_min_raw
            z_mid_raw = float(pin_stickout) - 0.5 * eng - z_shift
            iz_m = int(np.clip(round((z_mid_raw - float(zs[0])) / sp), 0, nz - 1))
            radial_wall = float(d_closed[iz_m, iy, ix]) - r_bore
            if radial_wall < 1.2:
                continue

            dist_com = math.hypot(dx, dy)
            sc = (
                -1.8 * dist_com
                + 1.2 * min(eng, 11.0)
                + 0.8 * min(radial_wall, 5.0)
                - 0.35 * max(0.0, z_float - 7.0)
            )
            if best is None or sc > best[0]:
                best = (sc, px, py, z_shift, z_float, z_ent_raw, eng, roof, radial_wall)

    if best is None:
        ix = int(np.clip(round((com_x - ox) / sp), 0, nx - 1))
        iy = int(np.clip(round((com_y - oy) / sp), 0, ny - 1))
        iz_on = np.where(solid_mask[:, iy, ix])[0]
        z_ent_raw = float(zs[iz_on[0]]) if len(iz_on) else z_min_raw
        z_top_raw = float(zs[iz_on[-1]]) if len(iz_on) else z_max_raw
        z_float = max(float(MIN_FLOAT_CLEARANCE_MM), float(pin_stickout) - 9.0 - (z_ent_raw - z_min_raw))
        z_shift = z_float - z_min_raw
        eng = float(pin_stickout) - (z_ent_raw + z_shift)
        roof = (z_top_raw + z_shift) - float(pin_stickout)
        return com_x, com_y, z_shift, z_float, z_ent_raw, eng, roof, 2.0

    _, px, py, z_shift, z_float, z_ent_raw, eng, roof, rw = best
    return px, py, z_shift, z_float, z_ent_raw, eng, roof, rw


def extract_watertight_part(
    sdf_zyx,
    origin_xyz,
    spacing,
    keep_largest=True,
    decimate_reduction=0.65,
    max_error_mm=DECIMATE_ERROR_MM,
):
    s = np.ascontiguousarray(sdf_zyx, dtype=np.float32).copy()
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

    if decimate_reduction > 0.0 and poly.GetNumberOfCells() > 25_000:
        n0 = poly.GetNumberOfCells()
        target_faces = max(25_000, int(round(n0 * (1.0 - min(float(decimate_reduction), 0.85)))))
        for _ in range(3):
            cur = poly.GetNumberOfCells()
            if cur <= int(target_faces * 1.03):
                break
            rem_r = min(0.80, 1.0 - (float(target_faces) / float(cur)))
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
            if next_poly.GetNumberOfCells() == 0 or next_poly.GetNumberOfCells() >= cur:
                break
            poly = next_poly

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


def load_font(size, bold=False):
    ttf_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = os.path.join(ttf_dir, name)
    return ImageFont.truetype(path, int(size)) if os.path.exists(path) else ImageFont.load_default()


def build_preview_rail_and_pin():
    """プレビュー専用の仮想スリムレール＋φ4mmピン＋モニターベゼルを生成（Z=0 がレール天面）"""
    rail = vtkCubeSource()
    rail.SetXLength(72.0)
    rail.SetYLength(54.0)
    rail.SetZLength(7.0)
    rail.SetCenter(0.0, 11.0, -3.5)
    rail.Update()

    lip = vtkCubeSource()
    lip.SetXLength(72.0)
    lip.SetYLength(3.0)
    lip.SetZLength(4.0)
    lip.SetCenter(0.0, -17.5, -9.0)
    lip.Update()

    mon = vtkCubeSource()
    mon.SetXLength(76.0)
    mon.SetYLength(18.0)
    mon.SetZLength(22.0)
    mon.SetCenter(0.0, -7.0, -18.0)
    mon.Update()

    pin = vtkCylinderSource()
    pin.SetResolution(32)
    pin.SetRadius(2.0)
    pin.SetHeight(float(PIN_STICKOUT_MM))
    pin.Update()
    tf = vtkTransform()
    tf.Translate(0.0, 0.0, 0.5 * float(PIN_STICKOUT_MM))
    tf.RotateX(90.0)
    f_pin = vtkTransformPolyDataFilter()
    f_pin.SetInputData(pin.GetOutput())
    f_pin.SetTransform(tf)
    f_pin.Update()

    return rail.GetOutput(), lip.GetOutput(), mon.GetOutput(), f_pin.GetOutput()


def render_monitor_preview_4panel(brain_actors_spec, preview_path, footer_text):
    """正面・右側面（モニター＆レール装着状態）・3/4斜め・底面（円形ピン穴確認）の4面完成予想図PNGを出力"""
    def mk_actor(poly, color, spec=0.16):
        m = vtkPolyDataMapper()
        m.SetInputData(poly)
        m.ScalarVisibilityOff()
        a = vtkActor()
        a.SetMapper(m)
        p = a.GetProperty()
        p.SetColor(*color)
        p.SetAmbient(0.20)
        p.SetDiffuse(0.76)
        p.SetSpecular(spec)
        p.SetSpecularPower(20.0)
        p.SetInterpolationToPhong()
        return a

    brain_actors = [mk_actor(poly, col, 0.14) for poly, col in brain_actors_spec]
    rail_p, lip_p, mon_p, pin_p = build_preview_rail_and_pin()
    mount_actors = [
        mk_actor(rail_p, PREVIEW_RAIL_COLOR, 0.22),
        mk_actor(lip_p, PREVIEW_RAIL_COLOR, 0.22),
        mk_actor(pin_p, PREVIEW_RAIL_COLOR, 0.22),
        mk_actor(mon_p, PREVIEW_MON_COLOR, 0.12),
    ]

    all_brain_polys = [p for p, _ in brain_actors_spec]
    center_b, bmin_b, bmax_b = compute_combined_bounds(all_brain_polys)
    center_all = np.array([center_b[0], center_b[1], 0.5 * (bmax_b[2] - 12.0)], dtype=np.float64)
    max_r = max(24.0, float(0.5 * np.linalg.norm(bmax_b - np.minimum(bmin_b, [-30, -20, -14]))))
    scene_size = max(2.0 * max_r, 1.0)

    panel_sz = int(PREVIEW_PANEL_SIZE)
    renderer = vtkRenderer()
    renderer.AutomaticLightCreationOff()
    for a in brain_actors + mount_actors:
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
        ssao.SetRadius(0.06 * scene_size)
        ssao.SetBias(0.002 * scene_size)
        ssao.SetKernelSize(32)
        ssao.BlurOn()
        ssao.SetDelegatePass(bp)
        renderer.SetPass(ssao)
        ssao_active = True
    except Exception:
        pass

    fov_deg = 30.0
    dist_base = (max_r / math.sin(math.radians(fov_deg * 0.5))) * 1.12
    cam = renderer.GetActiveCamera()
    cam.SetViewAngle(fov_deg)
    cam.SetClippingRange(2.0, dist_base + max_r * 4.0)

    w2i = vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()

    specs = [
        ("Front View (On Monitor Rail)",   0.0,   6.0, True,  1.02, center_all, (0, 0, 1)),
        ("Right Lateral (Balance Check)", -90.0,  6.0, True,  1.08, center_all, (0, 0, 1)),
        ("3/4 Desk Perspective",          -32.0, 16.0, True,  1.05, center_all, (0, 0, 1)),
        ("Bottom View (Pin Socket Check)",  0.0, -88.0, False, 0.85, center_b,  (0, 1, 0)),
    ]
    panels = []
    try:
        for idx, (lbl, az_d, el_d, show_m, dm, foc, vup) in enumerate(specs):
            for a in mount_actors:
                a.SetVisibility(1 if show_m else 0)
            dist = dist_base * dm
            az, el = math.radians(az_d), math.radians(el_d)
            rh = dist * math.cos(el)
            cam.SetFocalPoint(float(foc[0]), float(foc[1]), float(foc[2]))
            cam.SetViewUp(*vup)
            cam.SetPosition(
                float(foc[0] + rh * math.sin(az)),
                float(foc[1] - rh * math.cos(az)),
                float(foc[2] + dist * math.sin(el)),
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
            fnt = load_font(15, bold=True)
            bb = drw.textbbox((0, 0), lbl, font=fnt)
            drw.rounded_rectangle([10, 10, 22 + (bb[2] - bb[0]), 18 + (bb[3] - bb[1])], radius=5, fill=(255, 255, 255, 225))
            drw.text((16, 13), lbl, fill=(38, 44, 54, 255), font=fnt)
            panels.append(np.asarray(pil, dtype=np.uint8))
    finally:
        rw.Finalize()

    div = 3
    footer_h = 44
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
    f_foot = load_font(14, bold=True)
    bb = drw.textbbox((0, 0), footer_text, font=f_foot)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    drw.text(((out_w - tw) // 2, panel_sz * 2 + div + (footer_h - th) // 2 - 1), footer_text, fill=(35, 42, 52), font=f_foot)
    pil_all.save(preview_path)


def _log_stl_info(fname, poly, save_dir):
    b = poly.GetBounds()
    sx, sy, sz = b[1] - b[0], b[3] - b[2], b[5] - b[4]
    defects = count_mesh_defects(poly)
    mb = os.path.getsize(os.path.join(save_dir, fname)) / (1024 * 1024)
    print(
        f"    -> {fname} ({mb:.2f} MB, faces={poly.GetNumberOfCells():,}, "
        f"defects={defects}, size={sx:.1f}x{sy:.1f}x{sz:.1f}mm)"
    )


def generate_monitor_brain(
    case_dir,
    scale_pct=DEFAULT_SCALE_PCT,
    mode="whole",
    out_dir=None,
):
    valid_modes = ("whole", "coronal_2color", "sagittal_2color", "scp_oblique_2color")
    if mode not in valid_modes:
        raise ValueError(f"不明なモードです: {mode} ({', '.join(valid_modes)})")

    scale = float(scale_pct) / 100.0 if float(scale_pct) > 2.0 else float(scale_pct)
    if not (0.20 <= scale <= 0.50):
        raise ValueError(f"縮尺は 20%〜50% の範囲で指定してください: {scale_pct}")
    scale_tag = int(round(scale * 100.0))

    case_name = os.path.basename(os.path.normpath(case_dir))
    save_dir = out_dir or os.path.join(case_dir, "monitor_gallery")
    os.makedirs(save_dir, exist_ok=True)

    print("============================================================")
    print(f" モニター上ギャラリー用 脳モデル生成: {case_name}")
    print(f"   生成モード : {mode}")
    print(f"   縮尺       : {scale_tag}% (汎用レールピン φ4.0mm×露出{PIN_STICKOUT_MM:.0f}mm 対応)")
    print(f"   ピン穴仕様 : 円形 φ{PIN_BORE_DIA_MM:.2f}mm（360°回転可・45°円錐天井・サポート不要）")
    print("============================================================")

    # 1. 正中水平補正行列を算出
    if AUTO_LEVEL_HEAD:
        R_align, m0 = estimate_midline_alignment(case_dir)
    else:
        R_align, m0 = np.eye(3, dtype=np.float64), None

    ref_polys = load_whole_brain_polys(case_dir)
    c_box, _, _ = compute_combined_bounds(ref_polys)
    if m0 is not None:
        x_a, y_a, z_a = R_align[0], R_align[1], R_align[2]
        orig_align = float(np.dot(m0, x_a)) * x_a + float(np.dot(c_box, y_a)) * y_a + float(np.dot(c_box, z_a)) * z_a
    else:
        orig_align = c_box
    t_align = -(R_align @ orig_align)

    def xform_scale(poly):
        p1 = apply_linear_transform(poly, R_align, t_align)
        return apply_linear_transform(p1, np.eye(3) * scale, np.zeros(3))

    # 2. モード別メッシュ読込＆高解像度SDFグリッド構築
    sp = max(0.16, min(0.28, 0.18 * (scale / 0.30)))
    r_bore = 0.5 * float(PIN_BORE_DIA_MM)

    if mode == "whole":
        scaled_polys = [xform_scale(p) for p in ref_polys]
        _, bmin, bmax = compute_combined_bounds(scaled_polys)
        pad = 3.5
        ox, oy, oz = float(bmin[0] - pad), float(bmin[1] - pad), float(bmin[2] - pad)
        nx = int(math.ceil((bmax[0] - bmin[0] + 2 * pad) / sp)) + 1
        ny = int(math.ceil((bmax[1] - bmin[1] + 2 * pad) / sp)) + 1
        nz = int(math.ceil((bmax[2] - bmin[2] + 2 * pad) / sp)) + 1
        xs = ox + np.arange(nx, dtype=np.float32) * sp
        ys = oy + np.arange(ny, dtype=np.float32) * sp
        zs = oz + np.arange(nz, dtype=np.float32) * sp

        print(f"  [SDFボリューム] 構築中 ({nx}x{ny}x{nz}, {sp:.2f}mm)...")
        mask = rasterize_polys_to_grid(scaled_polys, (ox, oy, oz), sp, (nz, ny, nx))
        d_brain, d_closed = compute_sdfs(mask, sp, close_radius_mm=max(1.4, 4.5 * scale), smooth_factor=SURFACE_SMOOTH_VOX)

        px, py, z_shift, z_float, z_ent_raw, eng, roof, rw = find_optimal_pin_placement(
            mask, d_closed, xs, ys, zs, pin_stickout=PIN_STICKOUT_MM
        )
        z_tip_raw = float(PIN_STICKOUT_MM) + float(PIN_BORE_TOP_MARGIN_MM) - z_shift
        print(
            f"  [ピン穴配置] 軸=({px:+.1f}, {py:+.1f})mm | 浮き={z_float:.1f}mm | "
            f"差込深={eng:.1f}mm | 上部肉厚={roof:.1f}mm | 穴壁最小厚≈{rw:.1f}mm"
        )

        X = xs[None, None, :]
        Y = ys[None, :, None]
        Z = zs[:, None, None]
        d_bore = sdf_pin_socket_vertical(X, Y, Z, px, py, z_ent_raw, z_tip_raw, r_bore, PIN_BORE_CHAMFER_MM)

        d_reinf = np.where(
            d_bore >= -float(BORE_WALL_REINF_MM),
            np.maximum(d_brain, np.minimum(d_closed, float(BORE_WALL_REINF_MM))),
            d_brain,
        ).astype(np.float32)
        d_final = np.minimum(d_reinf, -d_bore)
        del mask, d_brain, d_closed, d_reinf, d_bore
        gc.collect()

        raw_poly = extract_watertight_part(d_final, (ox, oy, oz), sp, keep_largest=True)
        b_out = raw_poly.GetBounds()
        out_print = translate_poly(raw_poly, -px, -py, -b_out[4])
        fname = f"MonitorBrain_{case_name}_{scale_tag}pct.stl"
        write_stl(out_print, os.path.join(save_dir, fname))
        _log_stl_info(fname, out_print, save_dir)

        asm_poly = translate_poly(raw_poly, -px, -py, z_shift)
        if EXPORT_PREVIEW_PNG:
            prev_path = os.path.join(save_dir, f"MonitorBrain_{case_name}_{scale_tag}pct_preview.png")
            footer = f"Monitor Brain | {case_name} ({scale_tag}% Whole) | Bore Dia {PIN_BORE_DIA_MM:.2f}mm (360 deg) | Float {z_float:.1f}mm"
            render_monitor_preview_4panel([(asm_poly, PREVIEW_BRAIN_COLOR)], prev_path, footer)
            print(f"  [プレビュー出力] {os.path.basename(prev_path)}")

    else:
        # 2色カットモデル：厚肉ソリッド差分 (Whole_HollowVentricles \ WM) で灰白質破れ・白質露出を完全解消
        gm_raw, wm_raw, hollow_raw = load_cut_model_polys(case_dir)
        gm_s = xform_scale(gm_raw)
        wm_s = xform_scale(wm_raw)
        hollow_s = xform_scale(hollow_raw) if hollow_raw is not None else None

        # 大脳皮質外殻(lh_pial/rh_pial)があれば皮質保護領域の判定精度を最大化
        pial_polys = []
        for rel in ("lh_pial.stl", "rh_pial.stl"):
            pp = os.path.join(case_dir, rel)
            if os.path.exists(pp):
                pial_polys.append(xform_scale(read_stl(pp)))

        bound_polys = [gm_s, wm_s] + ([hollow_s] if hollow_s is not None else [])
        c_s, bmin, bmax = compute_combined_bounds(bound_polys)

        # 2色カットは高精細グリッド (30%で0.16mm) + 厳密離散ガウス平滑化で滑らかな皮質表面と精密な接合面を両立
        sp_cut = max(0.15, min(0.24, 0.16 * (scale / 0.30)))
        pad = 3.5
        ox, oy, oz = float(bmin[0] - pad), float(bmin[1] - pad), float(bmin[2] - pad)
        nx = int(math.ceil((bmax[0] - bmin[0] + 2 * pad) / sp_cut)) + 1
        ny = int(math.ceil((bmax[1] - bmin[1] + 2 * pad) / sp_cut)) + 1
        nz = int(math.ceil((bmax[2] - bmin[2] + 2 * pad) / sp_cut)) + 1
        xs = ox + np.arange(nx, dtype=np.float32) * sp_cut
        ys = oy + np.arange(ny, dtype=np.float32) * sp_cut
        zs = oz + np.arange(nz, dtype=np.float32) * sp_cut
        X = xs[None, None, :]
        Y = ys[None, :, None]
        Z = zs[:, None, None]

        print(f"  [SDFボリューム (2色カット・厚肉差分方式)] 構築中 ({nx}x{ny}x{nz}, {sp_cut:.2f}mm)...")
        mask_wm = rasterize_polys_to_grid([wm_s], (ox, oy, oz), sp_cut, (nz, ny, nx))
        mask_gm_raw = rasterize_polys_to_grid([gm_s], (ox, oy, oz), sp_cut, (nz, ny, nx))
        if hollow_s is not None:
            mask_hollow = rasterize_polys_to_grid([hollow_s], (ox, oy, oz), sp_cut, (nz, ny, nx))
            mask_whole = mask_hollow | mask_wm | mask_gm_raw
            del mask_hollow
        else:
            mask_whole = mask_wm | mask_gm_raw

        mask_pial = (
            rasterize_polys_to_grid(pial_polys, (ox, oy, oz), sp_cut, (nz, ny, nx))
            if pial_polys
            else np.zeros((nz, ny, nx), dtype=bool)
        )

        # カット平面 SDF（残す側 > 0）
        if mode == "coronal_2color":
            d_cut = (Y - float(c_s[1])).astype(np.float32)  # 後方側を残し、冠状断面を正面表示
            mode_tag = "coronal"
        elif mode == "scp_oblique_2color":
            ang = math.radians(18.0)
            d_cut = ((Y - float(c_s[1])) * math.cos(ang) + (Z - float(c_s[2])) * math.sin(ang)).astype(np.float32)
            mode_tag = "scp_oblique"
        else:  # sagittal_2color
            d_cut = (X - 0.0).astype(np.float32)  # 左半球を残し、正中矢状断面を表示
            mode_tag = "sagittal"

        # 1) 厚肉ソリッド(mask_whole, mask_wm)から直接SDF算出＋厳密離散ガウス平滑化（階段状ガタつき＆薄殻破れを同時根絶）
        d_whole, d_closed_whole = compute_sdfs(
            mask_whole, sp_cut, close_radius_mm=max(1.2, 4.0 * scale), smooth_factor=SURFACE_SMOOTH_VOX
        )
        d_wm_raw, _ = compute_sdfs(
            mask_wm, sp_cut, close_radius_mm=0.0, smooth_factor=max(1.15, SURFACE_SMOOTH_VOX - 0.10)
        )

        # 2) 外側皮質表面での最小灰白質厚保証（脳室壁・脳幹・脳梁は一切削らない）
        d_from_ext = compute_exterior_depth_sdf(mask_whole, sp_cut, seal_radius_mm=max(1.0, 3.5 * scale))
        near_gm = compute_near_mask(mask_gm_raw, sp_cut, radius_mm=1.2)
        cortical_zone = mask_pial | near_gm
        t_min_gm = max(float(MIN_CORTICAL_GM_MM), 2.0 * scale)

        d_wm_safe = np.where(cortical_zone, np.minimum(d_wm_raw, d_from_ext - t_min_gm), d_wm_raw).astype(np.float32)
        # 白質を全脳厚肉ソリッド内へ厳密拘束し、灰白質はその正確な補集合(隙間ゼロ・重複ゼロ・破れゼロ)とする
        d_wm_clean = np.minimum(d_wm_safe, d_whole)
        d_gm_clean = np.minimum(d_whole, -d_wm_clean)
        del mask_wm, mask_gm_raw, mask_pial, near_gm, cortical_zone, d_from_ext, d_wm_raw, d_wm_safe

        # 3) カット済み全脳領域で最適ピン穴位置を決定
        mask_union_cut = mask_whole & (d_cut >= 0.0)
        px, py, z_shift, z_float, z_ent_raw, eng, roof, rw = find_optimal_pin_placement(
            mask_union_cut, d_closed_whole, xs, ys, zs, pin_stickout=PIN_STICKOUT_MM
        )
        z_tip_raw = float(PIN_STICKOUT_MM) + float(PIN_BORE_TOP_MARGIN_MM) - z_shift
        print(
            f"  [ピン穴配置] 軸=({px:+.1f}, {py:+.1f})mm | 浮き={z_float:.1f}mm | "
            f"差込深={eng:.1f}mm | 上部肉厚={roof:.1f}mm | 最小皮質厚保護={t_min_gm:.2f}mm"
        )
        del mask_whole, mask_union_cut, d_closed_whole, d_whole

        # 4) カット＆ピン穴減算＋極小浮遊片の除去（視床・基底核・海馬などの内部灰白質は完全保持）
        d_bore = sdf_pin_socket_vertical(X, Y, Z, px, py, z_ent_raw, z_tip_raw, r_bore, PIN_BORE_CHAMFER_MM)
        d_gm_final = remove_small_sdf_islands(np.minimum(np.minimum(d_gm_clean, d_cut), -d_bore), sp_cut)
        d_wm_final = remove_small_sdf_islands(np.minimum(np.minimum(d_wm_clean, d_cut), -d_bore), sp_cut)
        del d_gm_clean, d_wm_clean, d_cut, d_bore
        gc.collect()

        gm_out_raw = extract_watertight_part(
            d_gm_final, (ox, oy, oz), sp_cut, keep_largest=False, decimate_reduction=0.55, max_error_mm=CUT_DECIMATE_ERROR_MM
        )
        wm_out_raw = extract_watertight_part(
            d_wm_final, (ox, oy, oz), sp_cut, keep_largest=False, decimate_reduction=0.55, max_error_mm=CUT_DECIMATE_ERROR_MM
        )
        del d_gm_final, d_wm_final
        gc.collect()

        # 2パーツの共通 Z_min で揃えて座標系を100%ロックしたまま書き出し
        _, bmin_both, _ = compute_combined_bounds([gm_out_raw, wm_out_raw])
        gm_print = translate_poly(gm_out_raw, -px, -py, -float(bmin_both[2]))
        wm_print = translate_poly(wm_out_raw, -px, -py, -float(bmin_both[2]))

        f_gm = f"MonitorBrain_{case_name}_{scale_tag}pct_{mode_tag}_GM.stl"
        f_wm = f"MonitorBrain_{case_name}_{scale_tag}pct_{mode_tag}_WM.stl"
        write_stl(gm_print, os.path.join(save_dir, f_gm))
        write_stl(wm_print, os.path.join(save_dir, f_wm))
        _log_stl_info(f_gm, gm_print, save_dir)
        _log_stl_info(f_wm, wm_print, save_dir)

        gm_asm = translate_poly(gm_out_raw, -px, -py, z_shift)
        wm_asm = translate_poly(wm_out_raw, -px, -py, z_shift)
        if EXPORT_PREVIEW_PNG:
            prev_path = os.path.join(save_dir, f"MonitorBrain_{case_name}_{scale_tag}pct_{mode_tag}_preview.png")
            footer = f"Monitor Brain | {case_name} ({scale_tag}% {mode_tag} 2-Color) | Bore Dia {PIN_BORE_DIA_MM:.2f}mm | Float {z_float:.1f}mm"
            render_monitor_preview_4panel([(gm_asm, PREVIEW_GM_COLOR), (wm_asm, PREVIEW_WM_COLOR)], prev_path, footer)
            print(f"  [プレビュー出力] {os.path.basename(prev_path)}")

    print(f"\n=== 生成完了: {save_dir} ===\n")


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
        raise RuntimeError("output/ 内に生成済みの症例フォルダがありません。先にメニュー [1] でSTLを生成してください。")

    print("============================================================")
    print(" モニター上ギャラリー用 脳モデル生成（汎用レール・φ4mm円形ピン対応）")
    print("============================================================")
    for idx, c in enumerate(cases, 1):
        print(f"   [{idx}] {c}")
    print("")
    c_raw = input("症例番号を入力 (Enterで [1]): ").strip() or "1"
    if not c_raw.isdigit() or not (1 <= int(c_raw) <= len(cases)):
        raise ValueError("無効な症例番号です。")
    target_case = cases[int(c_raw) - 1]

    print("")
    print(" 生成するモデルの種類を選んでください:")
    print("   [1] 全脳モデル（単色・最も統一感が出る推奨モデル）")
    print("   [2] 2色カット：冠状断（後側残し・海馬/側脳室/皮質を正面表示）")
    print("   [3] 2色カット：上小脳脚 斜め冠状断（18°傾斜・小脳/脳幹観察向け）")
    print("   [4] 2色カット：正中矢状断（左半球残し・脳梁/脳幹正中/小脳虫部）")
    m_raw = input(" 番号を入力 (Enterで [1]): ").strip() or "1"
    mode_map = {"1": "whole", "2": "coronal_2color", "3": "scp_oblique_2color", "4": "sagittal_2color"}
    mode = mode_map.get(m_raw, "whole")

    print("")
    s_raw = input(f"縮小率 [%] を入力 (Enterで推奨 {int(DEFAULT_SCALE_PCT)}% / 25〜40推奨): ").strip() or str(int(DEFAULT_SCALE_PCT))

    return {
        "case_dir": os.path.join(output_root, target_case),
        "mode": mode,
        "scale": float(s_raw.replace("%", "")),
    }


def main():
    parser = argparse.ArgumentParser(
        description="モニター上汎用レール（φ4mm円形ピン）に直挿しできる30%脳モデルSTLを自動生成"
    )
    parser.add_argument("--case_dir", default=None, help="症例のSTL出力ディレクトリ (例: output/case01)")
    parser.add_argument("--output_root", default="/stl_out", help="対話選択時のoutputルート")
    parser.add_argument("--interactive", action="store_true", help="対話メニューで設定を選択")
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE_PCT, help="縮小率 [%%] (推奨: 30)")
    parser.add_argument(
        "--mode",
        choices=["whole", "coronal_2color", "scp_oblique_2color", "sagittal_2color"],
        default="whole",
        help="生成モデル種別（デフォルト: whole）",
    )
    parser.add_argument("--out_dir", default=None, help="出力先フォルダ（省略時は <case_dir>/monitor_gallery）")
    args = parser.parse_args()

    if args.interactive or not args.case_dir:
        cfg = interactive_select(args.output_root)
        generate_monitor_brain(case_dir=cfg["case_dir"], scale_pct=cfg["scale"], mode=cfg["mode"])
        return

    generate_monitor_brain(case_dir=args.case_dir, scale_pct=args.scale, mode=args.mode, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
