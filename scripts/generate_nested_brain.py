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
# 【調整パラメータ】メロンパン入れ空洞仕様・クリアランス・造形設定
# ==============================================================================
AUTO_LEVEL_HEAD = True                   # True: lh_pial / rh_pial から左右傾き・首振りを自動水平補正
SDF_SPACING_MM = 0.45                    # 入れ子脳のSDF解像度 [mm]（0.45mmで脳溝を極めて鮮明に保持）
DECIMATE_ERROR_MM = 0.05                 # ポリゴン削減の絶対誤差上限 [mm]
CLEARANCE_MM = 2.5                       # 空洞内壁・ドーム天井との最小クリアランス [mm]（出し入れ余裕込み）
BOTTOM_CHAMFER_MM = 1.0                  # 底面外周の45°面取り [mm]（象の足防止・スムーズな出し入れ）
ENGRAVE_DEPTH_MM = 0.45                  # 底面凹み刻印の深さ [mm]

# generate_melonpan_case.py と完全一致する空洞プリセット定義
MELONPAN_PRESETS = {
    "standard": {
        "label": "標準メロンパン入れ用 (空洞 132×126×72 mm)",
        "cav_w": 132.0,
        "cav_d": 126.0,
        "cav_h": 72.0,
        "wall_h": 30.0,
        "corner_r": 48.0,
        "y_cut_offset": -12.0,           # 仏壇扉の切断面位置 (y_cut - y_cav)
    },
    "mini": {
        "label": "ミニメロンパン入れ用 (空洞 106×102×60 mm)",
        "cav_w": 106.0,
        "cav_d": 102.0,
        "cav_h": 60.0,
        "wall_h": 25.0,
        "corner_r": 38.0,
        "y_cut_offset": -12.0,
    },
}

# プレビュー設定
EXPORT_PREVIEW_PNG = True
PREVIEW_PANEL_SIZE = 460
PREVIEW_BG_COLOR = (1.0, 1.0, 1.0)
PREVIEW_BRAIN_COLOR = (0.76, 0.78, 0.80)   # 入れ子脳（ライトグレー）
PREVIEW_CAVITY_COLOR = (0.83, 0.72, 0.44)  # 空洞ドーム（半透明ゴールド）
PREVIEW_FLOOR_COLOR = (0.28, 0.31, 0.36)   # 空洞棚床（チャコール）
# ==============================================================================


def normalize_vec(v):
    arr = np.asarray(v, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        raise ValueError(f"ゼロベクトルは指定できません: {v}")
    return arr / norm


def rot_z_mat(deg):
    r = math.radians(float(deg))
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def parse_percent_scale(val, lo=0.30, hi=2.00):
    v = float(str(val).strip().replace("%", ""))
    if v > 3.0:
        v = v / 100.0
    if not (lo <= v <= hi):
        raise ValueError(f"倍率は {int(lo*100)}%〜{int(hi*100)}% の範囲で指定してください: {val}")
    return v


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


def compute_combined_bounds(polys):
    mins = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    maxs = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    for p in polys:
        b = p.GetBounds()
        mins = np.minimum(mins, [b[0], b[2], b[4]])
        maxs = np.maximum(maxs, [b[1], b[3], b[5]])
    return 0.5 * (mins + maxs), mins, maxs


def load_brain_components(case_dir):
    """
    大脳(lh/rh_pial)と全パーツを読み込む。
    大脳のみのリストも返すことで、脳幹長の撮像差に左右されない最適な底面カット位置を算出できる。
    """
    cer_rel = ["lh_pial.stl", "rh_pial.stl"]
    extra_rel = ["AutoBrain_ALL_Combined.stl", os.path.join("parts", "AutoBrain_CorpusCallosum.stl")]

    cer_polys = [read_stl(os.path.join(case_dir, r)) for r in cer_rel if os.path.exists(os.path.join(case_dir, r))]
    extra_polys = [read_stl(os.path.join(case_dir, r)) for r in extra_rel if os.path.exists(os.path.join(case_dir, r))]

    all_polys = cer_polys + extra_polys
    if all_polys:
        return all_polys, cer_polys

    whole_path = os.path.join(case_dir, "WholeBrain_Combined.stl")
    if os.path.exists(whole_path):
        w = read_stl(whole_path)
        return [w], []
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


def rasterize_polys_to_grid(polys, origin_xyz, spacing, shape_zyx):
    """複数の閉曲面vtkPolyDataを規則直交グリッド (nz, ny, nx) へ個別にラスタライズして論理和統合"""
    nz, ny, nx = shape_zyx
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    sp = float(spacing)
    mask = np.zeros((nz, ny, nx), dtype=bool)

    white_img = vtkImageData()
    white_img.SetSpacing(sp, sp, sp)
    white_img.SetOrigin(ox, oy, oz)
    white_img.SetExtent(0, nx - 1, 0, ny - 1, 0, nz - 1)
    white_img.AllocateScalars(VTK_UNSIGNED_CHAR, 1)
    numpy_support.vtk_to_numpy(white_img.GetPointData().GetScalars())[:] = 1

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


def compute_cavity_wall_ceil_sdf(X, Y, Z, cav_w, cav_d, cav_h, wall_h, corner_r):
    """
    generate_melonpan_case.py の sdf_melonpan_cavity と完全一致する壁面・ドーム天井までの符号付き距離（内部>0）。
    床面(Z=0)は設置面のため分離して評価する。
    """
    hx, hy = 0.5 * cav_w, 0.5 * cav_d
    cr = min(corner_r, hx - 2.0, hy - 2.0)
    qx = np.abs(X) - (hx - cr)
    qy = np.abs(Y) - (hy - cr)
    d_xy = cr - (np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0))

    dome_h = max(10.0, cav_h - wall_h)
    u = np.clip(np.maximum(0.0, Z - wall_h) / dome_h, 0.0, 1.0)
    max_shrink = max(10.0, min(hx, hy) - 18.0)
    shrink = max_shrink * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - u * u)))
    d_side = (d_xy - shrink) * 0.85
    d_ceil = cav_h - Z
    return np.minimum(d_side, d_ceil)


def cavity_wall_ceil_min_clearance(pts, cav_spec):
    d = compute_cavity_wall_ceil_sdf(
        pts[:, 0], pts[:, 1], pts[:, 2],
        cav_spec["cav_w"], cav_spec["cav_d"], cav_spec["cav_h"],
        cav_spec["wall_h"], cav_spec["corner_r"],
    )
    return float(d.min())


def optimize_crop_and_scale_from_mask(xs, ys, zs, whole_zyx, z_cer_min, z_cer_max, cav_spec, clearance, crop_frac_override=None):
    """
    各症例の3D脳形状に対して、
      ① 空洞の壁・45°ドーム天井すべてに対し最小クリアランス(clearance)を厳守しつつ
      ② 入れ子脳の実体積を最大化し
      ③ 前頭葉底面〜側頭葉〜後方が広くフラット接地する（サポート不要・転倒ゼロ）
    最適な (z_crop, scale, dx, dy) を自動算出する。
    """
    sp = float(xs[1] - xs[0])
    h_cer = max(10.0, float(z_cer_max - z_cer_min))

    # 6近傍境界ボクセルを抽出して超高速・厳密にクリアランス判定
    padded = np.pad(whole_zyx, 1, mode="constant", constant_values=False)
    interior = (
        padded[2:, 1:-1, 1:-1] & padded[:-2, 1:-1, 1:-1]
        & padded[1:-1, 2:, 1:-1] & padded[1:-1, :-2, 1:-1]
        & padded[1:-1, 1:-1, 2:] & padded[1:-1, 1:-1, :-2]
    )
    surf_idx = np.argwhere(whole_zyx & (~interior))
    if len(surf_idx) < 50:
        raise RuntimeError("脳モデルの有効ボクセル数が不足しています。")
    surf_pts = np.column_stack([xs[surf_idx[:, 2]], ys[surf_idx[:, 1]], zs[surf_idx[:, 0]]]).astype(np.float64)

    if crop_frac_override is not None:
        frac_candidates = [float(crop_frac_override)]
    else:
        frac_candidates = np.linspace(0.08, 0.28, 13)

    best = None
    for frac in frac_candidates:
        z_crop_target = z_cer_min + h_cer * float(frac)
        iz_cut = int(np.argmin(np.abs(zs - z_crop_target)))
        z_crop = float(zs[iz_cut])

        kept = surf_pts[surf_pts[:, 2] >= z_crop].copy()
        if len(kept) < 50:
            continue
        kept[:, 2] -= z_crop

        # わずかなX中心ズレを補正（非対称・術後脳でも空洞中央へベストフィット）
        x_mid = 0.5 * (float(kept[:, 0].min()) + float(kept[:, 0].max()))
        kept_cx = kept.copy()
        kept_cx[:, 0] -= x_mid

        vol_raw = float(np.sum(whole_zyx[iz_cut:, :, :])) * (sp ** 3)
        base_slice = whole_zyx[iz_cut, :, :]
        proj_xy = np.any(whole_zyx[iz_cut:, :, :], axis=0)
        base_ratio = float(np.sum(base_slice)) / max(float(np.sum(proj_xy)), 1.0)

        by_idx = np.where(np.any(base_slice, axis=1))[0]
        py_idx = np.where(np.any(proj_xy, axis=1))[0]
        y_ground_ratio = (
            float(ys[by_idx[-1]] - ys[by_idx[0]]) / max(float(ys[py_idx[-1]] - ys[py_idx[0]]), 1.0)
            if (len(by_idx) >= 2 and len(py_idx) >= 2)
            else 0.0
        )

        # Y中心をまず揃えてから近傍を探索し、二分探索で最大許容スケールを厳密決定
        y_mid = 0.5 * (float(kept_cx[:, 1].min()) + float(kept_cx[:, 1].max()))
        kept_cxy = kept_cx.copy()
        kept_cxy[:, 1] -= y_mid

        best_s, best_dy_rel = 0.0, 0.0
        for dy_rel in np.linspace(-8.0, 8.0, 9):
            lo, hi = 0.15, 1.30
            for _ in range(15):
                mid = 0.5 * (lo + hi)
                p = kept_cxy * mid
                p[:, 1] += dy_rel
                if cavity_wall_ceil_min_clearance(p, cav_spec) >= float(clearance):
                    lo = mid
                else:
                    hi = mid
            if lo > best_s:
                best_s, best_dy_rel = lo, float(dy_rel)

        vol_in_ml = vol_raw * (best_s ** 3) / 1000.0
        ground_bonus = 1.0 + 0.18 * min(1.0, base_ratio / 0.55) + 0.18 * min(1.0, y_ground_ratio / 0.72)
        score = vol_in_ml * ground_bonus

        cand = {
            "score": score,
            "z_crop": z_crop,
            "crop_frac": float(frac),
            "scale": float(best_s),
            "x_mid_raw": float(x_mid),
            "y_mid_raw": float(y_mid),
            "dy_cav": float(best_dy_rel),
            "vol_ml": float(vol_in_ml),
            "base_ratio": float(base_ratio),
            "y_ground_ratio": float(y_ground_ratio),
        }
        if best is None or cand["score"] > best["score"]:
            best = cand

    if best is None or best["scale"] <= 0.16:
        raise RuntimeError("空洞に収まる最適な配置・スケールを算出できませんでした。")
    return best


def compute_nested_brain_sdf(brain_mask_zyx, spacing, style="detailed"):
    """
    SimpleITKユークリッド距離変換で入れ子脳のSDF(内部>0)を算出。
    - detailed (推奨): 脳溝・脳回をほぼ無劣化で鮮明保持（0.25mm級の微細ノイズ除去のみ）
    - smooth         : 狭い脳溝を1.6mm閉包＋0.8mm平滑化してマイルドなパン調の質感に簡略化
    """
    sp = float(spacing)
    bin_img = sitk.GetImageFromArray(brain_mask_zyx.astype(np.uint8))
    bin_img.SetSpacing((sp, sp, sp))

    dist_img = sitk.SignedMaurerDistanceMap(
        bin_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True
    )

    if style == "smooth":
        close_r = 1.6
        dil_img = sitk.Cast(dist_img >= -close_r, sitk.sitkUInt8)
        dist_dil = sitk.SignedMaurerDistanceMap(
            dil_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True
        )
        # 元距離と閉包距離をブレンドして脳溝を適度に浅く・滑らかに
        d_raw = sitk.GetArrayFromImage(dist_img).astype(np.float32)
        d_cl = (sitk.GetArrayFromImage(dist_dil) - close_r).astype(np.float32)
        d_blend = 0.45 * d_raw + 0.55 * d_cl
        blend_img = sitk.GetImageFromArray(d_blend)
        blend_img.SetSpacing((sp, sp, sp))
        d_out = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(blend_img, 0.75)).astype(np.float32)
        del dil_img, dist_dil, blend_img
    else:
        sigma = max(0.22, sp * 0.55)
        d_out = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(dist_img, sigma)).astype(np.float32)

    del bin_img, dist_img
    return d_out


def render_bottom_label_mask(lines, width_px, height_px):
    ttf_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    font_path = os.path.join(ttf_dir, "DejaVuSans-Bold.ttf")
    tmp = ImageDraw.Draw(Image.new("L", (1, 1), 0))
    avail_w = int(width_px * 0.88)
    avail_h = int(height_px * 0.80)
    n_lines = len(lines)
    gap = max(2, int(height_px * 0.08)) if n_lines > 1 else 0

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
    return np.asarray(pil, dtype=np.uint8) > 120


def apply_safe_bottom_engraving(d_final, d_brain, xs, ys, zs, label_lines):
    """
    底面(Z=0〜1.2mm)の充実した実体領域（脳溝・裂け目を避けた安全位置）を2D水平距離から自動探索し、
    刻印ボックス全域が底面内周から2.5mm以上内側に収まる場合のみ深さ ENGRAVE_DEPTH_MM の凹み刻印を彫る。
    """
    sp = float(xs[1] - xs[0])
    iz_lo = int(np.argmin(np.abs(zs - 0.35)))
    iz_hi = int(np.argmin(np.abs(zs - (float(ENGRAVE_DEPTH_MM) + 0.85))))
    # 刻印底〜屋根まで確実に実体が存在する2Dマスク (ny, nx)
    base_solid = (d_brain[iz_lo, :, :] >= 0.6) & (d_brain[iz_hi, :, :] >= 0.8)
    if not np.any(base_solid):
        return False

    # 2D浸食(約2.5mm安全マージン)を高速スライス演算で適用（pure NumPy・外部依存なし）
    margin_px = max(2, int(round(2.5 / sp)))
    safe_2d = base_solid.copy()
    for _ in range(margin_px):
        p = np.pad(safe_2d, 1, mode="constant", constant_values=False)
        safe_2d = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    if not np.any(safe_2d):
        return False

    iy_on, ix_on = np.where(safe_2d)
    foot_w = float(xs[ix_on.max()] - xs[ix_on.min()])
    foot_d = float(ys[iy_on.max()] - ys[iy_on.min()])
    hw_target = min(22.0, foot_w * 0.32)
    hh_target = min(7.5, foot_d * 0.14)
    if hw_target < 12.0 or hh_target < 4.5:
        return False

    y_lo_s = float(ys[iy_on.min()]) + hh_target
    y_hi_s = float(ys[iy_on.max()]) - hh_target
    if y_lo_s > y_hi_s:
        return False

    best_cy = None
    best_cov = 0.0
    ix0 = int(np.searchsorted(xs, -hw_target))
    ix1 = int(np.searchsorted(xs, hw_target))
    if ix1 <= ix0 + 20:
        return False

    for cy_cand in np.linspace(y_lo_s, y_hi_s, 25):
        iy0 = int(np.searchsorted(ys, cy_cand - hh_target))
        iy1 = int(np.searchsorted(ys, cy_cand + hh_target))
        if iy1 <= iy0 + 10:
            continue
        cov = float(np.mean(safe_2d[iy0:iy1, ix0:ix1]))
        # 中央寄り(cy≈0)をわずかに優遇
        score = cov - 0.0005 * abs(cy_cand)
        if cov >= 0.98 and (best_cy is None or score > best_cov):
            best_cov = score
            best_cy = float(cy_cand)

    if best_cy is None:
        return False

    iy0 = int(np.searchsorted(ys, best_cy - hh_target))
    iy1 = int(np.searchsorted(ys, best_cy + hh_target))
    iz_cut = zs <= (float(ENGRAVE_DEPTH_MM) + 0.35)
    if not np.any(iz_cut):
        return False

    mask_2d = render_bottom_label_mask(label_lines, ix1 - ix0, iy1 - iy0)
    if not np.any(mask_2d):
        return False

    sub_z = zs[iz_cut]
    d_eng = np.where(mask_2d[None, :, :], float(ENGRAVE_DEPTH_MM) - sub_z[:, None, None], -5.0).astype(np.float32)
    d_final[iz_cut, iy0:iy1, ix0:ix1] = np.minimum(d_final[iz_cut, iy0:iy1, ix0:ix1], -d_eng)
    return True


def extract_watertight_part(
    sdf_zyx,
    origin_xyz,
    spacing,
    keep_largest=True,
    decimate_reduction=0.68,
    max_error_mm=DECIMATE_ERROR_MM,
):
    """SDFボリューム(nz, ny, nx)から水密(defects=0)・外向き法線統一のSTLメッシュを抽出"""
    s = np.ascontiguousarray(sdf_zyx, dtype=np.float32).copy()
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

    if decimate_reduction > 0.0 and poly.GetNumberOfCells() > 35_000:
        n0 = poly.GetNumberOfCells()
        target_faces = max(35_000, int(round(n0 * (1.0 - min(float(decimate_reduction), 0.85)))))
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


def build_cavity_preview_meshes(cav_spec):
    """プレビュー用に空洞ドーム（半透明表示）と棚床プレートのメッシュを抽出"""
    sp = 1.5
    hx = cav_spec["cav_w"] * 0.5 + 4.0
    hy = cav_spec["cav_d"] * 0.5 + 4.0
    xs = np.arange(-hx, hx + sp * 0.5, sp, dtype=np.float32)
    ys = np.arange(-hy, hy + sp * 0.5, sp, dtype=np.float32)
    zs = np.arange(-2.0 + sp * 0.5, cav_spec["cav_h"] + 4.0, sp, dtype=np.float32)
    X, Y, Z = xs[None, None, :], ys[None, :, None], zs[:, None, None]

    d_wc = compute_cavity_wall_ceil_sdf(
        X, Y, Z, cav_spec["cav_w"], cav_spec["cav_d"], cav_spec["cav_h"],
        cav_spec["wall_h"], cav_spec["corner_r"],
    )
    d_cav = np.minimum(d_wc, Z).astype(np.float32)
    cav_poly = extract_watertight_part(
        d_cav, (float(xs[0]), float(ys[0]), float(zs[0])), sp,
        keep_largest=True, decimate_reduction=0.40, max_error_mm=0.15,
    )

    # 背面本体側の棚床プレート（Y >= y_cut_offset, Z in [-3.5, 0]）
    zs_f = np.arange(-5.0 + sp * 0.5, 2.0, sp, dtype=np.float32)
    Zf = zs_f[:, None, None]
    d_wc_f = compute_cavity_wall_ceil_sdf(
        X, Y, np.zeros_like(Zf), cav_spec["cav_w"] + 4.0, cav_spec["cav_d"] + 4.0,
        cav_spec["cav_h"], cav_spec["wall_h"], cav_spec["corner_r"],
    )
    d_floor = np.minimum(d_wc_f, np.minimum(Zf + 3.2, -Zf)).astype(np.float32)
    floor_poly = extract_watertight_part(
        d_floor, (float(xs[0]), float(ys[0]), float(zs_f[0])), sp,
        keep_largest=True, decimate_reduction=0.40, max_error_mm=0.15,
    )
    return cav_poly, floor_poly


def load_font(size, bold=False):
    ttf_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = os.path.join(ttf_dir, name)
    return ImageFont.truetype(path, int(size)) if os.path.exists(path) else ImageFont.load_default()


def render_nested_preview_4panel(brain_poly, cav_spec, preview_path, footer_text):
    """
    入れ子脳の4面確認プレビューPNG:
      [左上] 入れ子脳単体 (3/4正面)
      [右上] 空洞ドーム内フィット確認 (3/4半透明ドーム＋棚床)
      [左下] 側面クリアランス確認 (右側面・半透明ドーム)
      [右下] 底面フラット接地＆刻印確認 (下から見上げ)
    """
    cav_poly, floor_poly = build_cavity_preview_meshes(cav_spec)

    def mk_actor(poly, color, opacity=1.0, spec=0.14, cull_back=False):
        m = vtkPolyDataMapper()
        m.SetInputData(poly)
        m.ScalarVisibilityOff()
        a = vtkActor()
        a.SetMapper(m)
        p = a.GetProperty()
        p.SetColor(*color)
        p.SetOpacity(float(opacity))
        p.SetAmbient(0.18)
        p.SetDiffuse(0.78)
        p.SetSpecular(spec)
        p.SetSpecularPower(20.0)
        p.SetInterpolationToPhong()
        if cull_back:
            p.BackfaceCullingOn()
        return a

    a_brain = mk_actor(brain_poly, PREVIEW_BRAIN_COLOR, opacity=1.0, spec=0.12, cull_back=True)
    a_cav = mk_actor(cav_poly, PREVIEW_CAVITY_COLOR, opacity=0.24, spec=0.25, cull_back=True)
    a_floor = mk_actor(floor_poly, PREVIEW_FLOOR_COLOR, opacity=0.88, spec=0.10, cull_back=True)

    center, bmin, bmax = compute_combined_bounds([cav_poly, floor_poly])
    max_r = float(0.5 * np.linalg.norm(bmax - bmin))
    scene_size = max(2.0 * max_r, 1.0)

    panel_sz = int(PREVIEW_PANEL_SIZE)
    renderer = vtkRenderer()
    renderer.AutomaticLightCreationOff()
    renderer.AddActor(a_brain)
    renderer.AddActor(a_floor)
    renderer.AddActor(a_cav)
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

    fov_deg = 30.0
    dist_base = (max_r / math.sin(math.radians(fov_deg * 0.5))) * 1.12
    cam = renderer.GetActiveCamera()
    cam.SetViewAngle(fov_deg)
    cam.SetFocalPoint(float(center[0]), float(center[1]), float(center[2]))
    cam.SetClippingRange(max(2.0, dist_base * 0.15), dist_base + max_r * 3.0)

    w2i = vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()

    # (ラベル, az_deg, el_deg, show_cav, dist_mult, view_up)
    specs = [
        ("Nested Brain (3/4 Front)", -34.0, 22.0, False, 0.94, (0.0, 0.0, 1.0)),
        ("Fit Inside Cavity (3/4 View)", -34.0, 20.0, True, 1.04, (0.0, 0.0, 1.0)),
        ("Side Clearance Check (Lateral)", -90.0, 4.0, True, 1.02, (0.0, 0.0, 1.0)),
        ("Flat Bottom Face (Support-Free)", 0.0, -72.0, False, 0.96, (0.0, -1.0, 0.0)),
    ]

    panels = []
    try:
        for lbl, az_d, el_d, show_cav, dm, vup in specs:
            a_cav.SetVisibility(1 if show_cav else 0)
            a_floor.SetVisibility(1 if show_cav else 0)
            # 単体パネルではSSAOを有効化して脳溝の陰影をくっきり表示
            if not show_cav:
                try:
                    bp = vtkRenderStepsPass()
                    ssao = vtkSSAOPass()
                    ssao.SetRadius(0.05 * scene_size)
                    ssao.SetBias(0.002 * scene_size)
                    ssao.SetKernelSize(32)
                    ssao.BlurOn()
                    ssao.SetDelegatePass(bp)
                    renderer.SetPass(ssao)
                except Exception:
                    renderer.SetPass(None)
            else:
                renderer.SetPass(None)

            dist = dist_base * dm
            az, el = math.radians(az_d), math.radians(el_d)
            rh = dist * math.cos(el)
            cam.SetPosition(
                float(center[0] + rh * math.sin(az)),
                float(center[1] - rh * math.cos(az)),
                float(center[2] + dist * math.sin(el)),
            )
            cam.SetViewUp(*vup)

            rw.Render()
            w2i.Modified()
            w2i.Update()
            vi = w2i.GetOutput()
            w, h, _ = vi.GetDimensions()
            sc = vi.GetPointData().GetScalars()
            nc = sc.GetNumberOfComponents()
            fr = np.ascontiguousarray(numpy_support.vtk_to_numpy(sc).reshape(h, w, nc)[:, :, :3][::-1, :, :], dtype=np.uint8)
            if not show_cav and float(fr.std()) < 1.0:
                renderer.SetPass(None)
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


def generate_nested_brain(
    case_dir,
    preset_key="standard",
    case_print_scale_arg="100",
    style="detailed",
    clearance_mm=CLEARANCE_MM,
    crop_frac_override=None,
    yaw_deg=0.0,
    engrave_bottom=True,
    out_dir=None,
):
    if preset_key not in MELONPAN_PRESETS:
        raise ValueError(f"不明なプリセットです: {preset_key}")
    base_preset = MELONPAN_PRESETS[preset_key]
    case_print_scale = parse_percent_scale(case_print_scale_arg, lo=0.30, hi=2.00)

    # メロンパン入れ本体のスライサー印刷倍率を空洞寸法へ厳密反映（通常100%）
    cav_spec = {
        "cav_w": base_preset["cav_w"] * case_print_scale,
        "cav_d": base_preset["cav_d"] * case_print_scale,
        "cav_h": base_preset["cav_h"] * case_print_scale,
        "wall_h": base_preset["wall_h"] * case_print_scale,
        "corner_r": base_preset["corner_r"] * case_print_scale,
        "y_cut_offset": base_preset["y_cut_offset"] * case_print_scale,
    }

    case_name = os.path.basename(os.path.normpath(case_dir))
    save_dir = out_dir or os.path.join(case_dir, "melonpan_case")
    os.makedirs(save_dir, exist_ok=True)

    print("============================================================")
    print(f" マトリョーシカ入れ子脳（メロンパン入れ内部専用）生成開始: {case_name}")
    print(f"   対象空洞         : {base_preset['label']}")
    print(
        f"   有効空洞内寸     : 幅{cav_spec['cav_w']:.1f} x 奥行{cav_spec['cav_d']:.1f} x 高{cav_spec['cav_h']:.1f} mm "
        f"(ケース印刷倍率 {case_print_scale*100:.0f}%)"
    )
    print(f"   脳溝スタイル     : {'詳細保持 (detailed・推奨)' if style == 'detailed' else 'マイルド簡略化 (smooth)'}")
    print(f"   目標クリアランス : {clearance_mm:.1f} mm (全壁面・ドーム天井)")
    print("============================================================")

    # 1. 脳メッシュ読込 ＆ 正中水平補正 (+任意の向き回転)
    all_raw, cer_raw = load_brain_components(case_dir)
    if AUTO_LEVEL_HEAD:
        R_align, m0 = estimate_midline_alignment(case_dir)
    else:
        R_align, m0 = np.eye(3, dtype=np.float64), None

    c_box, _, _ = compute_combined_bounds(all_raw)
    if m0 is not None:
        x_a, y_a, z_a = R_align[0], R_align[1], R_align[2]
        orig_align = float(np.dot(m0, x_a)) * x_a + float(np.dot(c_box, y_a)) * y_a + float(np.dot(c_box, z_a)) * z_a
    else:
        orig_align = c_box

    R_pose = rot_z_mat(yaw_deg) @ R_align
    t_pose = -(R_pose @ orig_align)

    leveled_all = [apply_linear_transform(p, R_pose, t_pose) for p in all_raw]
    leveled_cer = [apply_linear_transform(p, R_pose, t_pose) for p in cer_raw]

    _, bmin_all, bmax_all = compute_combined_bounds(leveled_all)
    if leveled_cer:
        _, bmin_cer, bmax_cer = compute_combined_bounds(leveled_cer)
        z_cer_min, z_cer_max = float(bmin_cer[2]), float(bmax_cer[2])
    else:
        h_tot = float(bmax_all[2] - bmin_all[2])
        z_cer_min = float(bmin_all[2] + 0.16 * h_tot)
        z_cer_max = float(bmax_all[2])

    # 2. 1.5mm粗グリッドで症例固有の最適 (z_crop, scale, dx, dy) を探索
    sp_c = 1.5
    pad_c = 6.0
    ox_c, oy_c, oz_c = float(bmin_all[0] - pad_c), float(bmin_all[1] - pad_c), float(bmin_all[2] - pad_c)
    nx_c = int(math.ceil((bmax_all[0] - bmin_all[0] + 2 * pad_c) / sp_c)) + 1
    ny_c = int(math.ceil((bmax_all[1] - bmin_all[1] + 2 * pad_c) / sp_c)) + 1
    nz_c = int(math.ceil((bmax_all[2] - bmin_all[2] + 2 * pad_c) / sp_c)) + 1
    xs_c = ox_c + np.arange(nx_c, dtype=np.float32) * sp_c
    ys_c = oy_c + np.arange(ny_c, dtype=np.float32) * sp_c
    zs_c = oz_c + np.arange(nz_c, dtype=np.float32) * sp_c

    print("  [1/3] 最適カット面・最適フィット縮尺を自動計算中...")
    coarse_mask = rasterize_polys_to_grid(leveled_all, (ox_c, oy_c, oz_c), sp_c, (nz_c, ny_c, nx_c))
    opt = optimize_crop_and_scale_from_mask(
        xs_c, ys_c, zs_c, coarse_mask, z_cer_min, z_cer_max, cav_spec,
        clearance=float(clearance_mm) + 0.25,  # 最終高精細抽出時の0.25mm余裕を先取り
        crop_frac_override=crop_frac_override,
    )
    del coarse_mask
    gc.collect()

    s_opt = opt["scale"]
    z_crop = opt["z_crop"]
    print(
        f"    -> 最適フィット縮尺: {s_opt * 100:.1f}% | 底面カット位置: 大脳下端から+{opt['crop_frac']*100:.1f}% "
        f"| 底面接地率={opt['base_ratio']*100:.0f}% (前後接地={opt['y_ground_ratio']*100:.0f}%)"
    )

    # 3. 最適変換を適用した脳を0.45mm高精細SDFで生成（Z=0が厳密に格子面の中間に来るよう+0.5*spオフセット）
    M_fit = np.eye(3) * s_opt
    t_fit = np.array([-opt["x_mid_raw"] * s_opt, -opt["y_mid_raw"] * s_opt + opt["dy_cav"], -z_crop * s_opt], dtype=np.float64)
    fitted_polys = [apply_linear_transform(p, M_fit, t_fit) for p in leveled_all]
    _, fmin, fmax = compute_combined_bounds(fitted_polys)

    sp = float(SDF_SPACING_MM)
    pad_xy = 4.0
    ox = float(fmin[0] - pad_xy)
    oy = float(fmin[1] - pad_xy)
    # 底面Z=0の直下2.5mmから開始し、Z=0がグリッド平面と重ならない(+0.5*sp)ように配置
    oz = float(-6.0 + 0.5 * sp)
    nx = int(math.ceil((fmax[0] - fmin[0] + 2.0 * pad_xy) / sp)) + 1
    ny = int(math.ceil((fmax[1] - fmin[1] + 2.0 * pad_xy) / sp)) + 1
    nz = int(math.ceil((max(fmax[2], 10.0) + 4.0 - oz) / sp)) + 1

    xs = ox + np.arange(nx, dtype=np.float32) * sp
    ys = oy + np.arange(ny, dtype=np.float32) * sp
    zs = oz + np.arange(nz, dtype=np.float32) * sp

    print(f"  [2/3] 高精細入れ子脳SDFを構築中 ({nx}x{ny}x{nz}, {sp}mm, style={style})...")
    fine_mask = rasterize_polys_to_grid(fitted_polys, (ox, oy, oz), sp, (nz, ny, nx))
    d_brain = compute_nested_brain_sdf(fine_mask, sp, style=style)
    del fine_mask
    gc.collect()

    # 底面フラットカット(Z >= 0) ＋ 底面外周45°面取り(BOTTOM_CHAMFER_MM) ＋ 空洞安全クランプ
    X = xs[None, None, :]
    Y = ys[None, :, None]
    Z = zs[:, None, None]

    ch = float(BOTTOM_CHAMFER_MM)
    d_chamfer = (d_brain + Z - ch) * (1.0 / math.sqrt(2.0))
    d_final = np.minimum(np.minimum(d_brain, Z), d_chamfer).astype(np.float32)

    # 二重安全ガード：万一どの頂点も空洞壁・天井の許容クリアランス(clearance - 0.3mm)を絶対超えない
    d_cav_guard = compute_cavity_wall_ceil_sdf(
        X, Y, Z, cav_spec["cav_w"], cav_spec["cav_d"], cav_spec["cav_h"],
        cav_spec["wall_h"], cav_spec["corner_r"],
    ) - max(1.0, float(clearance_mm) - 0.3)
    d_final = np.minimum(d_final, d_cav_guard.astype(np.float32))
    del d_chamfer, d_cav_guard
    gc.collect()

    # 安全領域チェック付き底面刻印（肉厚十分な領域に収まる場合のみ自動刻印）
    engraved_ok = False
    if engrave_bottom:
        lbl_lines = [case_name[:14], f"NEST {int(round(s_opt*100))}%"]
        engraved_ok = apply_safe_bottom_engraving(d_final, d_brain, xs, ys, zs, lbl_lines)
        print(f"  [底面刻印] {'成功（実体中央へ凹み刻印）' if engraved_ok else 'スキップ（底面裂け目回避のため安全省略）'}")
    del d_brain
    gc.collect()

    # 4. 水密メッシュ抽出 ＆ 全頂点クリアランス事後検証
    print("  [3/3] 水密STL抽出・全頂点フィット検証中...")
    nested_poly = extract_watertight_part(
        d_final, (ox, oy, oz), sp,
        keep_largest=True,
        decimate_reduction=0.68,
        max_error_mm=DECIMATE_ERROR_MM,
    )
    del d_final
    gc.collect()

    defects = count_mesh_defects(nested_poly)
    nb = nested_poly.GetBounds()
    sx, sy, sz = nb[1] - nb[0], nb[3] - nb[2], nb[5] - nb[4]

    # 抽出した実STLの全頂点を空洞SDFへ直接照合（干渉ゼロを数学的に証明）
    final_pts = numpy_support.vtk_to_numpy(nested_poly.GetPoints().GetData()).astype(np.float64)
    min_clr = cavity_wall_ceil_min_clearance(final_pts, cav_spec)
    side_gap_x = 0.5 * (cav_spec["cav_w"] - sx)
    front_back_gap_y = 0.5 * (cav_spec["cav_d"] - sy)
    top_gap_z = cav_spec["cav_h"] - nb[5]

    print(
        f"  [フィット検証] 全{len(final_pts):,}頂点の最小クリアランス = {min_clr:+.2f} mm "
        f"({'干渉ゼロOK!' if min_clr >= 1.5 else '要確認'})"
    )
    print(
        f"  [外形寸法] {sx:.1f} x {sy:.1f} x {sz:.1f} mm "
        f"(左右指入れ余裕 片側{side_gap_x:.1f}mm / 前後余裕 片側{front_back_gap_y:.1f}mm / 天井余裕 {top_gap_z:.1f}mm)"
    )

    scale_tag = f"_case{int(round(case_print_scale*100))}pct" if abs(case_print_scale - 1.0) > 1e-3 else ""
    style_tag = "_smooth" if style == "smooth" else ""
    base_fname = f"NestedBrain_{case_name}_{preset_key}{scale_tag}{style_tag}"
    stl_path = os.path.join(save_dir, base_fname + ".stl")
    write_stl(nested_poly, stl_path)
    mb = os.path.getsize(stl_path) / (1024 * 1024)
    print(
        f"  [STL出力] {os.path.basename(stl_path)} ({mb:.2f} MB, faces={nested_poly.GetNumberOfCells():,}, "
        f"defects={defects}, Z_min={nb[4]:.3f}mm)"
    )

    if EXPORT_PREVIEW_PNG:
        preview_path = os.path.join(save_dir, base_fname + "_preview.png")
        footer = (
            f"Nested Brain | {case_name} (Auto {s_opt*100:.1f}%) | "
            f"Size {sx:.0f}x{sy:.0f}x{sz:.0f}mm in {cav_spec['cav_w']:.0f}x{cav_spec['cav_d']:.0f}x{cav_spec['cav_h']:.0f}mm | "
            f"Min Clearance {min_clr:+.1f}mm"
        )
        render_nested_preview_4panel(nested_poly, cav_spec, preview_path, footer)
        print(f"  [プレビュー出力] {os.path.basename(preview_path)}")

    print(f"\n=== 完了: {save_dir} ===\n")
    return stl_path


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
    print(" マトリョーシカ入れ子脳（メロンパン入れ内部専用）自動生成")
    print("============================================================")
    for idx, c in enumerate(cases, 1):
        print(f"   [{idx}] {c}")
    print("")
    c_raw = input("中に入れたい症例番号を入力 (Enterで [1]): ").strip() or "1"
    if not c_raw.isdigit() or not (1 <= int(c_raw) <= len(cases)):
        raise ValueError("無効な症例番号です。")
    target_case = cases[int(c_raw) - 1]

    print("")
    print(" 対象となるメロンパン入れのプリセットを選択してください:")
    print(" ※外側の脳倍率(137%等)に関わらず空洞サイズはプリセット固定です")
    print(f"   [1] {MELONPAN_PRESETS['standard']['label']}")
    print(f"   [2] {MELONPAN_PRESETS['mini']['label']}")
    p_raw = input(" 番号を入力 (Enterで [1]): ").strip() or "1"
    preset_key = "mini" if p_raw == "2" else "standard"

    print("")
    cs_raw = input("スライサーでメロンパン入れ本体を拡大/縮小して印刷しますか？ [通常は 100] (Enterで 100): ").strip() or "100"

    print("")
    print(" 脳溝の表現スタイルを選択してください:")
    print("   [1] 詳細保持（脳溝・脳回をそのまま鮮明に再現・推奨）")
    print("   [2] マイルド簡略化（脳溝をやや浅く滑らかに）")
    st_raw = input(" 番号を入力 (Enterで [1]): ").strip() or "1"
    style = "smooth" if st_raw == "2" else "detailed"

    print("")
    e_raw = input("底面に症例ID・縮尺の凹み刻印を入れますか？ (Y/n): ").strip()
    engrave_flag = not (e_raw.lower() == "n")

    return {
        "case_dir": os.path.join(output_root, target_case),
        "preset": preset_key,
        "case_print_scale": cs_raw,
        "style": style,
        "engrave": engrave_flag,
    }


def main():
    parser = argparse.ArgumentParser(
        description="メロンパン入れの内部空洞へベストフィットする底面フラット入れ子脳STLを自動生成"
    )
    parser.add_argument("--case_dir", default=None, help="中に入れる脳症例のSTL出力ディレクトリ (例: output/subject01)")
    parser.add_argument("--output_root", default="/stl_out", help="対話選択時のoutputルート")
    parser.add_argument("--interactive", action="store_true", help="対話メニューで設定を選択")
    parser.add_argument("--preset", choices=["standard", "mini"], default="standard", help="対象メロンパン入れの空洞プリセット")
    parser.add_argument("--case_print_scale", default="100", help="スライサーでメロンパン入れ本体を拡大/縮小して印刷する倍率 [%%] (通常100)")
    parser.add_argument("--style", choices=["detailed", "smooth"], default="detailed", help="脳溝スタイル (detailed=詳細保持 / smooth=マイルド簡略化)")
    parser.add_argument("--clearance", type=float, default=CLEARANCE_MM, help="空洞壁・天井との最小クリアランス [mm]")
    parser.add_argument("--crop_frac", type=float, default=None, help="底面カット位置を手動指定 (大脳高さに対する割合 0.08〜0.30)")
    parser.add_argument("--yaw_deg", type=float, default=0.0, help="水平回転角 [度] (0=正面向き / 90=横向き)")
    parser.add_argument("--no_engrave", action="store_true", help="底面刻印を無効化")
    parser.add_argument("--out_dir", default=None, help="出力先フォルダ（省略時は <case_dir>/melonpan_case）")
    args = parser.parse_args()

    if args.interactive or not args.case_dir:
        cfg = interactive_select(args.output_root)
        generate_nested_brain(
            case_dir=cfg["case_dir"],
            preset_key=cfg["preset"],
            case_print_scale_arg=cfg["case_print_scale"],
            style=cfg["style"],
            engrave_bottom=cfg["engrave"],
        )
        return

    generate_nested_brain(
        case_dir=args.case_dir,
        preset_key=args.preset,
        case_print_scale_arg=args.case_print_scale,
        style=args.style,
        clearance_mm=args.clearance,
        crop_frac_override=args.crop_frac,
        yaw_deg=args.yaw_deg,
        engrave_bottom=(not args.no_engrave),
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
