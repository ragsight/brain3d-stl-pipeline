#!/usr/bin/env python3
import argparse
import gc
import math
import os

# VTKインポート前にOSMesaオフスクリーン描画を固定（ヘッドレスDockerでのEGLエラー防止）
os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkOSOpenGLRenderWindow")

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersCore import (
    vtkAppendPolyData,
    vtkFeatureEdges,
    vtkPolyDataNormals,
)
from vtkmodules.vtkFiltersGeneral import vtkOBBTree, vtkTransformPolyDataFilter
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
# 【調整パラメータ】台座デザイン・プリント公差・プレビュー設定
# ==============================================================================
AUTO_LEVEL_HEAD = True                   # True: lh_pial / rh_pial から左右傾き・首振りを自動水平補正
DEFAULT_SCALE_PERCENT = 40.0             # デフォルト縮小率 [%]（多く使う40%を初期値に設定）
DEFAULT_TILT_DEG = 0.0                   # デフォルト前傾角度 [度]（小脳強調なら 12〜18 推奨）
MAX_OVERHANG_DEG = 36.0                  # オーバーハング角上限 [度]（サポート材完全ゼロを保証）
ENGRAVE_DEPTH_MM = 0.40                  # 底面凹み刻印の深さ [mm]（0.2mm積層でちょうど2層分）
EXPORT_PREVIEW_PNG = True                # True: 脳を乗せた4面完成予想図PNGを同時出力

# プレビュー画像の色（脳＝ライトグレー、台座＝マットチャコール）
PREVIEW_BG_COLOR = (1.0, 1.0, 1.0)
PREVIEW_BRAIN_COLOR = (0.76, 0.78, 0.80)
PREVIEW_STAND_COLOR = (0.22, 0.24, 0.27)
PREVIEW_PANEL_SIZE = 440
# ==============================================================================


def clamp(val, lo, hi):
    return max(float(lo), min(float(hi), float(val)))


def parse_scale_factor(scale_input):
    """縮小率入力を倍率(0.20〜1.50)へ正規化（例: 40 -> 0.40, 100 -> 1.00, 0.4 -> 0.40）"""
    v = float(scale_input)
    if v > 2.5:
        v = v / 100.0
    if not (0.20 <= v <= 1.50):
        raise ValueError(f"縮小率は 20%〜150% (または 0.20〜1.50) の範囲で指定してください: {scale_input}")
    return v


def compute_stand_dimensions(scale_factor):
    """
    縮小率(例: 0.40 〜 1.00)に応じて、FDM 0.4mmノズルでの強度と
    ゴツく見えないスタイリッシュな細身バランスを自動算出する。
    """
    s = float(scale_factor)
    return {
        "scale": s,
        "float_height": clamp(4.0 + 11.0 * s, 6.0, 20.0),      # 40%: 8.4mm / 100%: 15.0mm
        "base_thick": clamp(2.0 + 2.5 * s, 2.6, 5.5),          # 40%: 3.0mm / 100%: 4.5mm
        "base_chamfer": clamp(0.8 + 1.0 * s, 1.0, 2.2),        # 40%: 1.2mm / 100%: 1.8mm
        "r_foot": clamp(1.3 + 2.5 * s, 1.8, 4.5),              # 40%: φ4.6mm / 100%: φ7.6mm
        "r_neck": clamp(1.0 + 1.4 * s, 1.4, 3.0),              # 40%: φ3.1mm / 100%: φ4.8mm
        "r_cup": clamp(1.7 + 3.7 * s, 2.6, 6.5),               # 40%: φ6.4mm / 100%: φ10.8mm
        "clearance": clamp(0.25 + 0.15 * s, 0.25, 0.45),       # 40%: 0.31mm / 100%: 0.40mm
        "shaft_margin": clamp(0.9 + 1.1 * s, 1.0, 2.5),        # アーム中間部と脳底の非干渉マージン
        "min_base_r": clamp(14.0 + 26.0 * s, 18.0, 50.0),      # 転倒防止の最小ベース半径
    }


def normalize_vec(v):
    arr = np.asarray(v, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        raise ValueError(f"ゼロベクトルは指定できません: {v}")
    return arr / norm


def rot_x_mat(deg):
    r = math.radians(float(deg))
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def read_stl(filepath):
    reader = vtkSTLReader()
    reader.SetFileName(filepath)
    reader.Update()
    poly = reader.GetOutput()
    if poly is None or poly.GetNumberOfCells() == 0:
        raise RuntimeError(f"STLの読み込みに失敗しました（空メッシュ）: {filepath}")
    return poly


def ensure_point_normals(poly):
    if poly is None or poly.GetNumberOfPolys() == 0:
        return None
    if poly.GetPointData().GetNormals() is not None:
        return poly
    nf = vtkPolyDataNormals()
    nf.SetInputData(poly)
    nf.ConsistencyOff()
    nf.AutoOrientNormalsOff()
    nf.SplittingOff()
    nf.ComputePointNormalsOn()
    nf.ComputeCellNormalsOff()
    nf.Update()
    return nf.GetOutput()


def load_whole_brain_poly(case_dir):
    """WholeBrain_Combined.stl（無ければ部位別STLから結合）を読み込む"""
    whole_path = os.path.join(case_dir, "WholeBrain_Combined.stl")
    if os.path.exists(whole_path):
        return ensure_point_normals(read_stl(whole_path))

    candidates = [
        "lh_pial.stl",
        "rh_pial.stl",
        "AutoBrain_ALL_Combined.stl",
        os.path.join("parts", "AutoBrain_CorpusCallosum.stl"),
    ]
    polys = [read_stl(os.path.join(case_dir, rel)) for rel in candidates if os.path.exists(os.path.join(case_dir, rel))]
    if not polys:
        raise FileNotFoundError(f"WholeBrain_Combined.stl または部位別STLが見つかりません: {case_dir}")

    appender = vtkAppendPolyData()
    for p in polys:
        appender.AddInputData(p)
    appender.Update()
    return ensure_point_normals(appender.GetOutput())


def estimate_midline_alignment(case_dir):
    """lh_pial.stl と rh_pial.stl の大脳縦裂から左右傾き(ロール)・首振り(ヨー)補正行列を算出"""
    lh_path = os.path.join(case_dir, "lh_pial.stl")
    rh_path = os.path.join(case_dir, "rh_pial.stl")
    if not (os.path.exists(lh_path) and os.path.exists(rh_path)):
        print("  [傾き自動補正] lh_pial.stl / rh_pial.stl が見つからないためスキップします。")
        return np.eye(3, dtype=np.float64)

    lh_pts_all = numpy_support.vtk_to_numpy(read_stl(lh_path).GetPoints().GetData()).astype(np.float64)
    rh_pts_all = numpy_support.vtk_to_numpy(read_stl(rh_path).GetPoints().GetData()).astype(np.float64)
    if len(lh_pts_all) < 100 or len(rh_pts_all) < 100:
        return np.eye(3, dtype=np.float64)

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
    else:
        mids = 0.5 * (pts_l[mask].astype(np.float64) + pts_r[min_idx[mask]].astype(np.float64))
        m0 = mids.mean(axis=0)
        _, _, vh = np.linalg.svd(mids - m0, full_matrices=False)
        n_msp = normalize_vec(vh[-1])
        resid = np.abs((mids - m0) @ n_msp)
        inliers = mids[resid <= max(2.0, float(np.percentile(resid, 75.0)) * 1.4)]
        if len(inliers) >= 50:
            _, _, vh2 = np.linalg.svd(inliers - inliers.mean(axis=0), full_matrices=False)
            n_msp = normalize_vec(vh2[-1])

    if float(np.dot(n_msp, v_lr)) < 0.0:
        n_msp = -n_msp

    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(n_msp[0])))))
    if ang_deg > 40.0:
        return np.eye(3, dtype=np.float64)

    x_anat = n_msp
    z_anat = normalize_vec(np.array([0.0, 0.0, 1.0], dtype=np.float64) - x_anat[2] * x_anat)
    y_anat = normalize_vec(np.cross(z_anat, x_anat))
    R_align = np.vstack([x_anat, y_anat, z_anat])

    roll_deg = math.degrees(math.atan2(x_anat[2], x_anat[0]))
    yaw_deg = math.degrees(math.atan2(x_anat[1], x_anat[0]))
    print(f"  [傾き自動補正] 正中矢状面を検出 -> ロール {roll_deg:+.1f}°, ヨー {yaw_deg:+.1f}° を水平補正")
    return R_align


def apply_linear_transform(poly, mat3x3, offset3):
    """p' = mat3x3 @ p + offset3 を適用"""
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


def compute_center_of_mass(poly):
    """発散定理による3D体積重心（異常時は面積重み付き重心へ自動フォールバック）"""
    pts = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
    polys_vtk = poly.GetPolys()
    conn = numpy_support.vtk_to_numpy(polys_vtk.GetConnectivityArray())
    offs = numpy_support.vtk_to_numpy(polys_vtk.GetOffsetsArray())
    if len(conn) == 0 or not np.all(np.diff(offs) == 3):
        return pts.mean(axis=0)

    tris = conn.reshape(-1, 3)
    p0 = pts.mean(axis=0)
    v0 = pts[tris[:, 0]] - p0
    v1 = pts[tris[:, 1]] - p0
    v2 = pts[tris[:, 2]] - p0

    cr = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cr, axis=1)
    area_sum = float(areas.sum())
    area_com = p0 + np.sum(((v0 + v1 + v2) / 3.0) * areas[:, None], axis=0) / max(area_sum, 1e-12)

    vols = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    vol_sum = float(vols.sum())
    if abs(vol_sum) > 1.0:
        vol_com = p0 + np.sum(((v0 + v1 + v2) * 0.25) * vols[:, None], axis=0) / vol_sum
        b = poly.GetBounds()
        if (b[0] <= vol_com[0] <= b[1]) and (b[2] <= vol_com[1] <= b[3]) and (b[4] <= vol_com[2] <= b[5]):
            return vol_com
    return area_com


def build_obb_raycaster(poly):
    obb = vtkOBBTree()
    obb.SetDataSet(poly)
    obb.BuildLocator()
    return obb


def raycast_bottom_z(obb, xs, ys, z_lo, z_hi):
    """
    指定した (x, y) 点列について真下から上へレイを飛ばし、最下面 Z 座標を返す。
    交差しない点は np.nan を返す。
    """
    pts_out = vtkPoints()
    z_out = np.full(len(xs), np.nan, dtype=np.float64)
    for idx, (x, y) in enumerate(zip(xs, ys)):
        pts_out.Reset()
        code = obb.IntersectWithLine((float(x), float(y), float(z_lo)), (float(x), float(y), float(z_hi)), pts_out, None)
        if code != 0 and pts_out.GetNumberOfPoints() > 0:
            n_hit = pts_out.GetNumberOfPoints()
            z_min = pts_out.GetPoint(0)[2]
            for h in range(1, n_hit):
                zh = pts_out.GetPoint(h)[2]
                if zh < z_min:
                    z_min = zh
            z_out[idx] = z_min
    return z_out


def scan_coarse_bottom_map(obb, bounds, grid_step_mm):
    """3点探索・干渉チェック用の粗い脳底面高さマップを構築"""
    x0, x1, y0, y1, z0, z1 = bounds
    nx = max(48, min(110, int(round((x1 - x0) / float(grid_step_mm))) + 1))
    ny = max(48, min(125, int(round((y1 - y0) / float(grid_step_mm))) + 1))
    gx = np.linspace(x0, x1, nx)
    gy = np.linspace(y0, y1, ny)
    xx, yy = np.meshgrid(gx, gy)  # shape (ny, nx)
    z_flat = raycast_bottom_z(obb, xx.ravel(), yy.ravel(), z0 - 5.0, z1 + 5.0)
    z_map = z_flat.reshape(ny, nx)
    return gx, gy, z_map


def gaussian_smooth_2d_nan(arr, sigma_px):
    """NaN対応の軽量2D分離ガウシアン平滑化（pure NumPy）"""
    if sigma_px <= 0.1:
        return arr.copy()
    rad = max(1, int(math.ceil(3.0 * sigma_px)))
    k = np.arange(-rad, rad + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (k / sigma_px) ** 2)
    kern /= kern.sum()

    valid = np.isfinite(arr).astype(np.float64)
    vals = np.where(np.isfinite(arr), arr, 0.0)

    def conv1d_axis(a, axis):
        pad_w = [(0, 0), (0, 0)]
        pad_w[axis] = (rad, rad)
        ap = np.pad(a, pad_w, mode="edge")
        out = np.zeros_like(a)
        for i, w in enumerate(kern):
            if axis == 0:
                out += w * ap[i : i + a.shape[0], :]
            else:
                out += w * ap[:, i : i + a.shape[1]]
        return out

    num = conv1d_axis(conv1d_axis(vals, 0), 1)
    den = conv1d_axis(conv1d_axis(valid, 0), 1)
    out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)
    return out


def find_optimal_tripod_points(gx, gy, z_map, dims, bounds):
    """
    脳の3D重心(0,0)を安定して支える最適な3点 (P1, P2, P3) を自動探索する。
    - 正常脳・対称脳では美しい左右対称Y字（前方左右2点＋後方1点）を優先選択
    - 高度小脳萎縮や片側術後欠損で標準位置に脳がない場合も、残存底面から転倒しない最適3点を自動探索
    """
    ny, nx = z_map.shape
    dx = float(gx[1] - gx[0])
    dy = float(gy[1] - gy[0])
    step = 0.5 * (dx + dy)
    r_cup = dims["r_cup"]
    scale = dims["scale"]

    x0, x1, y0, y1, z_brain_min, _ = bounds
    r_xy = 0.5 * max(x1 - x0, y1 - y0)

    valid = np.isfinite(z_map)
    if not np.any(valid):
        raise RuntimeError("脳底面のレイキャスト結果が空です。")

    z_smooth = gaussian_smooth_2d_nan(z_map, sigma_px=max(0.8, 1.0 / max(step, 0.2)))
    gy_grad, gx_grad = np.gradient(z_smooth, dy, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx_grad, gy_grad)))

    win = max(1, int(math.ceil(r_cup / step)))
    wy, wx = np.mgrid[-win : win + 1, -win : win + 1]
    disk_mask = (wx * dx) ** 2 + (wy * dy) ** 2 <= (r_cup * 1.05) ** 2
    disk_pts = np.argwhere(disk_mask) - win
    n_disk = len(disk_pts)

    xx, yy = np.meshgrid(gx, gy)
    rr = np.hypot(xx, yy)

    levels = [
        {"min_cov": 0.90, "max_slope": 32.0, "max_std": 2.4 * scale + 0.8, "r_min": 0.24 * r_xy, "r_max": 0.78 * r_xy},
        {"min_cov": 0.78, "max_slope": 42.0, "max_std": 4.0 * scale + 1.2, "r_min": 0.18 * r_xy, "r_max": 0.86 * r_xy},
        {"min_cov": 0.55, "max_slope": 55.0, "max_std": 8.0 * scale + 2.0, "r_min": 0.12 * r_xy, "r_max": 0.94 * r_xy},
    ]

    best_triplet = None
    for lv_idx, lv in enumerate(levels):
        cand_list = []
        for iy in range(win, ny - win):
            for ix in range(win, nx - win):
                if not valid[iy, ix]:
                    continue
                r_val = float(rr[iy, ix])
                if not (lv["r_min"] <= r_val <= lv["r_max"]):
                    continue
                sl = float(slope_deg[iy, ix])
                if not np.isfinite(sl) or sl > lv["max_slope"]:
                    continue

                patch_z = z_map[iy + disk_pts[:, 0], ix + disk_pts[:, 1]]
                fin = np.isfinite(patch_z)
                cov = float(fin.sum()) / float(n_disk)
                if cov < lv["min_cov"]:
                    continue
                z_std = float(np.std(patch_z[fin]))
                if z_std > lv["max_std"]:
                    continue

                x_val = float(gx[ix])
                y_val = float(gy[iy])
                z_val = float(np.median(patch_z[fin]))

                # 延髄の最下端突起（正中付近の最下点）を避けるペナルティ
                stem_pen = 0.0
                if abs(x_val) < 11.0 * scale and y_val > -4.0 * scale and (z_val - z_brain_min) < 5.5 * scale:
                    stem_pen = 1.2

                q = (
                    1.0
                    - (sl / 50.0) * 0.65
                    - (z_std / max(lv["max_std"], 0.5)) * 0.35
                    + (cov - 0.8) * 0.5
                    - stem_pen
                )
                ang = math.atan2(y_val, x_val)
                cand_list.append((x_val, y_val, z_val, q, ang))

        if len(cand_list) < 3:
            continue

        buckets = [[] for _ in range(24)]
        for item in cand_list:
            b_idx = int(((item[4] + math.pi) / (2.0 * math.pi)) * 24) % 24
            buckets[b_idx].append(item)

        picked = []
        for b in buckets:
            if not b:
                continue
            b.sort(key=lambda t: t[3], reverse=True)
            picked.extend(b[:3])

        if len(picked) < 3:
            continue

        pts_arr = np.array([[p[0], p[1], p[2], p[3]] for p in picked], dtype=np.float64)
        m = len(pts_arr)
        i_list, j_list, k_list = [], [], []
        for i in range(m - 2):
            for j in range(i + 1, m - 1):
                ks = np.arange(j + 1, m)
                i_list.append(np.full(len(ks), i, dtype=np.int32))
                j_list.append(np.full(len(ks), j, dtype=np.int32))
                k_list.append(ks.astype(np.int32))
        ii = np.concatenate(i_list)
        jj = np.concatenate(j_list)
        kk = np.concatenate(k_list)

        p1 = pts_arr[ii, :2]
        p2 = pts_arr[jj, :2]
        p3 = pts_arr[kk, :2]

        d12 = np.linalg.norm(p2 - p1, axis=1)
        d23 = np.linalg.norm(p3 - p2, axis=1)
        d31 = np.linalg.norm(p1 - p3, axis=1)
        min_edge_len = max(r_cup * 2.8, r_xy * 0.30)

        c12 = p1[:, 0] * p2[:, 1] - p1[:, 1] * p2[:, 0]
        c23 = p2[:, 0] * p3[:, 1] - p2[:, 1] * p3[:, 0]
        c31 = p3[:, 0] * p1[:, 1] - p3[:, 1] * p1[:, 0]
        area2 = c12 + c23 + c31

        sgn = np.sign(area2)
        inside = (np.abs(area2) > 1e-3) & (c12 * sgn > 0) & (c23 * sgn > 0) & (c31 * sgn > 0)

        h12 = np.abs(c12) / np.maximum(d12, 1e-6)
        h23 = np.abs(c23) / np.maximum(d23, 1e-6)
        h31 = np.abs(c31) / np.maximum(d31, 1e-6)
        min_in_dist = np.minimum(np.minimum(h12, h23), h31)

        min_in_req = (0.13 if lv_idx == 0 else (0.09 if lv_idx == 1 else 0.04)) * r_xy
        ok = inside & (d12 >= min_edge_len) & (d23 >= min_edge_len) & (d31 >= min_edge_len) & (min_in_dist >= min_in_req)

        if not np.any(ok):
            continue

        valid_idx = np.where(ok)[0]
        vi, vj, vk = ii[valid_idx], jj[valid_idx], kk[valid_idx]
        v_in = min_in_dist[valid_idx]
        v_q = (pts_arr[vi, 3] + pts_arr[vj, 3] + pts_arr[vk, 3]) / 3.0
        v_z = np.stack([pts_arr[vi, 2], pts_arr[vj, 2], pts_arr[vk, 2]], axis=1)
        z_span = np.ptp(v_z, axis=1)

        xs3 = np.stack([pts_arr[vi, 0], pts_arr[vj, 0], pts_arr[vk, 0]], axis=1)
        ys3 = np.stack([pts_arr[vi, 1], pts_arr[vj, 1], pts_arr[vk, 1]], axis=1)
        back_idx = np.argmax(ys3, axis=1)
        arange_n = np.arange(len(valid_idx))
        x_back = xs3[arange_n, back_idx]
        y_back = ys3[arange_n, back_idx]
        sum_x_front = np.sum(xs3, axis=1) - x_back
        other_mask = np.ones((len(valid_idx), 3), dtype=bool)
        other_mask[arange_n, back_idx] = False
        yf_pair = ys3[other_mask].reshape(-1, 2)
        xf_pair = xs3[other_mask].reshape(-1, 2)
        is_front_pair = (yf_pair[:, 0] < 0.05 * r_xy) & (yf_pair[:, 1] < 0.05 * r_xy) & (xf_pair[:, 0] * xf_pair[:, 1] < 0) & (y_back > 0.08 * r_xy)

        sym_err = (
            np.abs(x_back) / r_xy
            + np.abs(sum_x_front) / r_xy
            + np.abs(yf_pair[:, 0] - yf_pair[:, 1]) / r_xy
        )
        sym_bonus = np.where(is_front_pair, np.clip(0.55 - 0.50 * sym_err, 0.0, 0.55), 0.0)

        score = (
            1.6 * (v_in / r_xy)
            + 0.9 * v_q
            + sym_bonus
            - 0.25 * (z_span / max(r_xy, 1.0))
        )
        best_local = int(np.argmax(score))
        chosen_ids = [int(vi[best_local]), int(vj[best_local]), int(vk[best_local])]
        best_triplet = [pts_arr[idx, :3].copy() for idx in chosen_ids]
        print(
            f"  [3点支持探索] レベル{lv_idx + 1}で最適3点を決定 "
            f"(重心内接余裕={v_in[best_local]:.1f}mm, スコア={score[best_local]:.2f})"
        )
        break

    if best_triplet is None:
        raise RuntimeError("安定した3点支持位置を自動検出できませんでした（モデル形状を確認してください）。")

    best_triplet.sort(key=lambda p: (math.atan2(p[1], p[0])))
    return best_triplet


def build_cradle_z_sampler(obb, tip_xy, r_cup, clearance, bounds):
    """
    1つの支持点周囲を高精細レイキャストし、
    『脳溝の深い切れ込みを滑らかに跨ぎつつ、すべての点で z <= z_bot - clearance を厳守』
    する双線形補間サンプラー関数を返す。
    """
    sx, sy = float(tip_xy[0]), float(tip_xy[1])
    z0, z1 = bounds[4], bounds[5]
    half_w = r_cup + 1.5
    step = max(0.20, min(0.35, r_cup / 12.0))
    n = max(21, int(round((2.0 * half_w) / step)) + 1)
    lx = np.linspace(sx - half_w, sx + half_w, n)
    ly = np.linspace(sy - half_w, sy + half_w, n)
    xx, yy = np.meshgrid(lx, ly)

    z_raw = raycast_bottom_z(obb, xx.ravel(), yy.ravel(), z0 - 5.0, z1 + 5.0).reshape(n, n)
    fin = np.isfinite(z_raw)
    if not np.any(fin):
        raise RuntimeError(f"支持点 ({sx:.1f}, {sy:.1f}) で脳底面を検出できませんでした。")

    z_fill = z_raw.copy()
    if not np.all(fin):
        valid_coords = np.column_stack([xx[fin], yy[fin]])
        valid_vals = z_raw[fin]
        miss_iy, miss_ix = np.where(~fin)
        for iy, ix in zip(miss_iy, miss_ix):
            d2 = (valid_coords[:, 0] - lx[ix]) ** 2 + (valid_coords[:, 1] - ly[iy]) ** 2
            z_fill[iy, ix] = valid_vals[int(np.argmin(d2))]

    z_med = float(np.median(z_raw[fin]))
    z_cap_hi = z_med + max(1.6, r_cup * 0.45)
    z_clipped = np.minimum(z_fill, z_cap_hi)
    z_smooth = gaussian_smooth_2d_nan(z_clipped, sigma_px=max(1.2, (r_cup * 0.28) / step))

    z_safe = np.where(fin, np.minimum(z_smooth, z_raw) - float(clearance), z_smooth - float(clearance))
    z_safe2 = gaussian_smooth_2d_nan(z_safe, sigma_px=0.8)
    z_final = np.where(fin, np.minimum(z_safe2, z_raw - float(clearance)), z_safe2)

    x_min, x_max = float(lx[0]), float(lx[-1])
    y_min, y_max = float(ly[0]), float(ly[-1])
    inv_dx = (n - 1) / (x_max - x_min)
    inv_dy = (n - 1) / (y_max - y_min)

    def sampler(qx, qy):
        qx = np.clip(np.asarray(qx, dtype=np.float64), x_min, x_max)
        qy = np.clip(np.asarray(qy, dtype=np.float64), y_min, y_max)
        fx = (qx - x_min) * inv_dx
        fy = (qy - y_min) * inv_dy
        ix0 = np.clip(np.floor(fx).astype(np.int32), 0, n - 2)
        iy0 = np.clip(np.floor(fy).astype(np.int32), 0, n - 2)
        tx = fx - ix0
        ty = fy - iy0
        v00 = z_final[iy0, ix0]
        v10 = z_final[iy0, ix0 + 1]
        v01 = z_final[iy0 + 1, ix0]
        v11 = z_final[iy0 + 1, ix0 + 1]
        return (
            v00 * (1.0 - tx) * (1.0 - ty)
            + v10 * tx * (1.0 - ty)
            + v01 * (1.0 - tx) * ty
            + v11 * tx * ty
        )

    return sampler


def check_shaft_brain_clearance(obb, root_xy, tip_xy, z_base_top, z_neck, r_foot, r_neck, shaft_margin, bounds):
    """アーム中間シャフト外周が脳の別部位と干渉しないかを直接レイキャストで厳密検証"""
    bx, by = float(root_xy[0]), float(root_xy[1])
    sx, sy = float(tip_xy[0]), float(tip_xy[1])
    z0, z1 = bounds[4], bounds[5]
    angles = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)

    qx_list, qy_list, qz_list = [], [], []
    for frac in (0.18, 0.36, 0.54, 0.72, 0.86):
        z_cur = z_base_top + (z_neck - z_base_top) * frac
        s_val = 0.85 * frac + 0.15 * (3.0 * frac**2 - 2.0 * frac**3)
        cx = bx + (sx - bx) * s_val
        cy = by + (sy - by) * s_val
        r_cur = r_foot + (r_neck - r_foot) * frac
        qx_list.append(cx + (r_cur + 0.4) * ca)
        qy_list.append(cy + (r_cur + 0.4) * sa)
        qz_list.append(np.full(len(ca), z_cur))

    qx = np.concatenate(qx_list)
    qy = np.concatenate(qy_list)
    qz = np.concatenate(qz_list)
    z_hits = raycast_bottom_z(obb, qx, qy, z0 - 5.0, z1 + 5.0)
    fin = np.isfinite(z_hits)
    if not np.any(fin):
        return True
    return bool(np.all(qz[fin] <= z_hits[fin] - float(shaft_margin)))


def build_tapered_arm_with_cradle(
    obb,
    tip_xy,
    z_embed,
    z_base_top,
    dims,
    cup_z_sampler,
    bounds,
    max_overhang_deg=MAX_OVERHANG_DEG,
    n_seg=48,
    n_shaft=12,
    n_flare=6,
    n_cap_rings=5,
):
    """
    1本のスタイリッシュなテーパーアーム＋脳底フィットクレードルを
    100%水密な閉曲面（verts, tris）として生成し、最終的な根本座標 (bx, by) も返す。
    """
    sx, sy = float(tip_xy[0]), float(tip_xy[1])
    r_foot = dims["r_foot"]
    r_neck = dims["r_neck"]
    r_cup = dims["r_cup"]
    shaft_margin = dims["shaft_margin"]

    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)

    cap_rings_xyz = []
    for k in range(n_cap_rings):
        r_frac = 1.0 - float(k) / float(n_cap_rings)
        rk = r_cup * r_frac
        rx = sx + rk * ca
        ry = sy + rk * sa
        rz = cup_z_sampler(rx, ry)
        if k == 0:
            rz = rz - min(0.30, r_cup * 0.08)
        cap_rings_xyz.append(np.column_stack([rx, ry, rz]))
    z_center_top = float(cup_z_sampler(np.array([sx]), np.array([sy]))[0])
    rim_xyz = cap_rings_xyz[0]
    z_rim_min = float(rim_xyz[:, 2].min())

    tan_lim = math.tan(math.radians(float(max_overhang_deg)))
    dr_flare = max(0.15, r_cup - r_neck)
    h_flare_ideal = (dr_flare * 1.12) / tan_lim
    avail_h = z_rim_min - z_base_top
    if avail_h < 2.2:
        raise RuntimeError(f"支持点の高さが不足しています ({avail_h:.2f} mm)。float_heightを増やしてください。")
    h_flare = min(h_flare_ideal, avail_h * 0.55)
    z_neck = z_rim_min - h_flare

    z_fillet = min(z_base_top + max(0.8, r_foot * 0.35), z_base_top + 0.16 * (z_neck - z_base_top))
    h_shaft = max(0.5, z_neck - z_fillet)
    max_horiz = max(0.0, (h_shaft * tan_lim - max(0.0, r_foot - r_neck)) / 1.10)

    r_tip = math.hypot(sx, sy)
    ux, uy = (sx / r_tip, sy / r_tip) if r_tip > 1e-6 else (0.0, 0.0)
    max_inward_shift = min(max_horiz, max(0.0, r_tip - r_foot * 1.95), r_tip * 0.58)

    bx, by = sx, sy
    for frac_in in (1.0, 0.85, 0.70, 0.55, 0.40, 0.25, 0.10, 0.0):
        cand_shift = max_inward_shift * frac_in
        cx_b = sx - ux * cand_shift
        cy_b = sy - uy * cand_shift
        if check_shaft_brain_clearance(obb, (cx_b, cy_b), (sx, sy), z_base_top, z_neck, r_foot, r_neck, shaft_margin, bounds):
            bx, by = cx_b, cy_b
            break

    rings = []
    rings.append(np.column_stack([bx + r_foot * 1.10 * ca, by + r_foot * 1.10 * sa, np.full(n_seg, z_embed)]))
    rings.append(np.column_stack([bx + r_foot * 1.10 * ca, by + r_foot * 1.10 * sa, np.full(n_seg, z_base_top)]))
    rings.append(np.column_stack([bx + r_foot * ca, by + r_foot * sa, np.full(n_seg, z_fillet)]))

    for m in range(1, n_shaft + 1):
        frac = float(m) / float(n_shaft)
        z_cur = z_fillet + (z_neck - z_fillet) * frac
        s_val = 0.85 * frac + 0.15 * (3.0 * frac**2 - 2.0 * frac**3)
        cx = bx + (sx - bx) * s_val
        cy = by + (sy - by) * s_val
        r_cur = r_foot + (r_neck - r_foot) * frac
        rings.append(np.column_stack([cx + r_cur * ca, cy + r_cur * sa, np.full(n_seg, z_cur)]))

    for m in range(1, n_flare):
        frac = float(m) / float(n_flare)
        f_r = 0.85 * frac + 0.15 * (0.5 - 0.5 * math.cos(math.pi * frac))
        r_cur = r_neck + (r_cup - r_neck) * f_r
        z_arr = z_neck + (rim_xyz[:, 2] - z_neck) * frac
        rings.append(np.column_stack([sx + r_cur * ca, sy + r_cur * sa, z_arr]))

    for k in range(n_cap_rings):
        rings.append(cap_rings_xyz[k])

    verts = [[bx, by, z_embed]]
    ring_offsets = []
    for rg in rings:
        ring_offsets.append(len(verts))
        verts.extend(rg.tolist())
    idx_top_c = len(verts)
    verts.append([sx, sy, z_center_top])

    tris = []
    r0 = ring_offsets[0]
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append([0, r0 + j, r0 + i])
    for r_idx in range(len(ring_offsets) - 1):
        a = ring_offsets[r_idx]
        b = ring_offsets[r_idx + 1]
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append([a + i, a + j, b + j])
            tris.append([a + i, b + j, b + i])
    rl = ring_offsets[-1]
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append([rl + i, rl + j, idx_top_c])

    return np.array(verts, dtype=np.float64), np.array(tris, dtype=np.int64), (bx, by)


def render_engraving_mask(lines, nx, ny):
    """Pillowで1〜2行テキストをラスタライズし、チェッカーボード接触ゼロの2-manifold安全マスクを返す"""
    ttf_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    font_path = os.path.join(ttf_dir, "DejaVuSans-Bold.ttf")

    pad_x = max(2, int(round(nx * 0.05)))
    pad_y = max(2, int(round(ny * 0.10)))
    avail_w = nx - 2 * pad_x
    avail_h = ny - 2 * pad_y
    n_lines = len(lines)
    line_gap = max(2, int(round(ny * 0.08))) if n_lines > 1 else 0

    best = None
    tmp_draw = ImageDraw.Draw(Image.new("L", (1, 1), 0))
    max_fs = max(7, avail_h // n_lines)
    for fsize in range(max_fs, 5, -1):
        fnt = ImageFont.truetype(font_path, fsize) if os.path.exists(font_path) else ImageFont.load_default()
        bbs = [tmp_draw.textbbox((0, 0), s, font=fnt) for s in lines]
        ws = [b[2] - b[0] for b in bbs]
        hs = [b[3] - b[1] for b in bbs]
        tot_h = sum(hs) + line_gap * (n_lines - 1)
        if max(ws) <= avail_w and tot_h <= avail_h:
            best = (fnt, bbs, ws, hs, tot_h)
            break

    mask = np.zeros((ny, nx), dtype=bool)
    if best is None:
        return mask

    fnt, bbs, ws, hs, tot_h = best
    pil = Image.new("L", (nx, ny), 0)
    drw = ImageDraw.Draw(pil)
    cur_y = (ny - tot_h) // 2
    for s, bb, tw, th in zip(lines, bbs, ws, hs):
        tx = (nx - tw) // 2 - bb[0]
        ty = cur_y - bb[1]
        drw.text((tx, ty), s, fill=255, font=fnt)
        cur_y += th + line_gap

    mask = np.asarray(pil, dtype=np.uint8) > 120
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False

    # 対角チェッカーボード接触を完全除去（全垂直エッジが厳密に2面共有になる数学的保証）
    for _ in range(12):
        c1 = mask[:-1, :-1] & (~mask[:-1, 1:]) & (~mask[1:, :-1]) & mask[1:, 1:]
        c2 = (~mask[:-1, :-1]) & mask[:-1, 1:] & mask[1:, :-1] & (~mask[1:, 1:])
        if not (np.any(c1) or np.any(c2)):
            break
        ys1, xs1 = np.where(c1)
        mask[ys1, xs1 + 1] = True
        ys2, xs2 = np.where(c2)
        mask[ys2, xs2] = True
        mask[0, :] = False
        mask[-1, :] = False
        mask[:, 0] = False
        mask[:, -1] = False

    return mask


def build_base_disk_with_engraving(radius, thickness, chamfer, label_lines=None, engrave_depth=ENGRAVE_DEPTH_MM, n_circ=128):
    """
    z in [0, thickness] の面取り円盤ベースを厳密な2-manifold閉曲面として生成。
    label_lines 指定時は底面(z=0)中央に深さ engrave_depth の凹み刻印をブーリアンなしで直接構築。
    """
    radius = float(radius)
    thickness = float(thickness)
    chamfer = min(float(chamfer), thickness * 0.45, radius * 0.25)
    r_top = radius - chamfer

    verts = []
    tris = []

    if not label_lines or engrave_depth <= 0.0:
        angles = np.linspace(0.0, 2.0 * math.pi, n_circ, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)
        verts.append([0.0, 0.0, 0.0])
        for c, s in zip(ca, sa):
            verts.append([radius * c, radius * s, 0.0])
        for c, s in zip(ca, sa):
            verts.append([radius * c, radius * s, thickness - chamfer])
        for c, s in zip(ca, sa):
            verts.append([r_top * c, r_top * s, thickness])
        idx_top_c = len(verts)
        verts.append([0.0, 0.0, thickness])

        b_off, s_off, t_off = 1, 1 + n_circ, 1 + 2 * n_circ
        for i in range(n_circ):
            j = (i + 1) % n_circ
            tris.append([0, b_off + j, b_off + i])
            tris.append([b_off + i, b_off + j, s_off + j])
            tris.append([b_off + i, s_off + j, s_off + i])
            tris.append([s_off + i, s_off + j, t_off + j])
            tris.append([s_off + i, t_off + j, t_off + i])
            tris.append([idx_top_c, t_off + i, t_off + j])
        return np.array(verts, dtype=np.float64), np.array(tris, dtype=np.int64)

    n_lines = len(label_lines)
    hw = radius * 0.62
    hh = radius * (0.34 if n_lines >= 2 else 0.22)
    cell_mm = max(0.18, min(0.28, (2.0 * hw) / 136.0))
    nx = max(44, int(round((2.0 * hw) / cell_mm)))
    ny = max(20, int(round((2.0 * hh) / cell_mm)))
    nx += nx % 2
    ny += ny % 2

    mask = render_engraving_mask(label_lines, nx, ny)
    xs = np.linspace(-hw, hw, nx + 1)
    ys = np.linspace(-hh, hh, ny + 1)
    depth = min(float(engrave_depth), thickness * 0.30)

    v_map = {}

    def get_v(layer, iy, ix):
        key = (layer, iy, ix)
        idx = v_map.get(key)
        if idx is None:
            idx = len(verts)
            verts.append([float(xs[ix]), float(ys[iy]), 0.0 if layer == 0 else depth])
            v_map[key] = idx
        return idx

    for iy in range(ny):
        for ix in range(nx):
            lyr = 1 if mask[iy, ix] else 0
            v00 = get_v(lyr, iy, ix)
            v10 = get_v(lyr, iy, ix + 1)
            v11 = get_v(lyr, iy + 1, ix + 1)
            v01 = get_v(lyr, iy + 1, ix)
            tris.append([v00, v11, v10])
            tris.append([v00, v01, v11])

    for iy in range(1, ny):
        for ix in range(nx):
            a, b = mask[iy - 1, ix], mask[iy, ix]
            if a == b:
                continue
            p0_z0, p1_z0 = get_v(0, iy, ix), get_v(0, iy, ix + 1)
            p0_z1, p1_z1 = get_v(1, iy, ix), get_v(1, iy, ix + 1)
            if b and not a:
                tris.append([p0_z0, p0_z1, p1_z1])
                tris.append([p0_z0, p1_z1, p1_z0])
            else:
                tris.append([p0_z0, p1_z1, p0_z1])
                tris.append([p0_z0, p1_z0, p1_z1])

    for iy in range(ny):
        for ix in range(1, nx):
            a, b = mask[iy, ix - 1], mask[iy, ix]
            if a == b:
                continue
            p0_z0, p1_z0 = get_v(0, iy, ix), get_v(0, iy + 1, ix)
            p0_z1, p1_z1 = get_v(1, iy, ix), get_v(1, iy + 1, ix)
            if b and not a:
                tris.append([p0_z0, p1_z0, p1_z1])
                tris.append([p0_z0, p1_z1, p0_z1])
            else:
                tris.append([p0_z0, p1_z1, p1_z0])
                tris.append([p0_z0, p0_z1, p1_z1])

    perim_rect = []
    for ix in range(nx):
        perim_rect.append(get_v(0, 0, ix))
    for iy in range(ny):
        perim_rect.append(get_v(0, iy, nx))
    for ix in range(nx, 0, -1):
        perim_rect.append(get_v(0, ny, ix))
    for iy in range(ny, 0, -1):
        perim_rect.append(get_v(0, iy, 0))

    n_p = len(perim_rect)
    outer_b, outer_s, outer_t = [], [], []
    for vi in perim_rect:
        vx, vy, _ = verts[vi]
        ang = math.atan2(vy, vx)
        ca, sa = math.cos(ang), math.sin(ang)
        outer_b.append(len(verts))
        verts.append([radius * ca, radius * sa, 0.0])
        outer_s.append(len(verts))
        verts.append([radius * ca, radius * sa, thickness - chamfer])
        outer_t.append(len(verts))
        verts.append([r_top * ca, r_top * sa, thickness])

    idx_top_c = len(verts)
    verts.append([0.0, 0.0, thickness])

    for i in range(n_p):
        j = (i + 1) % n_p
        ri, rj = perim_rect[i], perim_rect[j]
        bi, bj = outer_b[i], outer_b[j]
        si, sj = outer_s[i], outer_s[j]
        ti, tj = outer_t[i], outer_t[j]
        tris.append([ri, bj, bi])
        tris.append([ri, rj, bj])
        tris.append([bi, bj, sj])
        tris.append([bi, sj, si])
        tris.append([si, sj, tj])
        tris.append([si, tj, ti])
        tris.append([idx_top_c, ti, tj])

    return np.array(verts, dtype=np.float64), np.array(tris, dtype=np.int64)


def numpy_to_vtk_poly(verts, tris):
    vtk_pts = vtkPoints()
    vtk_pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(verts, dtype=np.float32), deep=True))

    cells = np.hstack([np.full((len(tris), 1), 3, dtype=np.int64), np.asarray(tris, dtype=np.int64)]).ravel()
    vtk_ids = numpy_support.numpy_to_vtkIdTypeArray(cells, deep=True)
    cell_array = vtkCellArray()
    cell_array.SetCells(len(tris), vtk_ids)

    poly = vtkPolyData()
    poly.SetPoints(vtk_pts)
    poly.SetPolys(cell_array)
    return poly


def count_mesh_defects(poly):
    fe = vtkFeatureEdges()
    fe.SetInputData(poly)
    fe.BoundaryEdgesOn()
    fe.NonManifoldEdgesOn()
    fe.FeatureEdgesOff()
    fe.ManifoldEdgesOff()
    fe.Update()
    return int(fe.GetOutput().GetNumberOfCells())


def write_stl(poly, filepath):
    writer = vtkSTLWriter()
    writer.SetFileName(filepath)
    writer.SetInputData(poly)
    writer.SetFileTypeToBinary()
    if writer.Write() != 1:
        raise RuntimeError(f"STLの書き出しに失敗しました: {filepath}")


def load_font(size, bold=False):
    ttf_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = os.path.join(ttf_dir, name)
    return ImageFont.truetype(path, int(size)) if os.path.exists(path) else ImageFont.load_default()


def render_preview_4panel(brain_poly, stand_poly, preview_path, footer_text):
    """脳を台座に乗せた状態の4視点（正面・右側面・背面(小脳)・斜め）プレビュー画像を生成"""
    b_brain = brain_poly.GetBounds()
    b_stand = stand_poly.GetBounds()
    mins = np.array([min(b_brain[0], b_stand[0]), min(b_brain[2], b_stand[2]), min(b_brain[4], b_stand[4])], dtype=np.float64)
    maxs = np.array([max(b_brain[1], b_stand[1]), max(b_brain[3], b_stand[3]), max(b_brain[5], b_stand[5])], dtype=np.float64)
    center = 0.5 * (mins + maxs)
    max_r = float(0.5 * np.linalg.norm(maxs - mins))
    scene_size = max(2.0 * max_r, 1.0)

    def mk_actor(poly, color, specular=0.12):
        m = vtkPolyDataMapper()
        m.SetInputData(ensure_point_normals(poly))
        m.ScalarVisibilityOff()
        a = vtkActor()
        a.SetMapper(m)
        p = a.GetProperty()
        p.SetColor(*color)
        p.SetAmbient(0.18)
        p.SetDiffuse(0.78)
        p.SetSpecular(specular)
        p.SetSpecularPower(20.0)
        p.SetInterpolationToPhong()
        return a

    a_brain = mk_actor(brain_poly, PREVIEW_BRAIN_COLOR, specular=0.10)
    a_stand = mk_actor(stand_poly, PREVIEW_STAND_COLOR, specular=0.22)

    panel_sz = int(PREVIEW_PANEL_SIZE)
    renderer = vtkRenderer()
    renderer.AutomaticLightCreationOff()
    renderer.AddActor(a_brain)
    renderer.AddActor(a_stand)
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
    dist = (max_r / math.sin(math.radians(fov_deg * 0.5))) * 1.12
    cam = renderer.GetActiveCamera()
    cam.SetViewAngle(fov_deg)
    cam.SetFocalPoint(float(center[0]), float(center[1]), float(center[2]))
    cam.SetViewUp(0.0, 0.0, 1.0)
    cam.SetClippingRange(max(1.0, dist - max_r * 2.0), dist + max_r * 2.5)

    w2i = vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()

    views = [
        ("Front", 0.0, 8.0),
        ("Right Lateral", -90.0, 8.0),
        ("Posterior (Cerebellum)", 180.0, 5.0),
        ("3/4 Perspective", -38.0, 18.0),
    ]
    panels = []
    try:
        for idx, (label, az_deg, el_deg) in enumerate(views):
            az = math.radians(az_deg)
            el = math.radians(el_deg)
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
            arr = numpy_support.vtk_to_numpy(sc).reshape(h, w, nc)[:, :, :3]
            fr = np.ascontiguousarray(arr[::-1, :, :], dtype=np.uint8)
            if idx == 0 and ssao_active and float(fr.std()) < 1.0:
                renderer.SetPass(None)
                ssao_active = False
                rw.Render()
                w2i.Modified()
                w2i.Update()
                vi = w2i.GetOutput()
                sc = vi.GetPointData().GetScalars()
                arr = numpy_support.vtk_to_numpy(sc).reshape(h, w, nc)[:, :, :3]
                fr = np.ascontiguousarray(arr[::-1, :, :], dtype=np.uint8)

            pil = Image.fromarray(fr)
            drw = ImageDraw.Draw(pil, "RGBA")
            fnt = load_font(16, bold=True)
            bb = drw.textbbox((0, 0), label, font=fnt)
            drw.rounded_rectangle([10, 10, 22 + (bb[2] - bb[0]), 18 + (bb[3] - bb[1])], radius=5, fill=(255, 255, 255, 220))
            drw.text((16, 13), label, fill=(40, 45, 55, 255), font=fnt)
            panels.append(np.asarray(pil, dtype=np.uint8))
    finally:
        rw.Finalize()

    div = 3
    footer_h = 46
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
    f_foot = load_font(16, bold=True)
    bb = drw.textbbox((0, 0), footer_text, font=f_foot)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    drw.text(((out_w - tw) // 2, panel_sz * 2 + div + (footer_h - th) // 2 - 1), footer_text, fill=(35, 42, 52), font=f_foot)
    pil_all.save(preview_path)


def generate_stand_for_case(
    case_dir,
    scale_input=DEFAULT_SCALE_PERCENT,
    tilt_deg=DEFAULT_TILT_DEG,
    engrave=True,
    label_override=None,
    float_height_override=None,
    out_dir=None,
):
    scale = parse_scale_factor(scale_input)
    pct_int = int(round(scale * 100.0))
    dims = compute_stand_dimensions(scale)
    if float_height_override is not None:
        dims["float_height"] = max(4.0, float(float_height_override))

    case_name = os.path.basename(os.path.normpath(case_dir))
    stand_dir = out_dir or os.path.join(case_dir, "stands")
    os.makedirs(stand_dir, exist_ok=True)

    print("============================================================")
    print(f" フローティング3点トライポッド台座 生成開始: {case_name}")
    print(f"   縮小率     : {pct_int}% (scale={scale:.2f})")
    print(f"   展示前傾角 : {tilt_deg:+.1f}°")
    print(f"   底面刻印   : {'ON' if engrave else 'OFF'}")
    print(
        f"   自動寸法   : 浮かせ高さ={dims['float_height']:.1f}mm, ベース厚={dims['base_thick']:.1f}mm, "
        f"アーム径=φ{dims['r_foot']*2:.1f}->φ{dims['r_neck']*2:.1f}mm, 受け皿=φ{dims['r_cup']*2:.1f}mm, 隙間={dims['clearance']:.2f}mm"
    )
    print("============================================================")

    raw_brain = load_whole_brain_poly(case_dir)
    R_align = estimate_midline_alignment(case_dir) if AUTO_LEVEL_HEAD else np.eye(3, dtype=np.float64)
    R_pose = rot_x_mat(tilt_deg) @ R_align

    brain_scaled = apply_linear_transform(raw_brain, R_pose * scale, np.zeros(3))
    com = compute_center_of_mass(brain_scaled)
    b0 = brain_scaled.GetBounds()
    target_z_min = dims["base_thick"] + dims["float_height"]
    shift = np.array([-com[0], -com[1], target_z_min - b0[4]], dtype=np.float64)
    brain_placed = apply_linear_transform(brain_scaled, np.eye(3), shift)
    bounds = brain_placed.GetBounds()

    print(
        f"  [脳モデル配置] サイズ: X={bounds[1]-bounds[0]:.1f}mm x Y={bounds[3]-bounds[2]:.1f}mm x Z={bounds[5]-bounds[4]:.1f}mm "
        f"(最下点 Z={bounds[4]:.1f}mm)"
    )

    obb = build_obb_raycaster(brain_placed)
    coarse_step = max(0.55, min(1.8, (bounds[1] - bounds[0]) / 75.0))
    print(f"  [底面スキャン] 粗グリッド解析中 (間隔={coarse_step:.2f}mm)...")
    gx, gy, z_map = scan_coarse_bottom_map(obb, bounds, coarse_step)
    support_pts = find_optimal_tripod_points(gx, gy, z_map, dims, bounds)

    z_embed = max(ENGRAVE_DEPTH_MM + 0.45, dims["base_thick"] * 0.36) if engrave else dims["base_thick"] * 0.35
    arm_polys = []
    arm_roots = []
    for idx, pt in enumerate(support_pts, 1):
        sampler = build_cradle_z_sampler(obb, (pt[0], pt[1]), dims["r_cup"], dims["clearance"], bounds)
        v_arm, t_arm, root_xy = build_tapered_arm_with_cradle(
            obb=obb,
            tip_xy=(pt[0], pt[1]),
            z_embed=z_embed,
            z_base_top=dims["base_thick"],
            dims=dims,
            cup_z_sampler=sampler,
            bounds=bounds,
            max_overhang_deg=MAX_OVERHANG_DEG,
        )
        arm_polys.append(numpy_to_vtk_poly(v_arm, t_arm))
        arm_roots.append(root_xy)
        print(
            f"  [アーム {idx}/3] 根本=({root_xy[0]:+.1f}, {root_xy[1]:+.1f}) -> "
            f"支持点=({pt[0]:+.1f}, {pt[1]:+.1f}, Z={pt[2]:.1f}mm)"
        )

    max_root_r = max(math.hypot(rx, ry) for rx, ry in arm_roots)
    max_sup_r = max(math.hypot(p[0], p[1]) for p in support_pts)
    base_r = max(
        max_root_r + dims["r_foot"] * 1.15 + dims["base_chamfer"] + 3.0,
        max_sup_r * 0.78,
        dims["min_base_r"],
    )

    label_lines = None
    if engrave:
        if label_override:
            label_lines = [label_override]
        else:
            meta = f"{pct_int}%" + (f" T{int(round(tilt_deg))}" if abs(tilt_deg) >= 0.5 else "")
            if len(case_name) > 10:
                label_lines = [case_name[:18], meta]
            else:
                label_lines = [f"{case_name} {meta}"]

    v_base, t_base = build_base_disk_with_engraving(
        radius=base_r,
        thickness=dims["base_thick"],
        chamfer=dims["base_chamfer"],
        label_lines=label_lines,
        engrave_depth=ENGRAVE_DEPTH_MM if engrave else 0.0,
    )
    base_poly = numpy_to_vtk_poly(v_base, t_base)

    appender = vtkAppendPolyData()
    appender.AddInputData(base_poly)
    for ap in arm_polys:
        appender.AddInputData(ap)
    appender.Update()
    stand_poly = appender.GetOutput()

    defects = count_mesh_defects(stand_poly)
    sb = stand_poly.GetBounds()

    tilt_tag = f"_tilt{int(round(tilt_deg))}" if abs(tilt_deg) >= 0.5 else ""
    base_fname = f"BrainStand_{case_name}_{pct_int}pct{tilt_tag}"
    stl_path = os.path.join(stand_dir, base_fname + ".stl")
    write_stl(stand_poly, stl_path)
    mb = os.path.getsize(stl_path) / (1024 * 1024)
    print(
        f"  [STL出力] {os.path.basename(stl_path)} ({mb:.2f} MB, faces: {stand_poly.GetNumberOfCells():,}, "
        f"defects={defects}, 直径={base_r*2:.1f}mm, 全高={sb[5]:.1f}mm)"
    )

    if EXPORT_PREVIEW_PNG:
        preview_path = os.path.join(stand_dir, base_fname + "_preview.png")
        footer = (
            f"{case_name} | Scale {pct_int}% | Tilt {tilt_deg:+.0f} deg | "
            f"Base Dia {base_r*2:.1f}mm x H {sb[5]:.1f}mm | Support-Free"
        )
        render_preview_4panel(brain_placed, stand_poly, preview_path, footer)
        print(f"  [プレビュー出力] {os.path.basename(preview_path)}")

    print(f"=== 完了: {stand_dir} ===\n")
    gc.collect()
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
    print(" 脳3Dモデル専用 フローティング3点トライポッド台座 生成")
    print("============================================================")
    for idx, c in enumerate(cases, 1):
        print(f"   [{idx}] {c}")
    print("")
    c_raw = input("症例番号を入力 (Enterで [1]): ").strip() or "1"
    if not c_raw.isdigit() or not (1 <= int(c_raw) <= len(cases)):
        raise ValueError("無効な症例番号です。")
    target_case = cases[int(c_raw) - 1]

    print("")
    s_raw = input(f"脳モデルの縮小率 [%] を入力 (例: 40 / 70 / 100 | Enterで {int(DEFAULT_SCALE_PERCENT)}): ").strip()
    scale_val = float(s_raw.replace("%", "")) if s_raw else DEFAULT_SCALE_PERCENT

    print("")
    t_raw = input("展示時の前傾角度 [度] を入力 (0=水平 / 15=小脳萎縮強調 | Enterで 0): ").strip()
    tilt_val = float(t_raw) if t_raw else DEFAULT_TILT_DEG

    print("")
    e_raw = input("ベース底面に症例ID・縮小率の凹み刻印を入れますか？ (Y/n): ").strip()
    engrave_flag = not (e_raw.lower() == "n")

    return {
        "case_dir": os.path.join(output_root, target_case),
        "scale": scale_val,
        "tilt_deg": tilt_val,
        "engrave": engrave_flag,
    }


def main():
    parser = argparse.ArgumentParser(
        description="任意の縮小率に対応した脳3Dモデル専用・フローティング3点トライポッド台座STLを自動生成"
    )
    parser.add_argument("--case_dir", default=None, help="症例のSTL出力ディレクトリ (例: output/0001_PLAN_11y)")
    parser.add_argument("--output_root", default="/stl_out", help="対話選択時のoutputルートディレクトリ")
    parser.add_argument("--interactive", action="store_true", help="対話メニューで症例・縮小率・角度を選択")
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE_PERCENT, help="縮小率 [%%] または倍率 (例: 40 または 0.4 / 100 または 1.0)")
    parser.add_argument("--tilt_deg", type=float, default=DEFAULT_TILT_DEG, help="展示時の前傾角度 [度] (0=水平, 15=小脳強調)")
    parser.add_argument("--float_height", type=float, default=None, help="脳の最下点をベース上面から浮かせる高さ [mm]（省略時は縮小率から自動）")
    parser.add_argument("--no_engrave", action="store_true", help="ベース底面のID刻印を無効化する")
    parser.add_argument("--label", default=None, help="底面刻印テキストを任意の文字列へ上書き")
    parser.add_argument("--out_dir", default=None, help="台座STL出力先（省略時は <case_dir>/stands）")
    args = parser.parse_args()

    if args.interactive or not args.case_dir:
        cfg = interactive_select(args.output_root)
        generate_stand_for_case(
            case_dir=cfg["case_dir"],
            scale_input=cfg["scale"],
            tilt_deg=cfg["tilt_deg"],
            engrave=cfg["engrave"],
        )
        return

    generate_stand_for_case(
        case_dir=args.case_dir,
        scale_input=args.scale,
        tilt_deg=args.tilt_deg,
        engrave=(not args.no_engrave),
        label_override=args.label,
        float_height_override=args.float_height,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()