#!/usr/bin/env python3
import argparse
import gc
import math
import os
import subprocess
import tempfile

# VTKインポート前にOSMesaオフスクリーン描画を固定（ヘッドレスDockerでのEGLエラー防止）
os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkOSOpenGLRenderWindow")

import numpy as np

import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
from vtkmodules.vtkCommonDataModel import vtkPlane, vtkPolyData
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersCore import (
    vtkAppendPolyData,
    vtkCleanPolyData,
    vtkClipPolyData,
    vtkCutter,
    vtkPolyDataNormals,
    vtkReverseSense,
    vtkTriangleFilter,
)
from vtkmodules.vtkFiltersGeneral import (
    vtkContourTriangulator,
    vtkTransformPolyDataFilter,
)
from vtkmodules.vtkIOGeometry import vtkSTLReader
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkLightKit,
    vtkMapper,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkRenderWindow,
    vtkWindowToImageFilter,
)
from vtkmodules.vtkRenderingOpenGL2 import vtkRenderStepsPass, vtkSSAOPass
from vtkmodules.util import numpy_support

# ==============================================================================
# 【調整パラメータ】見た目・自動水平補正・各プリセットの角度や断面位置
# ==============================================================================
# 頭の傾き自動補正（lh_pial.stl / rh_pial.stl の大脳縦裂から正中矢状面を検出）
AUTO_LEVEL_HEAD = True                   # True: MRI撮像時の左右傾き(ロール)と首振り(ヨー)を自動補正

# 見た目（色・背景）
VIDEO_BG_COLOR = (1.0, 1.0, 1.0)         # 背景色（純白: (1,1,1) / 濃灰: (0.10,0.11,0.13)）
WHOLE_BRAIN_COLOR = (0.76, 0.78, 0.80)   # 全脳回転用のライトグレー
GM_SHELL_COLOR = (0.70, 0.72, 0.75)      # 断面モデルの灰白質（外形・皮質）
GM_CAP_COLOR = (0.60, 0.62, 0.66)        # 断面モデルの灰白質（断面キャップ：少し濃いめで皮質厚を強調）
WM_SHELL_COLOR = (0.93, 0.92, 0.89)      # 断面モデルの白質（外形）
WM_CAP_COLOR = (0.94, 0.93, 0.90)        # 断面モデルの白質（断面キャップ：明るいアイボリー）

# 動画・GIF出力設定
VIDEO_SIZE = 720                         # MP4解像度 [px]（正方形）
RENDER_SUPERSAMPLE = 1.2                 # ジャギー除去のスーパーサンプリング倍率
VIDEO_FPS = 24                           # MP4フレームレート
SPIN_FRAMES = 120                        # 回転系1周のフレーム数（24fps × 120 = 5.0秒）
SPLIT_FRAMES = 144                       # 半割・観音開き系1周のフレーム数（24fps × 144 = 6.0秒）
ENABLE_SSAO = True                       # 脳溝・脳室空洞の陰影強調（アンビエントオクルージョン）

# note用GIF設定（3.0MB以下へ自動最適化）
GIF_SIZE = 480
GIF_FPS = 12
GIF_MAX_COLORS = 48
GIF_TARGET_MAX_MB = 3.0                  # 上限MB（超過時は自動で一段階軽量化）

# プリセット別デフォルト設定（ここを変えるかCLI引数で上書き可能）
PRESET_CONFIG = {
    "cerebellum_spin": {
        "mode": "spin_horizontal",
        "tilt_x_deg": 22.0,              # 前傾（お辞儀）角度 [度]（小脳が持ち上がる）
        "elevation_deg": -6.0,           # カメラ仰角 [度]（マイナスでわずかに見上げ）
        "start_azimuth_deg": 180.0,      # 180° = 後方（小脳正面）スタート
    },
    "vertical_spin": {
        "mode": "spin_vertical",
        "azimuth_offset_deg": 0.0,       # 0°=前面→脳底/小脳→後面→頭頂
    },
    "coronal_doors": {
        "mode": "doors",
        "normal": (0.0, 1.0, 0.0),       # 後方(+Y)をその場に固定し、前方を正中2分割で仏壇開き
        "offset_mm": 8.0,                # 全脳中心から後方へ+8mm（海馬・側脳室下角・脳幹付近）
        "open_deg": 140.0,               # 各扉の開き角度（拡大せずその場で開閉、扉は左右へ見切れる）
        "swing_deg": 16.0,               # 全開時の左右スイング角 [度]（--no_swing で0°静止）
    },
    "scp_oblique_doors": {
        "mode": "doors",
        # 上小脳脚・脳幹軸に沿う約18°傾斜冠状断の仏壇開き
        "normal": (0.0, 0.9511, 0.3090),
        "offset_mm": 6.0,
        "open_deg": 140.0,
        "swing_deg": 16.0,
    },
    "coronal_hinge": {
        "mode": "hinge",
        "normal": (0.0, 1.0, 0.0),       # 冠状断（前後2面が本のように左右へ開く片開き）
        "offset_mm": 8.0,
        "open_deg": 80.0,                # 片側の開き角度（80°×2 = 計160°オープン）
        "swing_deg": 12.0,               # 全開時の立体スイング角（大きめ表示と両立する12°）
    },
    "scp_oblique_hinge": {
        "mode": "hinge",
        "normal": (0.0, 0.9511, 0.3090),
        "offset_mm": 6.0,
        "open_deg": 80.0,
        "swing_deg": 12.0,
    },
    "coronal_split": {
        "mode": "split",
        "normal": (0.0, 1.0, 0.0),       # 残す側(+Y=後方・小脳側)を向く法線
        "offset_mm": 8.0,
        "swing_deg": 24.0,
    },
    "scp_oblique_split": {
        "mode": "split",
        "normal": (0.0, 0.9511, 0.3090),
        "offset_mm": 6.0,
        "swing_deg": 24.0,
    },
    "sagittal_split": {
        "mode": "split",
        "normal": (1.0, 0.0, 0.0),       # 残す側(+X=左半球側。--flip_cut で右半球残しへ反転)
        "offset_mm": 0.0,
        "swing_deg": 24.0,
    },
    "axial_split": {
        "mode": "split",
        "normal": (0.0, 0.0, -1.0),      # 残す側(-Z=下側。上側が外れて上面視。--flip_cutで下からMRI左右一致)
        "offset_mm": -4.0,
        "swing_deg": 20.0,
    },
    "horizontal_spin": {
        "mode": "spin_horizontal",
        "tilt_x_deg": 0.0,
        "elevation_deg": 16.0,
        "start_azimuth_deg": 0.0,
    },
}
# ==============================================================================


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


def rot_y_mat(deg):
    r = math.radians(float(deg))
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z_mat(deg):
    r = math.radians(float(deg))
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rodrigues_rotate(vec, axis, angle_rad):
    """単一ベクトルvecを単位軸axisまわりにangle_rad回転"""
    v = np.asarray(vec, dtype=np.float64)
    k = normalize_vec(axis)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return v * c + np.cross(k, v) * s + k * (float(np.dot(k, v)) * (1.0 - c))


def rodrigues_rotate_points(pts, origin, axis, angle_rad):
    """点群pts(N,3)をoriginを通る単位軸axisまわりにangle_rad回転"""
    k = normalize_vec(axis)
    v = pts - origin[None, :]
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    kv = np.cross(k, v)
    dot_kv = np.einsum("ij,j->i", v, k)[:, None]
    return origin[None, :] + v * c + kv * s + k[None, :] * (dot_kv * (1.0 - c))


def ease_in_out(t):
    t = max(0.0, min(1.0, float(t)))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def read_stl(filepath):
    reader = vtkSTLReader()
    reader.SetFileName(filepath)
    reader.Update()
    poly = reader.GetOutput()
    if poly is None or poly.GetNumberOfCells() == 0:
        raise RuntimeError(f"STLの読み込みに失敗しました（空メッシュ）: {filepath}")
    return poly


def apply_rigid_transform(poly, origin, rot_mat):
    """点群へ厳密な剛体変換 p' = rot_mat @ (p - origin) を適用（det=+1 のため反転なし）"""
    R = np.asarray(rot_mat, dtype=np.float64)
    o = np.asarray(origin, dtype=np.float64)
    t = -(R @ o)

    vtk_mat = vtkMatrix4x4()
    for r in range(3):
        for c in range(3):
            vtk_mat.SetElement(r, c, float(R[r, c]))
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
    if poly is None or poly.GetNumberOfCells() == 0:
        return None
    tf = vtkTransform()
    tf.Translate(float(dx), float(dy), float(dz))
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
    center = 0.5 * (mins + maxs)
    return center, mins, maxs


def compute_max_radius(polys):
    max_r = 1.0
    for p in polys:
        pts = numpy_support.vtk_to_numpy(p.GetPoints().GetData()).astype(np.float64)
        if len(pts) > 0:
            r = float(np.linalg.norm(pts, axis=1).max())
            if r > max_r:
                max_r = r
    return max_r


def compute_standard_closed_distance(max_r, fov_deg=30.0):
    """全プリセット共通の標準カメラ距離（閉じた全脳の表示サイズを全動画で完全統一）"""
    return (float(max_r) / math.sin(math.radians(float(fov_deg) * 0.5))) * 1.15


def sample_polys_pts(polys, limit_per_poly=3000):
    """複数のvtkPolyDataから均等に頂点をサンプリングして(N,3)配列を返す"""
    chunks = []
    for p in polys:
        if p is None or p.GetNumberOfPoints() == 0:
            continue
        arr = numpy_support.vtk_to_numpy(p.GetPoints().GetData()).astype(np.float64)
        idx = np.linspace(0, len(arr) - 1, min(int(limit_per_poly), len(arr)), dtype=int)
        chunks.append(arr[idx])
    return np.vstack(chunks) if chunks else np.empty((0, 3), dtype=np.float64)


def compute_exact_camera_distance(
    pts,
    focal,
    base_cam_dir,
    up_dir,
    yaw_list_deg,
    fov_deg=30.0,
    margin=1.03,
    fallback_r=100.0,
):
    """
    透視投影の厳密式を用いて、指定した全ヨー角度において点群ptsが
    正方形フレーム内に見切れゼロで収まる最小カメラ距離Dを算出する。
    """
    tan_half = math.tan(math.radians(float(fov_deg) * 0.5))
    if pts is None or len(pts) == 0:
        return (float(fallback_r) / math.sin(math.radians(float(fov_deg) * 0.5))) * float(margin)

    rel = pts - np.asarray(focal, dtype=np.float64)[None, :]
    u = normalize_vec(up_dir)
    base_d = normalize_vec(base_cam_dir)
    scale = float(margin) / tan_half

    req_dist = 1.0
    for yaw_deg in yaw_list_deg:
        cam_dir = rodrigues_rotate(base_d, u, math.radians(float(yaw_deg)))
        right_c = normalize_vec(np.cross(u, cam_dir))
        up_c = normalize_vec(np.cross(cam_dir, right_c))

        z_c = rel @ cam_dir
        x_c = np.abs(rel @ right_c)
        y_c = np.abs(rel @ up_c)
        d_needed = float(np.max(z_c + np.maximum(x_c, y_c) * scale))
        if d_needed > req_dist:
            req_dist = d_needed

    return req_dist


def estimate_midline_alignment(case_dir):
    """
    lh_pial.stl と rh_pial.stl の内側壁が向かい合う大脳縦裂（正中矢状面）を検出し、
    MRI撮像時の左右傾き(ロール)と左右首振り(ヨー)を補正する直交回転行列 R_align (det=+1) と
    正中矢状面上の代表点 m0 を返す。
    """
    lh_path = os.path.join(case_dir, "lh_pial.stl")
    rh_path = os.path.join(case_dir, "rh_pial.stl")
    if not (os.path.exists(lh_path) and os.path.exists(rh_path)):
        print("  [傾き自動補正] lh_pial.stl / rh_pial.stl が見つからないため自動補正をスキップします。")
        return np.eye(3, dtype=np.float64), None

    lh_pts_all = numpy_support.vtk_to_numpy(read_stl(lh_path).GetPoints().GetData()).astype(np.float64)
    rh_pts_all = numpy_support.vtk_to_numpy(read_stl(rh_path).GetPoints().GetData()).astype(np.float64)
    if len(lh_pts_all) < 100 or len(rh_pts_all) < 100:
        return np.eye(3, dtype=np.float64), None

    n_sample = 3500
    idx_l = np.linspace(0, len(lh_pts_all) - 1, min(n_sample, len(lh_pts_all)), dtype=int)
    idx_r = np.linspace(0, len(rh_pts_all) - 1, min(n_sample, len(rh_pts_all)), dtype=int)
    pts_l = lh_pts_all[idx_l].astype(np.float32)
    pts_r = rh_pts_all[idx_r].astype(np.float32)

    v_lr = normalize_vec(pts_l.mean(axis=0).astype(np.float64) - pts_r.mean(axis=0).astype(np.float64))

    min_sq = np.empty(len(pts_l), dtype=np.float32)
    min_idx = np.empty(len(pts_l), dtype=np.int32)
    r_sq = np.sum(pts_r * pts_r, axis=1)
    chunk = 500
    for s in range(0, len(pts_l), chunk):
        pl = pts_l[s : s + chunk]
        l_sq = np.sum(pl * pl, axis=1, keepdims=True)
        d2 = np.maximum(0.0, l_sq + r_sq[None, :] - 2.0 * (pl @ pts_r.T))
        mi = np.argmin(d2, axis=1)
        min_idx[s : s + chunk] = mi
        min_sq[s : s + chunk] = d2[np.arange(len(pl)), mi]

    min_dist = np.sqrt(min_sq)
    mask = min_dist <= 10.0
    if int(mask.sum()) < 200:
        thresh = min(25.0, float(np.percentile(min_dist, 12.0)))
        mask = min_dist <= thresh

    if int(mask.sum()) < 50:
        print("  [傾き自動補正] 縦裂ペア不足のため重心ベクトルで補正します。")
        n_msp = v_lr
        m0 = 0.5 * (pts_l.mean(axis=0).astype(np.float64) + pts_r.mean(axis=0).astype(np.float64))
    else:
        mids = 0.5 * (pts_l[mask].astype(np.float64) + pts_r[min_idx[mask]].astype(np.float64))
        m0 = mids.mean(axis=0)
        _, _, vh = np.linalg.svd(mids - m0, full_matrices=False)
        n_msp = normalize_vec(vh[-1])

        resid = np.abs((mids - m0) @ n_msp)
        inlier_thresh = max(2.0, float(np.percentile(resid, 75.0)) * 1.4)
        inliers = mids[resid <= inlier_thresh]
        if len(inliers) >= 50:
            m0 = inliers.mean(axis=0)
            _, _, vh2 = np.linalg.svd(inliers - m0, full_matrices=False)
            n_msp = normalize_vec(vh2[-1])

    if float(np.dot(n_msp, v_lr)) < 0.0:
        n_msp = -n_msp

    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(n_msp[0])))))
    if ang_deg > 40.0:
        print(f"  [傾き自動補正] 検出角度({ang_deg:.1f}°)が想定範囲外のため補正をスキップします。")
        return np.eye(3, dtype=np.float64), None

    x_anat = n_msp
    z_anat = normalize_vec(np.array([0.0, 0.0, 1.0], dtype=np.float64) - x_anat[2] * x_anat)
    y_anat = normalize_vec(np.cross(z_anat, x_anat))
    R_align = np.vstack([x_anat, y_anat, z_anat])  # det=+1 の純粋回転

    roll_deg = math.degrees(math.atan2(x_anat[2], x_anat[0]))
    yaw_deg = math.degrees(math.atan2(x_anat[1], x_anat[0]))
    print(
        f"  [傾き自動補正] 正中矢状面を検出 -> 左右傾き(ロール): {roll_deg:+.1f}°, "
        f"左右首振り(ヨー): {yaw_deg:+.1f}° を水平・正面へ自動補正します。"
    )
    return R_align, m0


def compute_aligned_origin(polys, R_align, m0):
    """X方向のみ正中矢状面(m0)に合わせ、Y・Z方向は全脳バウンディング中心に揃える原点を返す"""
    c_box, _, _ = compute_combined_bounds(polys)
    if m0 is None:
        return c_box
    x_anat, y_anat, z_anat = R_align[0], R_align[1], R_align[2]
    return (
        float(np.dot(m0, x_anat)) * x_anat
        + float(np.dot(c_box, y_anat)) * y_anat
        + float(np.dot(c_box, z_anat)) * z_anat
    )


def ensure_point_normals(poly):
    if poly is None or poly.GetNumberOfCells() == 0:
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


def sanitize_triangles(poly):
    """
    点・線・縮退三角形・不要なPointData/CellDataを完全除去し、
    Polysのみ（GetNumberOfCells == GetNumberOfPolys）の純粋な三角形メッシュを返す。
    """
    if poly is None or poly.GetNumberOfCells() == 0:
        return None

    tri = vtkTriangleFilter()
    tri.SetInputData(poly)
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()

    clean = vtkCleanPolyData()
    clean.SetInputData(tri.GetOutput())
    clean.ConvertPolysToLinesOff()
    clean.ConvertLinesToPointsOff()
    clean.ConvertStripsToPolysOn()
    clean.PointMergingOn()
    clean.Update()
    cleaned = clean.GetOutput()
    if cleaned is None or cleaned.GetNumberOfPolys() == 0 or cleaned.GetNumberOfPoints() == 0:
        return None

    out = vtkPolyData()
    out.SetPoints(cleaned.GetPoints())
    out.SetPolys(cleaned.GetPolys())
    return out


def align_cap_normals(cap_poly, desired_normal):
    """断面キャップの三角形巻き順・法線をdesired_normal方向へ厳密に揃える"""
    mesh = sanitize_triangles(cap_poly)
    if mesh is None:
        return None

    pts = numpy_support.vtk_to_numpy(mesh.GetPoints().GetData()).astype(np.float64)
    polys_vtk = mesh.GetPolys()
    conn = numpy_support.vtk_to_numpy(polys_vtk.GetConnectivityArray())
    offs = numpy_support.vtk_to_numpy(polys_vtk.GetOffsetsArray())
    if len(conn) > 0 and np.all(np.diff(offs) == 3):
        tris = conn.reshape(-1, 3)
        v0 = pts[tris[:, 0]]
        v1 = pts[tris[:, 1]]
        v2 = pts[tris[:, 2]]
        area_normal = np.sum(np.cross(v1 - v0, v2 - v0), axis=0)
        if float(np.dot(area_normal, desired_normal)) < 0.0:
            rev = vtkReverseSense()
            rev.SetInputData(mesh)
            rev.ReverseCellsOn()
            rev.ReverseNormalsOff()
            rev.Update()
            mesh = rev.GetOutput()

    nf = vtkPolyDataNormals()
    nf.SetInputData(mesh)
    nf.ConsistencyOff()
    nf.AutoOrientNormalsOff()
    nf.SplittingOff()
    nf.ComputePointNormalsOn()
    nf.ComputeCellNormalsOn()
    nf.Update()
    return nf.GetOutput()


def clip_poly_by_plane(poly, plane_origin, plane_normal, preserve_normals=True):
    """メッシュを平面で pos(dot>=0) / neg(dot<0) の2つへ安全に分割する"""
    if poly is None or poly.GetNumberOfPolys() == 0:
        return None, None
    n = normalize_vec(plane_normal)
    p0 = np.asarray(plane_origin, dtype=np.float64)

    # 点・線および既存PointData/CellDataを分離してPolysのみを渡し、VTKの配列範囲外参照を根本防止
    clean_in = vtkPolyData()
    clean_in.SetPoints(poly.GetPoints())
    clean_in.SetPolys(poly.GetPolys())

    plane = vtkPlane()
    plane.SetOrigin(float(p0[0]), float(p0[1]), float(p0[2]))
    plane.SetNormal(float(n[0]), float(n[1]), float(n[2]))

    clipper = vtkClipPolyData()
    clipper.SetInputData(clean_in)
    clipper.SetClipFunction(plane)
    clipper.GenerateClippedOutputOn()
    clipper.Update()

    pos = clipper.GetOutput()
    neg = clipper.GetClippedOutput()
    pos = pos if (pos is not None and pos.GetNumberOfPolys() > 0) else None
    neg = neg if (neg is not None and neg.GetNumberOfPolys() > 0) else None
    if preserve_normals:
        pos = ensure_point_normals(pos)
        neg = ensure_point_normals(neg)
    return pos, neg


def extract_plane_cap(poly, plane_origin, plane_normal):
    """閉曲面と平面の交線から多重穴対応の2D三角形分割キャップを抽出する"""
    if poly is None or poly.GetNumberOfPolys() == 0:
        return None
    n = normalize_vec(plane_normal)
    p0 = np.asarray(plane_origin, dtype=np.float64)

    clean_in = vtkPolyData()
    clean_in.SetPoints(poly.GetPoints())
    clean_in.SetPolys(poly.GetPolys())

    plane = vtkPlane()
    plane.SetOrigin(float(p0[0]), float(p0[1]), float(p0[2]))
    plane.SetNormal(float(n[0]), float(n[1]), float(n[2]))

    cutter = vtkCutter()
    cutter.SetInputData(clean_in)
    cutter.SetCutFunction(plane)
    cutter.Update()
    contour = cutter.GetOutput()
    if contour is None or contour.GetNumberOfCells() == 0:
        return None

    triangulator = vtkContourTriangulator()
    triangulator.SetInputData(contour)
    triangulator.Update()
    raw_cap = triangulator.GetOutput()
    if raw_cap is None or raw_cap.GetNumberOfPolys() == 0:
        return None
    return raw_cap


def clip_mesh_with_caps(poly, plane_origin, plane_normal, cap_offset_mm=0.0):
    """
    閉曲面メッシュを平面(plane_origin, plane_normal)で2分割し、A側(dot>=0)・B側(dot<0)の
    シェル本体および閉じた断面キャップを返す。
    """
    n = normalize_vec(plane_normal)
    shell_a, shell_b = clip_poly_by_plane(poly, plane_origin, n, preserve_normals=True)
    raw_cap = extract_plane_cap(poly, plane_origin, n)

    cap_a = None
    cap_b = None
    if raw_cap is not None:
        cap_a = align_cap_normals(raw_cap, -n)
        cap_b = align_cap_normals(raw_cap, n)
        if abs(cap_offset_mm) > 1e-6:
            if cap_a is not None:
                off_a = (-n) * float(cap_offset_mm)
                cap_a = translate_poly(cap_a, off_a[0], off_a[1], off_a[2])
            if cap_b is not None:
                off_b = n * float(cap_offset_mm)
                cap_b = translate_poly(cap_b, off_b[0], off_b[1], off_b[2])

    return shell_a, cap_a, shell_b, cap_b


def clip_mesh_for_double_doors(poly, cut_origin, cut_normal, mid_origin, mid_normal, cap_offset_mm=0.0):
    """
    閉曲面メッシュを仏壇開き用の3パーツへ破綻なく厳密分割する：
      - 中央固定側 (A): cut_normal方向 >= 0
      - 画面右扉 (DR): cut_normal方向 < 0 かつ mid_normal方向 >= 0
      - 画面左扉 (DL): cut_normal方向 < 0 かつ mid_normal方向 < 0
    ※各キャップは元の閉曲面から1回抽出・純粋三角形化してから平面クリップし、最後に法線計算する。
    """
    n = normalize_vec(cut_normal)
    r = normalize_vec(mid_normal)

    # 1. シェルを属性なしで2段階クリップし、最終パーツのみ法線計算
    shell_a, shell_b = clip_poly_by_plane(poly, cut_origin, n, preserve_normals=False)
    shell_dr, shell_dl = clip_poly_by_plane(shell_b, mid_origin, r, preserve_normals=False)
    shell_a = ensure_point_normals(shell_a)
    shell_dr = ensure_point_normals(shell_dr)
    shell_dl = ensure_point_normals(shell_dl)

    # 2. 冠状断キャップ：純粋三角形を先に正中クリップし、その後で法線計算＆オフセット
    raw_cor = sanitize_triangles(extract_plane_cap(poly, cut_origin, n))
    cap_a = align_cap_normals(raw_cor, -n) if raw_cor is not None else None
    raw_cor_dr, raw_cor_dl = clip_poly_by_plane(raw_cor, mid_origin, r, preserve_normals=False)
    cap_cor_dr = align_cap_normals(raw_cor_dr, n) if raw_cor_dr is not None else None
    cap_cor_dl = align_cap_normals(raw_cor_dl, n) if raw_cor_dl is not None else None

    if abs(cap_offset_mm) > 1e-6:
        off_a = (-n) * float(cap_offset_mm)
        off_b = n * float(cap_offset_mm)
        if cap_a is not None:
            cap_a = translate_poly(cap_a, off_a[0], off_a[1], off_a[2])
        if cap_cor_dr is not None:
            cap_cor_dr = translate_poly(cap_cor_dr, off_b[0], off_b[1], off_b[2])
        if cap_cor_dl is not None:
            cap_cor_dl = translate_poly(cap_cor_dl, off_b[0], off_b[1], off_b[2])

    # 3. 正中矢状断キャップ：純粋三角形を先に冠状断クリップし、その後で法線計算＆オフセット
    raw_sag = sanitize_triangles(extract_plane_cap(poly, mid_origin, r))
    _, raw_sag_b = clip_poly_by_plane(raw_sag, cut_origin, n, preserve_normals=False)

    cap_sag_dr = align_cap_normals(raw_sag_b, -r) if raw_sag_b is not None else None
    cap_sag_dl = align_cap_normals(raw_sag_b, r) if raw_sag_b is not None else None
    if abs(cap_offset_mm) > 1e-6:
        if cap_sag_dr is not None:
            off_dr = (-r) * float(cap_offset_mm)
            cap_sag_dr = translate_poly(cap_sag_dr, off_dr[0], off_dr[1], off_dr[2])
        if cap_sag_dl is not None:
            off_dl = r * float(cap_offset_mm)
            cap_sag_dl = translate_poly(cap_sag_dl, off_dl[0], off_dl[1], off_dl[2])

    return {
        "center_shell": shell_a,
        "center_cap": cap_a,
        "dr_shell": shell_dr,
        "dr_caps": [c for c in (cap_cor_dr, cap_sag_dr) if c is not None],
        "dl_shell": shell_dl,
        "dl_caps": [c for c in (cap_cor_dl, cap_sag_dl) if c is not None],
    }


def make_actor(poly, color, is_cap=False, polygon_offset=0.0):
    if poly is None or poly.GetNumberOfCells() == 0:
        return None
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.ScalarVisibilityOff()
    if abs(polygon_offset) > 1e-6:
        mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(
            float(polygon_offset), float(polygon_offset)
        )

    actor = vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*color)
    if is_cap:
        prop.SetAmbient(0.24)
        prop.SetDiffuse(0.76)
        prop.SetSpecular(0.04)
        prop.SetSpecularPower(10.0)
        prop.SetInterpolationToFlat()
        prop.BackfaceCullingOff()
    else:
        prop.SetAmbient(0.16)
        prop.SetDiffuse(0.80)
        prop.SetSpecular(0.12)
        prop.SetSpecularPower(22.0)
        prop.SetInterpolationToPhong()
        prop.BackfaceCullingOn()
    return actor


def load_whole_brain_poly(case_dir):
    """外観回転用の高精細全脳STLを読み込む（無ければ個別STLから自動結合）"""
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


def load_split_polys(case_dir):
    """半割・観音開き・仏壇開き用に2色カットモデル（GM/WM）を読み込む。無ければ単色へフォールバック。"""
    gm_path = os.path.join(case_dir, "cut_models", "CutReady_GrayMatter.stl")
    wm_path = os.path.join(case_dir, "cut_models", "CutReady_WhiteMatter.stl")
    if os.path.exists(gm_path) and os.path.exists(wm_path):
        print("  -> 2色断面モデル (CutReady_GrayMatter.stl + CutReady_WhiteMatter.stl) を読み込みました。")
        return read_stl(gm_path), read_stl(wm_path), True

    hollow_path = os.path.join(case_dir, "cut_models", "CutReady_WholeBrain_HollowVentricles.stl")
    if os.path.exists(hollow_path):
        print("  -> [注意] 2色モデルが見つからないため単色脳室空洞モデルを使用します。")
        return read_stl(hollow_path), None, False

    print("  -> [注意] cut_models/ が見つからないため WholeBrain_Combined.stl を単色で使用します。")
    return load_whole_brain_poly(case_dir), None, False


def setup_renderer_and_window(actors, scene_size, render_size):
    vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()

    renderer = vtkRenderer()
    renderer.AutomaticLightCreationOff()
    for a in actors:
        if a is not None:
            renderer.AddActor(a)
    renderer.SetBackground(*VIDEO_BG_COLOR)

    light_kit = vtkLightKit()
    light_kit.SetKeyLightIntensity(0.85)
    light_kit.SetKeyToFillRatio(2.8)
    light_kit.SetKeyToHeadRatio(3.0)
    light_kit.SetKeyToBackRatio(2.2)
    light_kit.SetKeyLightWarmth(0.50)
    light_kit.SetFillLightWarmth(0.50)
    light_kit.SetBackLightWarmth(0.50)
    light_kit.SetHeadLightWarmth(0.50)
    light_kit.AddLightsToRenderer(renderer)

    render_window = vtkRenderWindow()
    render_window.SetOffScreenRendering(1)
    render_window.SetSize(render_size, render_size)
    render_window.SetMultiSamples(0)
    render_window.AddRenderer(renderer)

    ssao_active = False
    if ENABLE_SSAO:
        try:
            basic_passes = vtkRenderStepsPass()
            ssao = vtkSSAOPass()
            ssao.SetRadius(0.05 * scene_size)
            ssao.SetBias(0.002 * scene_size)
            ssao.SetKernelSize(32)
            ssao.BlurOn()
            ssao.SetDelegatePass(basic_passes)
            renderer.SetPass(ssao)
            ssao_active = True
        except Exception as e:
            print(f"  [動画] SSAO初期化をスキップし標準シェーディングへ切り替えます: {e}")

    return renderer, render_window, ssao_active


def encode_mp4_and_gif(render_window, renderer, ssao_active, n_frames, update_frame_fn, mp4_path, gif_path):
    """OSMesaから生RGBフレームをffmpegへ直接パイプしてMP4＋note用3MB以下GIFを生成"""
    out_size = int(VIDEO_SIZE) + (int(VIDEO_SIZE) % 2)
    w2i = vtkWindowToImageFilter()
    w2i.SetInput(render_window)
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()

    def capture_frame():
        render_window.Render()
        w2i.Modified()
        w2i.Update()
        vtk_img = w2i.GetOutput()
        w, h, _ = vtk_img.GetDimensions()
        scalars = vtk_img.GetPointData().GetScalars()
        if scalars is None or w == 0 or h == 0:
            raise RuntimeError("OSMesaオフスクリーン描画で有効なフレームを取得できませんでした。")
        n_comp = scalars.GetNumberOfComponents()
        arr = numpy_support.vtk_to_numpy(scalars).reshape(h, w, n_comp)
        if n_comp > 3:
            arr = arr[:, :, :3]
        return np.ascontiguousarray(arr[::-1, :, :], dtype=np.uint8)

    update_frame_fn(0)
    try:
        frame0 = capture_frame()
        if ssao_active and float(frame0.std()) < 1.0:
            raise RuntimeError("SSAO出力が単色フレームになりました")
    except Exception as e:
        if ssao_active:
            print(f"  [動画] SSAO描画異常を検知したため標準シェーディングへ切り替えます: {e}")
            renderer.SetPass(None)
            ssao_active = False
            frame0 = capture_frame()
        else:
            render_window.Finalize()
            raise

    if float(frame0.std()) < 1.0:
        render_window.Finalize()
        raise RuntimeError("オフスクリーン描画結果が単色フレームです。")

    h, w, _ = frame0.shape
    print(f"  [動画] レンダリング開始 ({n_frames} frames, {w}x{h} -> {out_size}x{out_size}, "
          f"SSAO={'ON' if ssao_active else 'OFF'})...")

    mp4_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", str(int(VIDEO_FPS)),
        "-i", "-",
        "-vf", f"scale={out_size}:{out_size}:flags=lanczos",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-profile:v", "high",
        "-crf", "18",
        "-movflags", "+faststart",
        mp4_path,
    ]

    with tempfile.TemporaryFile() as err_log:
        proc = subprocess.Popen(mp4_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_log)
        try:
            proc.stdin.write(frame0.tobytes())
            for i in range(1, n_frames):
                update_frame_fn(i)
                frame = capture_frame()
                proc.stdin.write(frame.tobytes())
                if (i + 1) % 36 == 0 or (i + 1) == n_frames:
                    print(f"    -> 進捗: {i + 1}/{n_frames} frames")
        except BrokenPipeError:
            pass
        finally:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
            except Exception:
                pass
            render_window.Finalize()

        ret = proc.wait()
        if ret != 0:
            err_log.seek(0)
            msg = err_log.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ffmpeg MP4エンコードに失敗しました (code={ret}):\n{msg}")

    mp4_mb = os.path.getsize(mp4_path) / (1024 * 1024)
    print(f"  [MP4出力] {os.path.basename(mp4_path)} ({mp4_mb:.2f} MB, {out_size}x{out_size}, {VIDEO_FPS}fps)")

    # note用 2パスパレット最適化GIF（3.0MB以下へ自動段階調整）
    base_size = max(160, int(GIF_SIZE) - (int(GIF_SIZE) % 2))
    base_fps = max(6, int(GIF_FPS))
    base_colors = max(16, min(256, int(GIF_MAX_COLORS)))
    gif_presets = [
        (base_size, base_fps, base_colors, "bayer:bayer_scale=5"),
        (min(base_size, 440), min(base_fps, 12), min(base_colors, 32), "bayer:bayer_scale=5"),
        (min(base_size, 400), min(base_fps, 10), min(base_colors, 24), "none"),
    ]

    seen_presets = set()
    final_spec = (base_size, base_fps, base_colors)
    gif_mb = 0.0

    for idx, (g_size, g_fps, g_colors, dither_opt) in enumerate(gif_presets):
        g_size = max(160, int(g_size) - (int(g_size) % 2))
        preset_key = (g_size, g_fps, g_colors, dither_opt)
        if preset_key in seen_presets:
            continue
        seen_presets.add(preset_key)

        gif_vf = (
            f"fps={g_fps},"
            f"scale={g_size}:{g_size}:flags=bicubic,"
            f"split[s0][s1];"
            f"[s0]palettegen=max_colors={g_colors}:stats_mode=diff[p];"
            f"[s1][p]paletteuse=dither={dither_opt}:diff_mode=rectangle"
        )
        gif_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", mp4_path,
            "-vf", gif_vf,
            "-loop", "0",
            gif_path,
        ]
        res = subprocess.run(gif_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg GIF変換に失敗しました (code={res.returncode}):\n{res.stderr}")

        gif_mb = os.path.getsize(gif_path) / (1024 * 1024)
        final_spec = (g_size, g_fps, g_colors)
        if not GIF_TARGET_MAX_MB or gif_mb <= float(GIF_TARGET_MAX_MB):
            break
        if idx + 1 < len(gif_presets):
            print(f"    -> GIFサイズ超過 ({gif_mb:.2f} MB > {GIF_TARGET_MAX_MB} MB) のため軽量化再変換中...")

    print(
        f"  [GIF出力] {os.path.basename(gif_path)} "
        f"({gif_mb:.2f} MB, {final_spec[0]}x{final_spec[0]}, {final_spec[1]}fps, {final_spec[2]}色, note用)"
    )


def render_spin_horizontal(
    whole_poly,
    R_total,
    m0,
    out_prefix,
    tilt_x_deg=0.0,
    elevation_deg=16.0,
    start_azimuth_deg=0.0,
):
    """水平360度回転（左右傾き補正済み＋前傾tilt_x_deg対応）"""
    origin = compute_aligned_origin([whole_poly], R_total, m0)
    R_final = rot_x_mat(tilt_x_deg) @ R_total
    poly_c = apply_rigid_transform(whole_poly, origin, R_final)
    max_r = compute_max_radius([poly_c])
    scene_size = max(2.0 * max_r, 1.0)

    out_size = int(VIDEO_SIZE) + (int(VIDEO_SIZE) % 2)
    render_size = int(round(out_size * max(1.0, float(RENDER_SUPERSAMPLE))))
    render_size += render_size % 2

    actor = make_actor(poly_c, WHOLE_BRAIN_COLOR, is_cap=False)
    renderer, render_window, ssao_active = setup_renderer_and_window([actor], scene_size, render_size)

    fov_deg = 30.0
    dist = compute_standard_closed_distance(max_r, fov_deg)
    elev_rad = math.radians(float(elevation_deg))
    r_horiz = dist * math.cos(elev_rad)
    cam_z = dist * math.sin(elev_rad)
    start_rad = math.radians(float(start_azimuth_deg))

    camera = renderer.GetActiveCamera()
    camera.SetViewAngle(fov_deg)
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    camera.SetViewUp(0.0, 0.0, 1.0)
    camera.SetClippingRange(max(1.0, dist - max_r * 1.6), dist + max_r * 1.6)

    n_frames = max(12, int(SPIN_FRAMES))

    def update_frame(i):
        theta = start_rad + 2.0 * math.pi * i / n_frames
        camera.SetPosition(r_horiz * math.sin(theta), -r_horiz * math.cos(theta), cam_z)

    encode_mp4_and_gif(
        render_window, renderer, ssao_active, n_frames, update_frame,
        out_prefix + ".mp4", out_prefix + "_note.gif"
    )


def render_spin_vertical(whole_poly, R_total, m0, out_prefix, azimuth_offset_deg=0.0):
    """縦360度回転（左右傾き補正済み・前面→脳底/小脳下面→後面→頭頂面→前面）"""
    origin = compute_aligned_origin([whole_poly], R_total, m0)
    poly_c = apply_rigid_transform(whole_poly, origin, R_total)
    max_r = compute_max_radius([poly_c])
    scene_size = max(2.0 * max_r, 1.0)

    out_size = int(VIDEO_SIZE) + (int(VIDEO_SIZE) % 2)
    render_size = int(round(out_size * max(1.0, float(RENDER_SUPERSAMPLE))))
    render_size += render_size % 2

    actor = make_actor(poly_c, WHOLE_BRAIN_COLOR, is_cap=False)
    renderer, render_window, ssao_active = setup_renderer_and_window([actor], scene_size, render_size)

    fov_deg = 30.0
    dist = compute_standard_closed_distance(max_r, fov_deg)

    az_rad = math.radians(float(azimuth_offset_deg))
    d0 = rodrigues_rotate([0.0, -1.0, 0.0], [0.0, 0.0, 1.0], az_rad)
    u0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    pitch_axis = rodrigues_rotate([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], az_rad)

    camera = renderer.GetActiveCamera()
    camera.SetViewAngle(fov_deg)
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    camera.SetClippingRange(max(1.0, dist - max_r * 1.6), dist + max_r * 1.6)

    n_frames = max(12, int(SPIN_FRAMES))

    def update_frame(i):
        theta = 2.0 * math.pi * i / n_frames
        d = rodrigues_rotate(d0, pitch_axis, theta)
        u = rodrigues_rotate(u0, pitch_axis, theta)
        pos = d * dist
        camera.SetPosition(float(pos[0]), float(pos[1]), float(pos[2]))
        camera.SetViewUp(float(u[0]), float(u[1]), float(u[2]))

    encode_mp4_and_gif(
        render_window, renderer, ssao_active, n_frames, update_frame,
        out_prefix + ".mp4", out_prefix + "_note.gif"
    )


def render_double_doors_animation(
    gm_poly,
    wm_poly,
    is_two_tone,
    R_total,
    m0,
    out_prefix,
    normal,
    offset_mm=8.0,
    open_deg=140.0,
    swing_deg=16.0,
    flip_cut=False,
):
    """
    仏壇開き（両扉・位置/サイズ完全固定）モード：
    - 全フレームを通して他の動画と同じ標準カメラ距離・原点注視で完全固定
    - 拡大も位置移動もせず、その場で左右の扉がパカッと開いて画面両端へ見切れ、
      中央の冠状断面がそのままのサイズで露出するシームレスループ動画・GIFを生成
    """
    polys = [gm_poly] + ([wm_poly] if wm_poly is not None else [])
    origin = compute_aligned_origin(polys, R_total, m0)
    gm_c = apply_rigid_transform(gm_poly, origin, R_total)
    wm_c = apply_rigid_transform(wm_poly, origin, R_total) if wm_poly is not None else None
    r_closed = compute_max_radius([gm_c] + ([wm_c] if wm_c is not None else []))

    n_orig = normalize_vec(normal)
    plane_origin = n_orig * float(offset_mm)
    n = -n_orig if flip_cut else n_orig

    front_dir = -n
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_hinge = normalize_vec(world_up - float(np.dot(world_up, n)) * n)
    r_axis = normalize_vec(np.cross(n, u_hinge))
    mid_origin = np.zeros(3, dtype=np.float64)

    pts_gm = numpy_support.vtk_to_numpy(gm_c.GetPoints().GetData()).astype(np.float64)
    proj_r = pts_gm @ r_axis
    r_min, r_max = float(proj_r.min()), float(proj_r.max())
    if wm_c is not None:
        pts_wm = numpy_support.vtk_to_numpy(wm_c.GetPoints().GetData()).astype(np.float64)
        if len(pts_wm) > 0:
            pw = pts_wm @ r_axis
            r_min = min(r_min, float(pw.min()))
            r_max = max(r_max, float(pw.max()))

    p_hinge_dr = plane_origin + (r_max + 2.0) * r_axis
    p_hinge_dl = plane_origin + (r_min - 2.0) * r_axis

    swing = max(0.0, float(swing_deg))
    swing_label = f"スイング±{swing:.0f}°" if swing > 1e-6 else "正面静止ホールド"
    print(
        f"  -> 仏壇開き(位置・サイズ固定)カット中 (法線={tuple(round(float(x), 3) for x in n)}, "
        f"オフセット={offset_mm:+.1f}mm, 開角={open_deg:.0f}°, {swing_label})..."
    )
    gm_parts = clip_mesh_for_double_doors(gm_c, plane_origin, n, mid_origin, r_axis, cap_offset_mm=0.0)

    gm_s_col = GM_SHELL_COLOR if is_two_tone else WHOLE_BRAIN_COLOR
    gm_c_col = GM_CAP_COLOR if is_two_tone else WHOLE_BRAIN_COLOR

    center_actors = [
        make_actor(gm_parts["center_shell"], gm_s_col, is_cap=False),
        make_actor(gm_parts["center_cap"], gm_c_col, is_cap=True),
    ]
    dr_actors = [make_actor(gm_parts["dr_shell"], gm_s_col, is_cap=False)] + [
        make_actor(c, gm_c_col, is_cap=True) for c in gm_parts["dr_caps"]
    ]
    dl_actors = [make_actor(gm_parts["dl_shell"], gm_s_col, is_cap=False)] + [
        make_actor(c, gm_c_col, is_cap=True) for c in gm_parts["dl_caps"]
    ]
    all_caps = [center_actors[1]] + dr_actors[1:] + dl_actors[1:]

    if wm_c is not None:
        wm_parts = clip_mesh_for_double_doors(wm_c, plane_origin, n, mid_origin, r_axis, cap_offset_mm=0.08)
        w_cc = make_actor(wm_parts["center_cap"], WM_CAP_COLOR, is_cap=True, polygon_offset=-2.0)
        w_dr_caps = [make_actor(c, WM_CAP_COLOR, is_cap=True, polygon_offset=-2.0) for c in wm_parts["dr_caps"]]
        w_dl_caps = [make_actor(c, WM_CAP_COLOR, is_cap=True, polygon_offset=-2.0) for c in wm_parts["dl_caps"]]

        center_actors.extend([make_actor(wm_parts["center_shell"], WM_SHELL_COLOR, is_cap=False), w_cc])
        dr_actors.extend([make_actor(wm_parts["dr_shell"], WM_SHELL_COLOR, is_cap=False)] + w_dr_caps)
        dl_actors.extend([make_actor(wm_parts["dl_shell"], WM_SHELL_COLOR, is_cap=False)] + w_dl_caps)
        all_caps.extend([w_cc] + w_dr_caps + w_dl_caps)

    center_actors = [a for a in center_actors if a is not None]
    dr_actors = [a for a in dr_actors if a is not None]
    dl_actors = [a for a in dl_actors if a is not None]
    all_caps = [a for a in all_caps if a is not None]

    tf_dr = vtkTransform()
    tf_dl = vtkTransform()
    for a in dr_actors:
        a.SetUserTransform(tf_dr)
    for a in dl_actors:
        a.SetUserTransform(tf_dl)

    fov_deg = 30.0
    init_yaw = -22.0
    # 全フレームを通して標準カメラ距離・原点注視で完全固定（拡大も位置移動もせずその場で開閉）
    dist_fixed = compute_standard_closed_distance(r_closed, fov_deg)

    scene_size = max(2.0 * r_closed, 1.0)
    out_size = int(VIDEO_SIZE) + (int(VIDEO_SIZE) % 2)
    render_size = int(round(out_size * max(1.0, float(RENDER_SUPERSAMPLE))))
    render_size += render_size % 2

    renderer, render_window, ssao_active = setup_renderer_and_window(
        center_actors + dr_actors + dl_actors, scene_size, render_size
    )

    camera = renderer.GetActiveCamera()
    camera.SetViewAngle(fov_deg)
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    camera.SetViewUp(float(u_hinge[0]), float(u_hinge[1]), float(u_hinge[2]))
    clip_near = max(5.0, dist_fixed * 0.15)
    clip_far = dist_fixed + r_closed * 3.5
    camera.SetClippingRange(clip_near, clip_far)

    n_frames = max(24, int(SPLIT_FRAMES))

    def set_door_transform(tf_obj, pivot, angle_deg):
        tf_obj.Identity()
        tf_obj.PostMultiply()
        if abs(angle_deg) > 1e-6:
            tf_obj.Translate(-float(pivot[0]), -float(pivot[1]), -float(pivot[2]))
            tf_obj.RotateWXYZ(float(angle_deg), float(u_hinge[0]), float(u_hinge[1]), float(u_hinge[2]))
            tf_obj.Translate(float(pivot[0]), float(pivot[1]), float(pivot[2]))
        tf_obj.Update()

    def update_frame(i):
        t = float(i) / float(n_frames)
        if t < 0.12:
            open_frac = 0.0
            yaw_deg = init_yaw
        elif t < 0.34:
            u = ease_in_out((t - 0.12) / 0.22)
            open_frac = u
            yaw_deg = init_yaw * (1.0 - u)
        elif t < 0.70:
            open_frac = 1.0
            v = (t - 0.34) / 0.36
            yaw_deg = swing * math.sin(2.0 * math.pi * v) if swing > 1e-6 else 0.0
        elif t < 0.90:
            u = ease_in_out((t - 0.70) / 0.20)
            open_frac = 1.0 - u
            yaw_deg = init_yaw * u
        else:
            open_frac = 0.0
            yaw_deg = init_yaw

        cur_angle = float(open_deg) * open_frac
        set_door_transform(tf_dr, p_hinge_dr, +cur_angle)
        set_door_transform(tf_dl, p_hinge_dl, -cur_angle)

        cap_vis = 1 if open_frac >= 0.005 else 0
        for ca in all_caps:
            ca.SetVisibility(cap_vis)

        cam_dir = rodrigues_rotate(front_dir, u_hinge, math.radians(yaw_deg))
        cam_pos = cam_dir * dist_fixed
        camera.SetPosition(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))

    encode_mp4_and_gif(
        render_window, renderer, ssao_active, n_frames, update_frame,
        out_prefix + ".mp4", out_prefix + "_note.gif"
    )


def render_hinge_animation(
    gm_poly,
    wm_poly,
    is_two_tone,
    R_total,
    m0,
    out_prefix,
    normal,
    offset_mm=8.0,
    open_deg=80.0,
    swing_deg=12.0,
    flip_cut=False,
):
    """
    冠状断（または斜め冠状断）の本型観音開きモード：
    - 閉じた状態は他の動画と完全に同一サイズ（標準カメラ距離）で開始
    - 全開時は前後2面の断面を見切れギリギリ（margin=1.03）まで最大限に近づけて表示
    - 開閉途中の見切れ防止は途中専用の滑らかなバンプ補正に分離し、全開サイズを一切縮小させない
    """
    polys = [gm_poly] + ([wm_poly] if wm_poly is not None else [])
    origin = compute_aligned_origin(polys, R_total, m0)
    gm_c = apply_rigid_transform(gm_poly, origin, R_total)
    wm_c = apply_rigid_transform(wm_poly, origin, R_total) if wm_poly is not None else None
    r_closed = compute_max_radius([gm_c] + ([wm_c] if wm_c is not None else []))

    n = normalize_vec(normal)
    plane_origin = n * float(offset_mm)

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_hinge = normalize_vec(world_up - float(np.dot(world_up, n)) * n)
    v_open = normalize_vec(np.cross(n, u_hinge))
    if flip_cut:
        v_open = -v_open

    s_dir = 1.0 if float(np.dot(np.cross(v_open, n), u_hinge)) > 0.0 else -1.0

    pts_gm = numpy_support.vtk_to_numpy(gm_c.GetPoints().GetData()).astype(np.float64)
    v_min = float(np.min(pts_gm @ v_open))
    if wm_c is not None:
        pts_wm = numpy_support.vtk_to_numpy(wm_c.GetPoints().GetData()).astype(np.float64)
        if len(pts_wm) > 0:
            v_min = min(v_min, float(np.min(pts_wm @ v_open)))
    p_hinge = plane_origin + (v_min - 1.5) * v_open

    swing = max(0.0, float(swing_deg))
    swing_label = f"スイング±{swing:.0f}°" if swing > 1e-6 else "正面静止ホールド"
    print(
        f"  -> 本型観音開きカット中 (法線={tuple(round(float(x), 3) for x in n)}, "
        f"オフセット={offset_mm:+.1f}mm, 開角={open_deg * 2:.0f}°, {swing_label})..."
    )
    gm_shell_a, gm_cap_a, gm_shell_b, gm_cap_b = clip_mesh_with_caps(gm_c, plane_origin, n, cap_offset_mm=0.0)

    shell_actors_a = [make_actor(gm_shell_a, GM_SHELL_COLOR if is_two_tone else WHOLE_BRAIN_COLOR, is_cap=False)]
    cap_actors_a = [make_actor(gm_cap_a, GM_CAP_COLOR if is_two_tone else WHOLE_BRAIN_COLOR, is_cap=True)]
    shell_actors_b = [make_actor(gm_shell_b, GM_SHELL_COLOR if is_two_tone else WHOLE_BRAIN_COLOR, is_cap=False)]
    cap_actors_b = [make_actor(gm_cap_b, GM_CAP_COLOR if is_two_tone else WHOLE_BRAIN_COLOR, is_cap=True)]

    wm_a_polys = []
    wm_b_polys = []
    if wm_c is not None:
        wm_shell_a, wm_cap_a, wm_shell_b, wm_cap_b = clip_mesh_with_caps(wm_c, plane_origin, n, cap_offset_mm=0.08)
        wm_a_polys = [wm_shell_a, wm_cap_a]
        wm_b_polys = [wm_shell_b, wm_cap_b]
        shell_actors_a.append(make_actor(wm_shell_a, WM_SHELL_COLOR, is_cap=False))
        cap_actors_a.append(make_actor(wm_cap_a, WM_CAP_COLOR, is_cap=True, polygon_offset=-2.0))
        shell_actors_b.append(make_actor(wm_shell_b, WM_SHELL_COLOR, is_cap=False))
        cap_actors_b.append(make_actor(wm_cap_b, WM_CAP_COLOR, is_cap=True, polygon_offset=-2.0))

    actors_a = [a for a in (shell_actors_a + cap_actors_a) if a is not None]
    actors_b = [a for a in (shell_actors_b + cap_actors_b) if a is not None]
    all_caps = [a for a in (cap_actors_a + cap_actors_b) if a is not None]

    tf_a = vtkTransform()
    tf_b = vtkTransform()
    for a in actors_a:
        a.SetUserTransform(tf_a)
    for b in actors_b:
        b.SetUserTransform(tf_b)

    fov_deg = 30.0
    init_yaw = -28.0 * s_dir
    # 閉じた全脳の初期サイズは他の全動画と完全一致させる
    dist_closed = compute_standard_closed_distance(r_closed, fov_deg)

    sa_pts = sample_polys_pts([gm_shell_a, gm_cap_a] + wm_a_polys, limit_per_poly=2500)
    sb_pts = sample_polys_pts([gm_shell_b, gm_cap_b] + wm_b_polys, limit_per_poly=2500)

    def get_rotated_pair_pts(frac):
        ang = math.radians(float(open_deg) * float(frac))
        out = []
        if len(sa_pts) > 0:
            out.append(rodrigues_rotate_points(sa_pts, p_hinge, u_hinge, s_dir * ang))
        if len(sb_pts) > 0:
            out.append(rodrigues_rotate_points(sb_pts, p_hinge, u_hinge, -s_dir * ang))
        return np.vstack(out) if out else pts_gm

    open_pts = get_rotated_pair_pts(1.0)
    right_cam = normalize_vec(np.cross(u_hinge, v_open))
    proj_h = open_pts @ right_cam
    proj_v = open_pts @ u_hinge
    proj_d = open_pts @ v_open

    focal_closed = np.zeros(3, dtype=np.float64)
    focal_open = (
        0.5 * (float(proj_h.min()) + float(proj_h.max())) * right_cam
        + 0.5 * (float(proj_v.min()) + float(proj_v.max())) * u_hinge
        + 0.5 * (float(proj_d.min()) + float(proj_d.max())) * v_open
    )

    yaw_open_list = [0.0] if swing <= 1e-6 else [-swing, -0.5 * swing, 0.0, 0.5 * swing, swing]
    dist_open = compute_exact_camera_distance(
        open_pts, focal_open, v_open, u_hinge, yaw_open_list,
        fov_deg=fov_deg, margin=1.03, fallback_r=r_closed * 1.5,
    )

    # 開閉途中の見切れ防止は途中専用の滑らかなバンプ(sin(pi*frac))に分離し、全開時のサイズを一切落とさない
    mid_bump = 0.0
    for frac in (0.20, 0.35, 0.50, 0.65, 0.80):
        mid_pts = get_rotated_pair_pts(frac)
        mid_focal = focal_closed * (1.0 - frac) + focal_open * frac
        mid_yaw = init_yaw * (1.0 - frac)
        req_mid = compute_exact_camera_distance(
            mid_pts, mid_focal, v_open, u_hinge, [mid_yaw],
            fov_deg=fov_deg, margin=1.03, fallback_r=r_closed * 1.3,
        )
        interp_dist = dist_closed * (1.0 - frac) + dist_open * frac
        if req_mid > interp_dist:
            bump_needed = (req_mid - interp_dist) / math.sin(math.pi * frac)
            if bump_needed > mid_bump:
                mid_bump = bump_needed

    r_open = float(np.linalg.norm(open_pts - focal_open[None, :], axis=1).max())
    scene_size = max(2.0 * r_closed, 1.0)
    out_size = int(VIDEO_SIZE) + (int(VIDEO_SIZE) % 2)
    render_size = int(round(out_size * max(1.0, float(RENDER_SUPERSAMPLE))))
    render_size += render_size % 2

    renderer, render_window, ssao_active = setup_renderer_and_window(actors_a + actors_b, scene_size, render_size)

    camera = renderer.GetActiveCamera()
    camera.SetViewAngle(fov_deg)
    camera.SetViewUp(float(u_hinge[0]), float(u_hinge[1]), float(u_hinge[2]))
    clip_near = max(5.0, min(dist_closed, dist_open) * 0.18)
    clip_far = max(dist_closed, dist_open) + mid_bump + max(r_closed, r_open) * 2.5
    camera.SetClippingRange(clip_near, clip_far)

    n_frames = max(24, int(SPLIT_FRAMES))

    def set_hinge_transform(tf_obj, angle_deg):
        tf_obj.Identity()
        tf_obj.PostMultiply()
        if abs(angle_deg) > 1e-6:
            tf_obj.Translate(-float(p_hinge[0]), -float(p_hinge[1]), -float(p_hinge[2]))
            tf_obj.RotateWXYZ(float(angle_deg), float(u_hinge[0]), float(u_hinge[1]), float(u_hinge[2]))
            tf_obj.Translate(float(p_hinge[0]), float(p_hinge[1]), float(p_hinge[2]))
        tf_obj.Update()

    def update_frame(i):
        t = float(i) / float(n_frames)
        if t < 0.12:
            open_frac = 0.0
            yaw_deg = init_yaw
        elif t < 0.34:
            u = ease_in_out((t - 0.12) / 0.22)
            open_frac = u
            yaw_deg = init_yaw * (1.0 - u)
        elif t < 0.70:
            open_frac = 1.0
            v = (t - 0.34) / 0.36
            yaw_deg = swing * math.sin(2.0 * math.pi * v) if swing > 1e-6 else 0.0
        elif t < 0.90:
            u = ease_in_out((t - 0.70) / 0.20)
            open_frac = 1.0 - u
            yaw_deg = init_yaw * u
        else:
            open_frac = 0.0
            yaw_deg = init_yaw

        cur_angle = float(open_deg) * open_frac
        set_hinge_transform(tf_a, s_dir * cur_angle)
        set_hinge_transform(tf_b, -s_dir * cur_angle)

        cap_vis = 1 if open_frac >= 0.005 else 0
        for ca in all_caps:
            ca.SetVisibility(cap_vis)

        focal = focal_closed * (1.0 - open_frac) + focal_open * open_frac
        dist = (
            dist_closed * (1.0 - open_frac)
            + dist_open * open_frac
            + mid_bump * math.sin(math.pi * open_frac)
        )
        cam_dir = rodrigues_rotate(v_open, u_hinge, math.radians(yaw_deg))
        cam_pos = focal + cam_dir * dist

        camera.SetFocalPoint(float(focal[0]), float(focal[1]), float(focal[2]))
        camera.SetPosition(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))

    encode_mp4_and_gif(
        render_window, renderer, ssao_active, n_frames, update_frame,
        out_prefix + ".mp4", out_prefix + "_note.gif"
    )


def render_split_animation(
    gm_poly,
    wm_poly,
    is_two_tone,
    R_total,
    m0,
    out_prefix,
    normal,
    offset_mm=0.0,
    swing_deg=24.0,
    flip_cut=False,
):
    """
    全脳状態から片側が横へスライド退避して断面（灰白質・白質・脳室空洞）が露出し、
    スイング観察（または正面静止）後に再び閉じて全脳へ戻るシームレスループ動画・GIFを生成する。
    """
    polys = [gm_poly] + ([wm_poly] if wm_poly is not None else [])
    origin = compute_aligned_origin(polys, R_total, m0)
    gm_c = apply_rigid_transform(gm_poly, origin, R_total)
    wm_c = apply_rigid_transform(wm_poly, origin, R_total) if wm_poly is not None else None
    max_r = compute_max_radius([gm_c] + ([wm_c] if wm_c is not None else []))
    scene_size = max(2.0 * max_r, 1.0)

    n_orig = normalize_vec(normal)
    plane_origin = n_orig * float(offset_mm)
    n = -n_orig if flip_cut else n_orig

    swing = max(0.0, float(swing_deg))
    swing_label = f"スイング±{swing:.0f}°" if swing > 1e-6 else "正面静止ホールド"
    print(
        f"  -> スライド半割カット中 (法線={tuple(round(float(x), 3) for x in n)}, "
        f"オフセット={offset_mm:+.1f}mm, {swing_label})..."
    )
    gm_shell_a, gm_cap_a, gm_shell_b, gm_cap_b = clip_mesh_with_caps(gm_c, plane_origin, n, cap_offset_mm=0.0)

    shell_actors_a = [make_actor(gm_shell_a, GM_SHELL_COLOR if is_two_tone else WHOLE_BRAIN_COLOR, is_cap=False)]
    cap_actors_a = [make_actor(gm_cap_a, GM_CAP_COLOR if is_two_tone else WHOLE_BRAIN_COLOR, is_cap=True)]
    shell_actors_b = [make_actor(gm_shell_b, GM_SHELL_COLOR if is_two_tone else WHOLE_BRAIN_COLOR, is_cap=False)]
    cap_actors_b = [make_actor(gm_cap_b, GM_CAP_COLOR if is_two_tone else WHOLE_BRAIN_COLOR, is_cap=True)]

    if wm_c is not None:
        wm_shell_a, wm_cap_a, wm_shell_b, wm_cap_b = clip_mesh_with_caps(wm_c, plane_origin, n, cap_offset_mm=0.08)
        shell_actors_a.append(make_actor(wm_shell_a, WM_SHELL_COLOR, is_cap=False))
        cap_actors_a.append(make_actor(wm_cap_a, WM_CAP_COLOR, is_cap=True, polygon_offset=-2.0))
        shell_actors_b.append(make_actor(wm_shell_b, WM_SHELL_COLOR, is_cap=False))
        cap_actors_b.append(make_actor(wm_cap_b, WM_CAP_COLOR, is_cap=True, polygon_offset=-2.0))

    actors_a = [a for a in (shell_actors_a + cap_actors_a) if a is not None]
    actors_b = [a for a in (shell_actors_b + cap_actors_b) if a is not None]
    caps_a = [a for a in cap_actors_a if a is not None]
    caps_b = [a for a in cap_actors_b if a is not None]

    out_size = int(VIDEO_SIZE) + (int(VIDEO_SIZE) % 2)
    render_size = int(round(out_size * max(1.0, float(RENDER_SUPERSAMPLE))))
    render_size += render_size % 2

    renderer, render_window, ssao_active = setup_renderer_and_window(actors_a + actors_b, scene_size, render_size)

    front_dir = -n
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(front_dir, world_up))) > 0.92:
        world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    up_dir = normalize_vec(world_up - front_dir * float(np.dot(world_up, front_dir)))
    right_dir = normalize_vec(np.cross(up_dir, front_dir))

    slide_dir = normalize_vec(right_dir * 1.0 + front_dir * 0.20)
    slide_max_dist = max_r * 2.8

    fov_deg = 30.0
    dist = compute_standard_closed_distance(max_r, fov_deg)

    camera = renderer.GetActiveCamera()
    camera.SetViewAngle(fov_deg)
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    camera.SetViewUp(float(up_dir[0]), float(up_dir[1]), float(up_dir[2]))
    camera.SetClippingRange(max(1.0, dist - max_r * 1.8), dist + max_r * 3.5)

    n_frames = max(24, int(SPLIT_FRAMES))
    init_yaw = -26.0

    def update_frame(i):
        t = float(i) / float(n_frames)
        if t < 0.12:
            slide_frac = 0.0
            yaw_deg = init_yaw
            show_b = True
        elif t < 0.30:
            u = ease_in_out((t - 0.12) / 0.18)
            slide_frac = u
            yaw_deg = init_yaw * (1.0 - u)
            show_b = True
        elif t < 0.72:
            slide_frac = 1.0
            v = (t - 0.30) / 0.42
            yaw_deg = swing * math.sin(2.0 * math.pi * v) if swing > 1e-6 else 0.0
            show_b = False
        elif t < 0.90:
            u = ease_in_out((t - 0.72) / 0.18)
            slide_frac = 1.0 - u
            yaw_deg = init_yaw * u
            show_b = True
        else:
            slide_frac = 0.0
            yaw_deg = init_yaw
            show_b = True

        shift = slide_dir * (slide_max_dist * slide_frac)
        is_open = slide_frac >= 0.005

        for ca in caps_a:
            ca.SetVisibility(1 if is_open else 0)
        for ab in actors_b:
            vis = 1 if (show_b and (ab not in caps_b or is_open)) else 0
            ab.SetVisibility(vis)
            ab.SetPosition(float(shift[0]), float(shift[1]), float(shift[2]))

        cam_dir = rodrigues_rotate(front_dir, up_dir, math.radians(yaw_deg))
        cam_pos = cam_dir * dist
        camera.SetPosition(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))

    encode_mp4_and_gif(
        render_window, renderer, ssao_active, n_frames, update_frame,
        out_prefix + ".mp4", out_prefix + "_note.gif"
    )


def main():
    preset_names = list(PRESET_CONFIG.keys())
    parser = argparse.ArgumentParser(
        description="生成済みSTLから左右傾き自動補正済みの回転・仏壇開き・観音開き・半割断面MP4/note用GIFを作成"
    )
    parser.add_argument("--case_dir", required=True, help="症例のSTL出力ディレクトリ (例: output/case01)")
    parser.add_argument(
        "--presets",
        nargs="+",
        default=["cerebellum_spin", "coronal_doors", "scp_oblique_doors"],
        help=f"作成するプリセット名（複数指定可、または all）。一覧: {', '.join(preset_names)}",
    )
    parser.add_argument("--out_dir", default=None, help="動画出力先（省略時は <case_dir>/videos）")
    parser.add_argument("--no_auto_level", action="store_true", help="正中矢状面による左右傾き自動補正を無効化")
    parser.add_argument("--roll_deg", type=float, default=0.0, help="左右傾きの追加微調整 [度]")
    parser.add_argument("--yaw_deg", type=float, default=0.0, help="左右首振りの追加微調整 [度]")
    parser.add_argument("--tilt_deg", type=float, default=None, help="cerebellum_spin等の前傾角度を上書き [度]")
    parser.add_argument("--elevation_deg", type=float, default=None, help="水平回転のカメラ仰角を上書き [度]")
    parser.add_argument("--offset_mm", type=float, default=None, help="断面の位置オフセットを上書き [mm]")
    parser.add_argument("--open_deg", type=float, default=None, help="仏壇開き/観音開きの開き角度を上書き [度]")
    parser.add_argument("--swing_deg", type=float, default=None, help="断面露出後の左右スイング角を上書き [度]（0で静止）")
    parser.add_argument("--no_swing", action="store_true", help="断面露出後の左右スイングをOFFにし正面で静止ホールドする")
    parser.add_argument("--flip_cut", action="store_true", help="残す側/扉側（または蝶番側）を反転する")
    args = parser.parse_args()

    selected = preset_names if "all" in args.presets else args.presets
    for p in selected:
        if p not in PRESET_CONFIG:
            raise ValueError(f"不明なプリセット名です: {p}（選択可能: {', '.join(preset_names)}, all）")

    out_dir = args.out_dir or os.path.join(args.case_dir, "videos")
    os.makedirs(out_dir, exist_ok=True)

    print(f"=== カスタム動画・GIF生成開始: {args.case_dir} ===")
    print(f"  出力先   : {out_dir}")
    print(f"  対象動画 : {', '.join(selected)}")

    if AUTO_LEVEL_HEAD and not args.no_auto_level:
        R_align, m0 = estimate_midline_alignment(args.case_dir)
    else:
        R_align, m0 = np.eye(3, dtype=np.float64), None
        print("  [傾き自動補正] 無効化されています。")

    R_total = rot_z_mat(args.yaw_deg) @ rot_y_mat(args.roll_deg) @ R_align

    whole_cache = None
    split_cache = None

    for idx, name in enumerate(selected, 1):
        cfg = PRESET_CONFIG[name]
        mode = cfg["mode"]
        print(f"\n[{idx}/{len(selected)}] プリセット実行中: {name}")

        is_cut_mode = mode in ("split", "hinge", "doors")
        swing = (
            0.0
            if args.no_swing
            else (
                max(0.0, float(args.swing_deg))
                if args.swing_deg is not None
                else float(cfg.get("swing_deg", 0.0))
            )
        )

        suffix = ""
        if is_cut_mode and args.flip_cut:
            suffix += "_flipped"
        if is_cut_mode and swing <= 1e-6:
            suffix += "_static"
        out_prefix = os.path.join(out_dir, name + suffix)

        if mode == "spin_horizontal":
            if whole_cache is None:
                whole_cache = load_whole_brain_poly(args.case_dir)
            tilt = args.tilt_deg if args.tilt_deg is not None else cfg["tilt_x_deg"]
            elev = args.elevation_deg if args.elevation_deg is not None else cfg["elevation_deg"]
            render_spin_horizontal(
                whole_cache,
                R_total,
                m0,
                out_prefix,
                tilt_x_deg=tilt,
                elevation_deg=elev,
                start_azimuth_deg=cfg["start_azimuth_deg"],
            )
        elif mode == "spin_vertical":
            if whole_cache is None:
                whole_cache = load_whole_brain_poly(args.case_dir)
            render_spin_vertical(
                whole_cache,
                R_total,
                m0,
                out_prefix,
                azimuth_offset_deg=cfg["azimuth_offset_deg"],
            )
        elif mode == "doors":
            if split_cache is None:
                split_cache = load_split_polys(args.case_dir)
            gm_poly, wm_poly, is_two_tone = split_cache
            off = args.offset_mm if args.offset_mm is not None else cfg["offset_mm"]
            od = args.open_deg if args.open_deg is not None else cfg["open_deg"]
            render_double_doors_animation(
                gm_poly,
                wm_poly,
                is_two_tone,
                R_total,
                m0,
                out_prefix,
                normal=cfg["normal"],
                offset_mm=off,
                open_deg=od,
                swing_deg=swing,
                flip_cut=args.flip_cut,
            )
        elif mode == "hinge":
            if split_cache is None:
                split_cache = load_split_polys(args.case_dir)
            gm_poly, wm_poly, is_two_tone = split_cache
            off = args.offset_mm if args.offset_mm is not None else cfg["offset_mm"]
            od = args.open_deg if args.open_deg is not None else cfg["open_deg"]
            render_hinge_animation(
                gm_poly,
                wm_poly,
                is_two_tone,
                R_total,
                m0,
                out_prefix,
                normal=cfg["normal"],
                offset_mm=off,
                open_deg=od,
                swing_deg=swing,
                flip_cut=args.flip_cut,
            )
        elif mode == "split":
            if split_cache is None:
                split_cache = load_split_polys(args.case_dir)
            gm_poly, wm_poly, is_two_tone = split_cache
            off = args.offset_mm if args.offset_mm is not None else cfg["offset_mm"]
            render_split_animation(
                gm_poly,
                wm_poly,
                is_two_tone,
                R_total,
                m0,
                out_prefix,
                normal=cfg["normal"],
                offset_mm=off,
                swing_deg=swing,
                flip_cut=args.flip_cut,
            )
        gc.collect()

    print(f"\n=== 完了: {out_dir} ===")


if __name__ == "__main__":
    main()