#!/usr/bin/env python3
import argparse
import gc
import math
import os
import re
import subprocess
import tempfile

# VTKインポート前にOSMesaオフスクリーン描画を固定（ヘッドレスDockerでのEGLエラー防止）
os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkOSOpenGLRenderWindow")

import matplotlib
import nibabel as nib
import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw, ImageFont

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
    vtkStripper,
    vtkTriangleFilter,
    vtkTubeFilter,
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
# 【調整パラメータ】見た目・タイミング・4視点設定
# ==============================================================================
AUTO_LEVEL_HEAD = True                   # True: 初回時点の大脳縦裂から左右傾き(ロール)・首振り(ヨー)を自動補正

# 見た目（色・背景）
VIDEO_BG_COLOR = (1.0, 1.0, 1.0)         # 背景色（純白: (1,1,1)）
WHOLE_BRAIN_COLOR = (0.76, 0.78, 0.80)   # 外観ビューのライトグレー
GM_SHELL_COLOR = (0.70, 0.72, 0.75)      # 断面ビューの灰白質（外形）
GM_CAP_COLOR = (0.60, 0.62, 0.66)        # 断面ビューの灰白質（断面キャップ）
WM_SHELL_COLOR = (0.93, 0.92, 0.89)      # 断面ビューの白質（外形）
WM_CAP_COLOR = (0.94, 0.93, 0.90)        # 断面ビューの白質（断面キャップ）

# 初回ゴーストの色設定
GHOST_LINE_COLOR_RGB = (45, 118, 220)    # 初回輪郭線（鮮やかなブルー）
GHOST_FILL_COLOR_RGB = (115, 175, 245)   # 外周萎縮差分ベール（淡い水色）
GHOST_FILL_ALPHA = 0.36                  # 外周萎縮差分ベールの濃さ (0.0〜1.0)
GHOST_TUBE_RADIUS_MM = 0.50              # 断面上の初回輪郭チューブ半径 [mm]

# 動画・タイミング設定
VIDEO_FPS = 24
HOLD_SEC = 1.6                           # 各時点の静止表示時間 [秒]
FINAL_HOLD_SEC = 2.2                     # 最終時点の静止表示時間 [秒]
FADE_SEC = 0.60                          # 時点間のクロスフェード時間 [秒]
LOOP_RESET_SEC = 0.50                    # 最終時点→初回へ戻る際の背景フェード区切り [秒]（0で無効）

SINGLE_PANEL_SIZE = 720                  # 単画面MP4の1辺サイズ [px]
GRID_PANEL_SIZE = 480                    # 2×2グリッド時の1パネルサイズ [px]（全体 964×964）
GRID_FOOTER_H = 112                      # 2×2グリッド下部のタイムライン帯高さ [px]
SINGLE_FOOTER_H = 92                     # 単画面下部のタイムライン帯高さ [px]
RENDER_SUPERSAMPLE = 1.2                 # レンダリング時のスーパーサンプリング倍率
ENABLE_SSAO = True

# note用GIF設定（3.0MB以下へ自動最適化）
GIF_SINGLE_SIZE = 480
GIF_GRID_SIZE = 560
GIF_FPS = 12
GIF_MAX_COLORS = 48
GIF_TARGET_MAX_MB = 3.0

# 4視点のデフォルト定義（上から順に 左上・右上・左下・右下 へ配置）
DEFAULT_VIEWS = [
    {
        "id": "cerebellum_post",
        "title": "Cerebellum (Posterior)",
        "kind": "whole",
        "tilt_x_deg": 22.0,              # 前傾お辞儀で小脳・脳幹を正面に持ち上げる
        "azimuth_deg": 180.0,            # 後方正面
        "elevation_deg": -6.0,           # わずかに見上げ
    },
    {
        "id": "coronal_cut",
        "title": "Coronal Section (GM/WM)",
        "kind": "cut",
        "normal": (0.0, 1.0, 0.0),       # 残す側(+Y=後方) → 臨床MRI冠状断と左右一致
        "offset_mm": 8.0,                # 中心より後方+8mm（海馬・側脳室下角・脳幹・小脳前部）
    },
    {
        "id": "sagittal_cut",
        "title": "Mid-Sagittal (GM/WM)",
        "kind": "cut",
        "normal": (1.0, 0.0, 0.0),       # 正中矢状断（脳梁・脳幹・小脳虫部・第4脳室）
        "offset_mm": 0.0,
    },
    {
        "id": "whole_oblique",
        "title": "Whole Brain (Oblique)",
        "kind": "whole",
        "tilt_x_deg": 0.0,
        "azimuth_deg": -35.0,            # 前斜め上から大脳全体の脳溝拡大・体積減少を一望
        "elevation_deg": 22.0,
    },
]
# ==============================================================================

RAS2LPS = np.diag([-1.0, -1.0, 1.0, 1.0])
AGE_PATTERN = re.compile(r"^(.+?)_(\d+(?:\.\d+)?)y(?:(\d+)m)?$", re.IGNORECASE)


def parse_case_name(case_name):
    """
    '<患者ID>_<疾患名>_<年齢>' 形式から (patient_group, age_years, age_label) を抽出する。
    例:
      0001_PLAN_05y      -> ('0001_PLAN', 5.0, '5y')
      0001_PLAN_05y06m   -> ('0001_PLAN', 5.5, '5y 6m')
      0001_PLAN_05.5y    -> ('0001_PLAN', 5.5, '5.5y')
    該当しない場合は (None, None, None) を返す。
    """
    m = AGE_PATTERN.match(case_name)
    if not m:
        return None, None, None
    group = m.group(1)
    y_str = m.group(2)
    m_str = m.group(3)
    y_val = float(y_str)
    m_val = int(m_str) if m_str is not None else 0
    total_years = y_val + (m_val / 12.0)

    if m_str is not None and m_val > 0:
        label = f"{int(round(y_val))}y {m_val}m"
    elif abs(y_val - round(y_val)) < 1e-6:
        label = f"{int(round(y_val))}y"
    else:
        label = f"{y_val:g}y"
    return group, total_years, label


def format_elapsed_label(delta_years):
    if abs(delta_years) < 0.05:
        return "0y"
    return f"+{delta_years:.1f}y"


def load_font(size, bold=False, mono=False):
    """matplotlib同梱のDejaVuフォントを確実に読み込む（OSフォント依存ゼロ）"""
    ttf_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    if mono:
        candidates = ["DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf"] if bold else ["DejaVuSansMono.ttf"]
    elif bold:
        candidates = ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"]
    else:
        candidates = ["DejaVuSans.ttf"]

    for fname in candidates:
        path = os.path.join(ttf_dir, fname)
        if os.path.exists(path):
            return ImageFont.truetype(path, int(size))
    return ImageFont.load_default()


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


def ease_in_out(t):
    t = max(0.0, min(1.0, float(t)))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def nib_to_sitk_lps(nib_img, dtype=np.float32):
    """NiBabel画像（RAS）をgenerate_stls.pyと同一のLPS座標系SimpleITK画像へ変換"""
    data = np.asarray(nib_img.dataobj, dtype=dtype)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise RuntimeError(f"3Dボリュームではありません: shape={data.shape}")

    lps_affine = RAS2LPS @ nib_img.affine.astype(np.float64)
    spacing = np.linalg.norm(lps_affine[:3, :3], axis=0)
    direction = lps_affine[:3, :3] / spacing[np.newaxis, :]
    origin = lps_affine[:3, 3]

    sitk_img = sitk.GetImageFromArray(np.ascontiguousarray(data.transpose(2, 1, 0)))
    sitk_img.SetSpacing(spacing.tolist())
    sitk_img.SetDirection(direction.flatten().tolist())
    sitk_img.SetOrigin(origin.tolist())
    return sitk_img


def resample_to_ref(img, ref_img, interp=sitk.sitkNearestNeighbor, pixel_type=sitk.sitkUInt8):
    same_geom = (
        img.GetSize() == ref_img.GetSize()
        and np.allclose(img.GetSpacing(), ref_img.GetSpacing(), atol=1e-4)
        and np.allclose(img.GetOrigin(), ref_img.GetOrigin(), atol=1e-3)
        and np.allclose(img.GetDirection(), ref_img.GetDirection(), atol=1e-4)
    )
    if same_geom:
        return sitk.Cast(img, pixel_type)
    return sitk.Resample(img, ref_img, sitk.Transform(), interp, 0, pixel_type)


def pick_existing(base_dir, candidates):
    for rel in candidates:
        full = os.path.join(base_dir, rel)
        if os.path.exists(full):
            return full
    return None


def extract_euler_mov_to_fix(euler_tf):
    """
    SimpleITKのFixed->Moving剛体変換(Euler3DTransform)から、Moving頂点->Fixed空間へ写す
    剛体変換 (R_inv, b_inv) と並進距離 shift_mm を厳密算出する（p_fixed = R_inv @ p_moving + b_inv）。
    """
    if isinstance(euler_tf, sitk.Euler3DTransform):
        R_fwd = np.array(euler_tf.GetMatrix(), dtype=np.float64).reshape(3, 3)
        c_fwd = np.array(euler_tf.GetCenter(), dtype=np.float64)
        t_fwd = np.array(euler_tf.GetTranslation(), dtype=np.float64)
        R_inv = R_fwd.T
        b_inv = c_fwd - (R_inv @ (c_fwd + t_fwd))
        shift_mm = float(np.linalg.norm(t_fwd))
        return R_inv, b_inv, shift_mm

    # 基底Transform/CompositeTransformへのフォールバック
    inv_tf = euler_tf.GetInverse()
    b = np.array(inv_tf.TransformPoint((0.0, 0.0, 0.0)), dtype=np.float64)
    ex = np.array(inv_tf.TransformPoint((1.0, 0.0, 0.0)), dtype=np.float64) - b
    ey = np.array(inv_tf.TransformPoint((0.0, 1.0, 0.0)), dtype=np.float64) - b
    ez = np.array(inv_tf.TransformPoint((0.0, 0.0, 1.0)), dtype=np.float64) - b
    R = np.column_stack([ex, ey, ez])
    return R, b, float(np.linalg.norm(b))


def _execute_euler_reg(fixed_img, moving_img, fixed_mask, init_mode):
    init_tf = sitk.CenteredTransformInitializer(
        fixed_img,
        moving_img,
        sitk.Euler3DTransform(),
        init_mode,
    )

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.06, 42)
    if fixed_mask is not None:
        reg.SetMetricFixedMask(fixed_mask)
    reg.SetInterpolator(sitk.sitkLinear)

    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0,
        minStep=1e-3,
        numberOfIterations=250,
        relaxationFactor=0.5,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init_tf, inPlace=True)

    # inPlace=True により init_tf (Euler3DTransform) 自体へ最適化結果が書き込まれる
    reg.Execute(fixed_img, moving_img)
    R_m2f, b_m2f, shift_mm = extract_euler_mov_to_fix(init_tf)
    trace_val = max(-1.0, min(1.0, (float(np.trace(R_m2f)) - 1.0) * 0.5))
    rot_deg = math.degrees(math.acos(trace_val))
    metric = float(reg.GetMetricValue())
    return R_m2f, b_m2f, rot_deg, shift_mm, metric


def register_rigid_t1(fixed_fs_dir, moving_fs_dir):
    """
    初回(fixed)とフォロー(moving)のFastSurfer T1.mgzを6自由度剛体変換(スケール1.0固定)で位置合わせし、
    moving STL座標 -> fixed STL座標 の剛体変換 (R, b) を返す。
    """
    t1_cands = ["mri/T1.mgz", "mri/orig_nu.mgz", "mri/nu.mgz", "mri/brainmask.mgz", "mri/orig.mgz"]
    fix_t1_path = pick_existing(fixed_fs_dir, t1_cands) if fixed_fs_dir else None
    mov_t1_path = pick_existing(moving_fs_dir, t1_cands) if moving_fs_dir else None
    if not (fix_t1_path and mov_t1_path):
        return None, None, "T1画像なし"

    fixed_img = nib_to_sitk_lps(nib.load(fix_t1_path), dtype=np.float32)
    moving_img = nib_to_sitk_lps(nib.load(mov_t1_path), dtype=np.float32)

    # brainmaskがあれば+10mm膨張マスクを作成（顎や首の動きに引っ張られず頭蓋内+内板基準で合わせる）
    fixed_mask = None
    bm_path = pick_existing(fixed_fs_dir, ["mri/brainmask.mgz"])
    if bm_path:
        bm_raw = nib_to_sitk_lps(nib.load(bm_path), dtype=np.float32)
        bm_bin = resample_to_ref(sitk.Cast(bm_raw > 0, sitk.sitkUInt8), fixed_img, sitk.sitkNearestNeighbor, sitk.sitkUInt8)
        if sitk.GetArrayViewFromImage(bm_bin).max() > 0:
            dist = sitk.SignedMaurerDistanceMap(bm_bin, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
            fixed_mask = sitk.Cast(dist >= -10.0, sitk.sitkUInt8)

    # 撮像FOV差に強い輝度重心(MOMENTS)で試行し、例外や極端な回転発散時はGEOMETRYへ自動フォールバック
    try:
        R_m2f, b_m2f, rot_deg, shift_mm, metric = _execute_euler_reg(
            fixed_img, moving_img, fixed_mask, sitk.CenteredTransformInitializerFilter.MOMENTS
        )
        mode_tag = "MOMENTS"
        if rot_deg > 45.0:
            raise RuntimeError(f"MOMENTS初期化で異常回転({rot_deg:.1f}°)を検出")
    except Exception:
        R_m2f, b_m2f, rot_deg, shift_mm, metric = _execute_euler_reg(
            fixed_img, moving_img, fixed_mask, sitk.CenteredTransformInitializerFilter.GEOMETRY
        )
        mode_tag = "GEOMETRY"

    warn = " [警告: 回転大・要目視確認]" if rot_deg > 35.0 else ""
    info = f"Rigid(T1/{mode_tag}): 回転={rot_deg:.2f}°, 並進={shift_mm:.2f}mm, metric={metric:.4f}{warn}"
    return R_m2f, b_m2f, info


def read_stl(filepath):
    reader = vtkSTLReader()
    reader.SetFileName(filepath)
    reader.Update()
    poly = reader.GetOutput()
    if poly is None or poly.GetNumberOfCells() == 0:
        raise RuntimeError(f"STLの読み込みに失敗しました（空メッシュ）: {filepath}")
    return poly


def apply_rigid_matrix(poly, R, t):
    """p' = R @ p + t の剛体変換を適用（det=+1 のため反転なし）"""
    if poly is None:
        return None
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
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
        if p is None or p.GetNumberOfPoints() == 0:
            continue
        b = p.GetBounds()
        mins = np.minimum(mins, [b[0], b[2], b[4]])
        maxs = np.maximum(maxs, [b[1], b[3], b[5]])
    return 0.5 * (mins + maxs), mins, maxs


def compute_max_radius(polys):
    max_r = 1.0
    for p in polys:
        if p is None or p.GetNumberOfPoints() == 0:
            continue
        pts = numpy_support.vtk_to_numpy(p.GetPoints().GetData()).astype(np.float64)
        if len(pts) > 0:
            r = float(np.linalg.norm(pts, axis=1).max())
            if r > max_r:
                max_r = r
    return max_r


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


def estimate_midline_alignment(case_dir):
    """初回時点のlh_pial.stl / rh_pial.stlから大脳縦裂（正中矢状面）を検出し水平補正行列を返す"""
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
    print(f"  [傾き自動補正] 初回正中矢状面を検出 -> ロール {roll_deg:+.1f}°, ヨー {yaw_deg:+.1f}° を全時点共通で補正")
    return R_align, m0


def compute_aligned_origin(polys, R_align, m0):
    c_box, _, _ = compute_combined_bounds(polys)
    if m0 is None:
        return c_box
    x_anat, y_anat, z_anat = R_align[0], R_align[1], R_align[2]
    return (
        float(np.dot(m0, x_anat)) * x_anat
        + float(np.dot(c_box, y_anat)) * y_anat
        + float(np.dot(c_box, z_anat)) * z_anat
    )


def load_case_meshes(case_dir):
    """症例フォルダから外観用・2色断面用・脳室空洞(ゴースト輪郭用)STLを読み込む"""
    whole_path = os.path.join(case_dir, "WholeBrain_Combined.stl")
    if os.path.exists(whole_path):
        whole_poly = ensure_point_normals(read_stl(whole_path))
    else:
        cands = ["lh_pial.stl", "rh_pial.stl", "AutoBrain_ALL_Combined.stl", os.path.join("parts", "AutoBrain_CorpusCallosum.stl")]
        parts = [read_stl(os.path.join(case_dir, r)) for r in cands if os.path.exists(os.path.join(case_dir, r))]
        if not parts:
            raise FileNotFoundError(f"STLが見つかりません: {case_dir}")
        app = vtkAppendPolyData()
        for p in parts:
            app.AddInputData(p)
        app.Update()
        whole_poly = ensure_point_normals(app.GetOutput())

    gm_path = os.path.join(case_dir, "cut_models", "CutReady_GrayMatter.stl")
    wm_path = os.path.join(case_dir, "cut_models", "CutReady_WhiteMatter.stl")
    hollow_path = os.path.join(case_dir, "cut_models", "CutReady_WholeBrain_HollowVentricles.stl")

    if os.path.exists(gm_path) and os.path.exists(wm_path):
        gm_poly = read_stl(gm_path)
        wm_poly = read_stl(wm_path)
        is_two_tone = True
    elif os.path.exists(hollow_path):
        gm_poly = read_stl(hollow_path)
        wm_poly = None
        is_two_tone = False
    else:
        gm_poly = whole_poly
        wm_poly = None
        is_two_tone = False

    hollow_poly = read_stl(hollow_path) if os.path.exists(hollow_path) else whole_poly
    return {
        "whole": whole_poly,
        "gm": gm_poly,
        "wm": wm_poly,
        "hollow": hollow_poly,
        "is_two_tone": is_two_tone,
    }


def align_cap_normals(cap_poly, desired_normal):
    """断面キャップを純粋三角形サニタイズし、巻き順と法線をdesired_normalへ揃える"""
    mesh = sanitize_triangles(cap_poly)
    if mesh is None:
        return None

    pts = numpy_support.vtk_to_numpy(mesh.GetPoints().GetData()).astype(np.float64)
    polys_vtk = mesh.GetPolys()
    conn = numpy_support.vtk_to_numpy(polys_vtk.GetConnectivityArray())
    offs = numpy_support.vtk_to_numpy(polys_vtk.GetOffsetsArray())
    if len(conn) > 0 and np.all(np.diff(offs) == 3):
        tris = conn.reshape(-1, 3)
        area_normal = np.sum(np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]]), axis=0)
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


def clip_half_with_cap(poly, plane_origin, plane_normal, cap_offset_mm=0.0):
    """平面でA側(dot>=0)のシェルと閉じた断面キャップのみを安全に抽出"""
    if poly is None or poly.GetNumberOfPolys() == 0:
        return None, None
    n = normalize_vec(plane_normal)
    p0 = np.asarray(plane_origin, dtype=np.float64)

    # 点・線および不要属性を遮断してPolysのみを渡す（VTK配列範囲外参照の根本防止）
    clean_in = vtkPolyData()
    clean_in.SetPoints(poly.GetPoints())
    clean_in.SetPolys(poly.GetPolys())

    plane = vtkPlane()
    plane.SetOrigin(float(p0[0]), float(p0[1]), float(p0[2]))
    plane.SetNormal(float(n[0]), float(n[1]), float(n[2]))

    clipper = vtkClipPolyData()
    clipper.SetInputData(clean_in)
    clipper.SetClipFunction(plane)
    clipper.Update()
    shell = ensure_point_normals(clipper.GetOutput())

    cutter = vtkCutter()
    cutter.SetInputData(clean_in)
    cutter.SetCutFunction(plane)
    cutter.Update()
    contour = cutter.GetOutput()

    cap = None
    if contour is not None and contour.GetNumberOfCells() > 0:
        triangulator = vtkContourTriangulator()
        triangulator.SetInputData(contour)
        triangulator.Update()
        raw_cap = triangulator.GetOutput()
        if raw_cap is not None and raw_cap.GetNumberOfPolys() > 0:
            cap = align_cap_normals(raw_cap, -n)
            if cap is not None and abs(cap_offset_mm) > 1e-6:
                off = (-n) * float(cap_offset_mm)
                cap = translate_poly(cap, off[0], off[1], off[2])
    return shell, cap


def build_cut_ghost_contour_tube(hollow_poly_t0, plane_origin, plane_normal):
    """初回(T0)の脳室くり抜き全脳メッシュから、切断面上の外周＋脳室壁の3D基準輪郭チューブを生成"""
    if hollow_poly_t0 is None or hollow_poly_t0.GetNumberOfPolys() == 0:
        return None
    n = normalize_vec(plane_normal)
    p0 = np.asarray(plane_origin, dtype=np.float64)

    clean_in = vtkPolyData()
    clean_in.SetPoints(hollow_poly_t0.GetPoints())
    clean_in.SetPolys(hollow_poly_t0.GetPolys())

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

    # 重複点・極小縮退線分を除去してから連結ストリップ化（TubeFilterのゼロ長異常を防止）
    clean_line = vtkCleanPolyData()
    clean_line.SetInputData(contour)
    clean_line.PointMergingOn()
    clean_line.SetTolerance(1e-4)
    clean_line.ConvertLinesToPointsOff()
    clean_line.Update()
    cleaned_contour = clean_line.GetOutput()
    if cleaned_contour is None or cleaned_contour.GetNumberOfLines() == 0:
        return None

    stripper = vtkStripper()
    stripper.SetInputData(cleaned_contour)
    stripper.JoinContiguousSegmentsOn()
    stripper.Update()

    tube = vtkTubeFilter()
    tube.SetInputData(stripper.GetOutput())
    tube.SetRadius(float(GHOST_TUBE_RADIUS_MM))
    tube.SetNumberOfSides(8)
    tube.CappingOn()
    tube.Update()
    out = tube.GetOutput()
    if out is None or out.GetNumberOfPolys() == 0:
        return None

    shift = (-n) * 0.25
    return translate_poly(out, shift[0], shift[1], shift[2])


def make_actor(poly, color, is_cap=False, is_ghost_line=False, polygon_offset=0.0):
    if poly is None or poly.GetNumberOfCells() == 0:
        return None
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.ScalarVisibilityOff()
    if abs(polygon_offset) > 1e-6:
        mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(float(polygon_offset), float(polygon_offset))

    actor = vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*color)
    if is_ghost_line:
        prop.SetAmbient(0.85)
        prop.SetDiffuse(0.15)
        prop.SetSpecular(0.0)
        prop.BackfaceCullingOff()
    elif is_cap:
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


def render_static_frame(actors, cam_pos, cam_focal, cam_up, scene_size, out_size):
    """指定アクター群をOSMesaオフスクリーン描画し、(out_size, out_size, 3) のuint8 RGB画像を返す"""
    vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()
    render_size = int(round(out_size * max(1.0, float(RENDER_SUPERSAMPLE))))
    render_size += render_size % 2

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
        except Exception:
            ssao_active = False

    dist = float(np.linalg.norm(np.asarray(cam_pos) - np.asarray(cam_focal)))
    max_r = scene_size * 0.5
    camera = renderer.GetActiveCamera()
    camera.SetViewAngle(30.0)
    camera.SetFocalPoint(float(cam_focal[0]), float(cam_focal[1]), float(cam_focal[2]))
    camera.SetPosition(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
    camera.SetViewUp(float(cam_up[0]), float(cam_up[1]), float(cam_up[2]))
    camera.SetClippingRange(max(1.0, dist - max_r * 1.8), dist + max_r * 2.5)

    w2i = vtkWindowToImageFilter()
    w2i.SetInput(render_window)
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()

    def grab():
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

    try:
        frame = grab()
        if ssao_active and float(frame.std()) < 1.0:
            renderer.SetPass(None)
            frame = grab()
    except Exception:
        if ssao_active:
            renderer.SetPass(None)
            frame = grab()
        else:
            raise
    finally:
        render_window.Finalize()

    if frame.shape[0] != out_size or frame.shape[1] != out_size:
        frame = np.asarray(Image.fromarray(frame).resize((out_size, out_size), Image.Resampling.LANCZOS), dtype=np.uint8)
    return frame


def compute_foreground_mask(rgb_img):
    bg = np.array([int(round(c * 255)) for c in VIDEO_BG_COLOR], dtype=np.int16)
    diff = np.max(np.abs(rgb_img.astype(np.int16) - bg[None, None, :]), axis=2)
    return diff > 5


def binary_erode_3x3(mask):
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        p[0:-2, 0:-2] & p[0:-2, 1:-1] & p[0:-2, 2:]
        & p[1:-1, 0:-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
        & p[2:, 0:-2] & p[2:, 1:-1] & p[2:, 2:]
    )


def apply_2d_ghost_silhouette(rgb_img, mask_t0, outline_t0, draw_outline_over_fg=False):
    """
    初回(T0)には存在したが現在時点で縮んで背景になった領域(mask_t0 & ~mask_cur)を
    薄いブルーのベールで塗り、さらにT0外周輪郭線を描画して萎縮量を直感的に可視化する。
    """
    out = rgb_img.astype(np.float32).copy()
    mask_cur = compute_foreground_mask(rgb_img)

    lost_area = mask_t0 & (~mask_cur)
    if np.any(lost_area):
        fill_col = np.array(GHOST_FILL_COLOR_RGB, dtype=np.float32)
        a = float(GHOST_FILL_ALPHA)
        out[lost_area] = out[lost_area] * (1.0 - a) + fill_col * a

    line_col = np.array(GHOST_LINE_COLOR_RGB, dtype=np.float32)
    line_out = outline_t0 & (~mask_cur)
    if np.any(line_out):
        out[line_out] = out[line_out] * 0.20 + line_col * 0.80
    if draw_outline_over_fg:
        line_in = outline_t0 & mask_cur
        if np.any(line_in):
            out[line_in] = out[line_in] * 0.72 + line_col * 0.28

    return np.clip(out, 0, 255).astype(np.uint8)


def render_view_keyframes(view_cfg, aligned_timepoints, global_max_r, panel_size, enable_ghost):
    """1つの視点について、全時点(k=0..N-1)の静止キーフレーム(panel_size x panel_size)を生成する。"""
    kind = view_cfg["kind"]
    fov_deg = 30.0
    dist = (global_max_r / math.sin(math.radians(fov_deg * 0.5))) * 1.16
    scene_size = max(2.0 * global_max_r, 1.0)
    ghost_col_f = tuple(c / 255.0 for c in GHOST_LINE_COLOR_RGB)

    frames = []
    mask_t0 = None
    outline_t0 = None

    if kind == "whole":
        tilt_deg = float(view_cfg.get("tilt_x_deg", 0.0))
        az_rad = math.radians(float(view_cfg.get("azimuth_deg", 0.0)))
        el_rad = math.radians(float(view_cfg.get("elevation_deg", 16.0)))
        R_tilt = rot_x_mat(tilt_deg)
        r_horiz = dist * math.cos(el_rad)
        cam_pos = (r_horiz * math.sin(az_rad), -r_horiz * math.cos(az_rad), dist * math.sin(el_rad))
        cam_up = (0.0, 0.0, 1.0)

        for k, tp in enumerate(aligned_timepoints):
            poly = apply_rigid_matrix(tp["whole"], R_tilt, np.zeros(3)) if abs(tilt_deg) > 1e-6 else tp["whole"]
            actor = make_actor(poly, WHOLE_BRAIN_COLOR, is_cap=False)
            img = render_static_frame([actor], cam_pos, (0.0, 0.0, 0.0), cam_up, scene_size, panel_size)

            if k == 0:
                mask_t0 = compute_foreground_mask(img)
                er1 = binary_erode_3x3(mask_t0)
                er2 = binary_erode_3x3(er1)
                outline_t0 = mask_t0 & (~er2)
            elif enable_ghost and mask_t0 is not None:
                img = apply_2d_ghost_silhouette(img, mask_t0, outline_t0, draw_outline_over_fg=True)
            frames.append(img)

    elif kind == "cut":
        n = normalize_vec(view_cfg["normal"])
        off_mm = float(view_cfg.get("offset_mm", 0.0))
        plane_origin = n * off_mm
        front_dir = -n

        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(front_dir, world_up))) > 0.92:
            world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        up_dir = normalize_vec(world_up - front_dir * float(np.dot(world_up, front_dir)))
        cam_pos = front_dir * dist

        ghost_tube_poly = None
        if enable_ghost:
            ghost_tube_poly = build_cut_ghost_contour_tube(aligned_timepoints[0]["hollow"], plane_origin, n)

        for k, tp in enumerate(aligned_timepoints):
            is_tt = tp["is_two_tone"]
            gm_shell, gm_cap = clip_half_with_cap(tp["gm"], plane_origin, n, cap_offset_mm=0.0)
            actors = [
                make_actor(gm_shell, GM_SHELL_COLOR if is_tt else WHOLE_BRAIN_COLOR, is_cap=False),
                make_actor(gm_cap, GM_CAP_COLOR if is_tt else WHOLE_BRAIN_COLOR, is_cap=True),
            ]
            if tp["wm"] is not None:
                wm_shell, wm_cap = clip_half_with_cap(tp["wm"], plane_origin, n, cap_offset_mm=0.08)
                actors.extend([
                    make_actor(wm_shell, WM_SHELL_COLOR, is_cap=False),
                    make_actor(wm_cap, WM_CAP_COLOR, is_cap=True, polygon_offset=-2.0),
                ])

            if k > 0 and enable_ghost and ghost_tube_poly is not None:
                actors.append(make_actor(ghost_tube_poly, ghost_col_f, is_ghost_line=True, polygon_offset=-4.0))

            img = render_static_frame(actors, cam_pos, (0.0, 0.0, 0.0), up_dir, scene_size, panel_size)

            if k == 0:
                mask_t0 = compute_foreground_mask(img)
                er1 = binary_erode_3x3(mask_t0)
                er2 = binary_erode_3x3(er1)
                outline_t0 = mask_t0 & (~er2)
            elif enable_ghost and mask_t0 is not None:
                img = apply_2d_ghost_silhouette(img, mask_t0, outline_t0, draw_outline_over_fg=False)
            frames.append(img)

    return frames


def draw_panel_overlay(img_pil, title_text, show_ghost_legend=False, baseline_label="", small=False):
    """各パネル上部に視認性の高いミニタイトルと（必要時）初回ゴースト凡例を描画"""
    draw = ImageDraw.Draw(img_pil, "RGBA")
    w, _ = img_pil.size
    font_t = load_font(17 if small else 22, bold=True)
    font_g = load_font(13 if small else 16, bold=False)

    pad = 12 if small else 18
    bbox = draw.textbbox((0, 0), title_text, font=font_t)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rounded_rectangle(
        [pad - 6, pad - 4, pad + tw + 8, pad + th + 6],
        radius=6,
        fill=(255, 255, 255, 215),
    )
    draw.text((pad, pad), title_text, fill=(45, 50, 58, 255), font=font_t)

    if show_ghost_legend:
        legend = f"Baseline ({baseline_label})"
        lb = draw.textbbox((0, 0), legend, font=font_g)
        lw, lh = lb[2] - lb[0], lb[3] - lb[1]
        box_w = lw + 34
        x0 = w - pad - box_w
        y0 = pad - 2
        draw.rounded_rectangle(
            [x0, y0, w - pad + 4, y0 + lh + 10],
            radius=6,
            fill=(255, 255, 255, 225),
            outline=(215, 222, 232, 255),
        )
        cy = y0 + (lh + 10) // 2
        draw.line([(x0 + 8, cy), (x0 + 24, cy)], fill=GHOST_LINE_COLOR_RGB + (255,), width=3)
        draw.text((x0 + 30, y0 + 4), legend, fill=(55, 65, 80, 255), font=font_g)


def draw_time_badge_and_timeline(
    canvas_rgb,
    time_labels,
    norm_positions,
    progress_val,
    active_idx,
    footer_h,
    is_grid=False,
):
    """
    画面下部に実時間比例のタイムラインバーと現在時点ラベル（年齢 or 経過年数）を合成する。
    近接した撮像間隔でも目盛りテキストが重ならないよう自動回避配置を行う。
    """
    h_img, w, _ = canvas_rgb.shape
    total_h = h_img + footer_h
    full = Image.new("RGB", (w, total_h), (248, 249, 251))
    full.paste(Image.fromarray(canvas_rgb), (0, 0))
    draw = ImageDraw.Draw(full, "RGBA")

    draw.line([(0, h_img), (w, h_img)], fill=(224, 228, 235, 255), width=2)

    cur_label = time_labels[active_idx]
    badge_font = load_font(36 if is_grid else 30, bold=True, mono=True)
    tick_font = load_font(17 if is_grid else 15, bold=True, mono=True)

    badge_x = 28 if is_grid else 20
    bb = draw.textbbox((0, 0), cur_label, font=badge_font)
    bh = bb[3] - bb[1]
    badge_cy = h_img + footer_h // 2
    draw.text((badge_x, badge_cy - bh // 2 - 2), cur_label, fill=(28, 34, 44, 255), font=badge_font)

    max_badge_w = max(draw.textbbox((0, 0), lbl, font=badge_font)[2] for lbl in time_labels)
    bar_x0 = badge_x + max_badge_w + (42 if is_grid else 28)
    bar_x1 = w - (42 if is_grid else 32)
    bar_y = h_img + int(footer_h * 0.46)

    if bar_x1 > bar_x0 + 60:
        bar_len = bar_x1 - bar_x0
        draw.line([(bar_x0, bar_y), (bar_x1, bar_y)], fill=(208, 214, 224, 255), width=6)
        cur_x = int(round(bar_x0 + bar_len * max(0.0, min(1.0, float(progress_val)))))
        if cur_x > bar_x0:
            draw.line([(bar_x0, bar_y), (cur_x, bar_y)], fill=(45, 118, 220, 255), width=6)

        last_right_below = -10**9
        last_right_above = -10**9
        for idx, (pos, lbl) in enumerate(zip(norm_positions, time_labels)):
            mx = int(round(bar_x0 + bar_len * pos))
            is_passed = (pos <= progress_val + 1e-4)
            is_cur = (idx == active_idx)
            r = 9 if is_cur else 6
            fill_c = (45, 118, 220, 255) if is_passed else (255, 255, 255, 255)
            out_c = (45, 118, 220, 255) if is_passed else (175, 184, 198, 255)
            draw.ellipse([mx - r, bar_y - r, mx + r, bar_y + r], fill=fill_c, outline=out_c, width=3)

            tb = draw.textbbox((0, 0), lbl, font=tick_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            tx = max(bar_x0 - 12, min(w - tw - 8, mx - tw // 2))
            txt_c = (28, 34, 44, 255) if is_cur else (115, 124, 138, 255)

            # 下段に置けるなら下段、直前ラベルと重なる場合は上段へ互い違いに逃がす
            if tx >= last_right_below + 6:
                ty = bar_y + (15 if is_grid else 13)
                draw.text((tx, ty), lbl, fill=txt_c, font=tick_font)
                last_right_below = tx + tw
            elif tx >= last_right_above + 6:
                ty = bar_y - th - (15 if is_grid else 13)
                draw.text((tx, ty), lbl, fill=txt_c, font=tick_font)
                last_right_above = tx + tw

    return np.asarray(full, dtype=np.uint8)


def build_timeline_schedule(n_tp, norm_positions):
    """各フレームの (idx_a, idx_b, blend_alpha, progress_val, active_idx, reset_fade) リストを生成。"""
    fps = int(VIDEO_FPS)
    hold_f = max(8, int(round(HOLD_SEC * fps)))
    final_hold_f = max(12, int(round(FINAL_HOLD_SEC * fps)))
    fade_f = max(4, int(round(FADE_SEC * fps)))
    reset_f = max(0, int(round(LOOP_RESET_SEC * fps)))

    schedule = []
    for k in range(n_tp):
        n_hold = final_hold_f if (k == n_tp - 1) else hold_f
        for _ in range(n_hold):
            schedule.append((k, k, 0.0, norm_positions[k], k, 0.0))
        if k < n_tp - 1:
            for f in range(1, fade_f + 1):
                u = ease_in_out(float(f) / float(fade_f + 1))
                p = norm_positions[k] * (1.0 - u) + norm_positions[k + 1] * u
                act = k if u < 0.5 else (k + 1)
                schedule.append((k, k + 1, u, p, act, 0.0))

    if reset_f >= 4 and n_tp >= 2:
        half = reset_f // 2
        for f in range(1, half + 1):
            w_alpha = ease_in_out(float(f) / float(half))
            schedule.append((n_tp - 1, n_tp - 1, 0.0, norm_positions[-1], n_tp - 1, w_alpha))
        for f in range(1, reset_f - half + 1):
            w_alpha = 1.0 - ease_in_out(float(f) / float(reset_f - half))
            schedule.append((0, 0, 0.0, norm_positions[0], 0, w_alpha))

    return schedule


def encode_frames_to_mp4_and_gif(frames_iter, width, height, mp4_path, gif_path, gif_max_side):
    """RGBフレーム列を直接ffmpegへパイプしてMP4＋note用3MB以下GIFを生成"""
    w = width - (width % 2)
    h = height - (height % 2)
    mp4_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(int(VIDEO_FPS)),
        "-i", "-",
        "-vf", f"scale={w}:{h}:flags=lanczos",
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
            for fr in frames_iter:
                proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
        except BrokenPipeError:
            pass
        finally:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
            except Exception:
                pass
        ret = proc.wait()
        if ret != 0:
            err_log.seek(0)
            msg = err_log.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ffmpeg MP4エンコード失敗 (code={ret}):\n{msg}")

    mp4_mb = os.path.getsize(mp4_path) / (1024 * 1024)
    print(f"  [MP4出力] {os.path.basename(mp4_path)} ({mp4_mb:.2f} MB, {w}x{h}, {VIDEO_FPS}fps)")

    base_side = max(200, int(gif_max_side) - (int(gif_max_side) % 2))
    presets = [
        (base_side, int(GIF_FPS), int(GIF_MAX_COLORS), "bayer:bayer_scale=5"),
        (min(base_side, 440), min(int(GIF_FPS), 10), 32, "bayer:bayer_scale=5"),
        (min(base_side, 380), 8, 24, "none"),
    ]
    seen = set()
    final_spec = (base_side, int(GIF_FPS), int(GIF_MAX_COLORS))
    gif_mb = 0.0

    for idx, (g_side, g_fps, g_colors, dither_opt) in enumerate(presets):
        key = (g_side, g_fps, g_colors, dither_opt)
        if key in seen:
            continue
        seen.add(key)
        gif_vf = (
            f"fps={g_fps},"
            f"scale={g_side}:-2:flags=bicubic,"
            f"split[s0][s1];"
            f"[s0]palettegen=max_colors={g_colors}:stats_mode=diff[p];"
            f"[s1][p]paletteuse=dither={dither_opt}:diff_mode=rectangle"
        )
        res = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", mp4_path, "-vf", gif_vf, "-loop", "0", gif_path],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg GIF変換失敗 (code={res.returncode}):\n{res.stderr}")
        gif_mb = os.path.getsize(gif_path) / (1024 * 1024)
        final_spec = (g_side, g_fps, g_colors)
        if not GIF_TARGET_MAX_MB or gif_mb <= float(GIF_TARGET_MAX_MB):
            break
        if idx + 1 < len(presets):
            print(f"    -> GIFサイズ超過 ({gif_mb:.2f} MB > {GIF_TARGET_MAX_MB} MB) のため軽量化再変換中...")

    print(f"  [GIF出力] {os.path.basename(gif_path)} ({gif_mb:.2f} MB, 幅{final_spec[0]}px, {final_spec[1]}fps, {final_spec[2]}色)")


def blend_rgb(img_a, img_b, alpha, reset_fade=0.0):
    if alpha <= 1e-6:
        out = img_a.astype(np.float32)
    elif alpha >= 1.0 - 1e-6:
        out = img_b.astype(np.float32)
    else:
        out = img_a.astype(np.float32) * (1.0 - alpha) + img_b.astype(np.float32) * alpha
    if reset_fade > 1e-6:
        bg_255 = np.array([c * 255.0 for c in VIDEO_BG_COLOR], dtype=np.float32)
        out = out * (1.0 - reset_fade) + bg_255 * reset_fade
    return np.clip(out, 0, 255).astype(np.uint8)


def compose_grid_2x2(panel_frames_4, divider=4):
    """4枚の同サイズRGB画像を2×2へ配置し、薄い境界線を入れる"""
    h, w, _ = panel_frames_4[0].shape
    out_h = h * 2 + divider
    out_w = w * 2 + divider
    canvas = np.full((out_h, out_w, 3), 226, dtype=np.uint8)
    canvas[0:h, 0:w] = panel_frames_4[0]
    canvas[0:h, w + divider : out_w] = panel_frames_4[1]
    canvas[h + divider : out_h, 0:w] = panel_frames_4[2]
    canvas[h + divider : out_h, w + divider : out_w] = panel_frames_4[3]
    return canvas


def interactive_select(output_root):
    """output/ 内から同一患者グループを自動検出し、対話形式で症例・オプションを選択する"""
    if not os.path.isdir(output_root):
        raise FileNotFoundError(f"出力フォルダが見つかりません: {output_root}")

    all_cases = sorted([
        d for d in os.listdir(output_root)
        if not d.startswith(".")
        and d != "longitudinal"
        and os.path.isdir(os.path.join(output_root, d))
    ])
    if len(all_cases) < 2:
        raise RuntimeError(
            f"経時動画を作るには output/ 内に2時点以上の症例フォルダが必要です（現在 {len(all_cases)} 件）。"
        )

    groups = {}
    for c in all_cases:
        g, age_y, age_lbl = parse_case_name(c)
        if g is not None:
            groups.setdefault(g, []).append((age_y, age_lbl, c))
    valid_groups = {g: sorted(v, key=lambda x: x[0]) for g, v in groups.items() if len(v) >= 2}

    print("============================================================")
    print(" 経時萎縮 3D動画・GIFスタジオ（2×2マルチパネル ＋ 単画面）")
    print("============================================================")

    chosen_cases = []
    chosen_ages = []
    chosen_age_labels = []
    patient_id = None

    if valid_groups:
        g_names = sorted(valid_groups.keys())
        print(" 自動検出された同一患者グループ:")
        for idx, g in enumerate(g_names, 1):
            items_str = " -> ".join(f"{lbl} ({cname})" for _, lbl, cname in valid_groups[g])
            print(f"   [{idx}] {g} : {items_str}")
        print("   [m] 手動でフォルダを複数選択する")
        print("")
        sel = input("番号を入力 (Enterで [1]): ").strip() or "1"
        if sel.lower() != "m":
            if not sel.isdigit() or not (1 <= int(sel) <= len(g_names)):
                raise ValueError("無効な番号です。")
            patient_id = g_names[int(sel) - 1]
            for age_y, age_lbl, cname in valid_groups[patient_id]:
                chosen_cases.append(cname)
                chosen_ages.append(age_y)
                chosen_age_labels.append(age_lbl)

    if not chosen_cases:
        print("\n output/ 内の全症例フォルダ（時系列順にスペース区切りで2つ以上選択）:")
        for idx, c in enumerate(all_cases, 1):
            print(f"   [{idx}] {c}")
        print("")
        raw = input("フォルダ番号を時系列順に入力 (例: 1 2 3): ").strip()
        idxs = [int(x) for x in raw.split() if x.isdigit()]
        if len(idxs) < 2 or any(not (1 <= x <= len(all_cases)) for x in idxs):
            raise ValueError("2つ以上の有効な番号を入力してください。")
        chosen_cases = [all_cases[x - 1] for x in idxs]

        parsed_all = [parse_case_name(c) for c in chosen_cases]
        if all(p[1] is not None for p in parsed_all):
            chosen_ages = [p[1] for p in parsed_all]
            chosen_age_labels = [p[2] for p in parsed_all]
            patient_id = parsed_all[0][0]
        else:
            print("\n 各時点の年齢を数値（年）で入力してください（例: 5 8 11.5）:")
            for c in chosen_cases:
                a_raw = input(f"   {c} の年齢 [歳]: ").strip()
                a_val = float(a_raw.lower().replace("y", ""))
                chosen_ages.append(a_val)
                chosen_age_labels.append(f"{int(round(a_val))}y" if abs(a_val - round(a_val)) < 1e-6 else f"{a_val:g}y")
            default_pid = os.path.commonprefix(chosen_cases).rstrip("_-") or "patient_longitudinal"
            patient_id = input(f" 出力グループ名 (Enterで '{default_pid}'): ").strip() or default_pid

    print("")
    ghost_ans = input("初回ゴースト（縮小前の半透明シルエット＆断面基準線）をONにしますか？ (Y/n): ").strip()
    enable_ghost = not (ghost_ans.lower() == "n")

    print("")
    print(" 時間表示モードを選択してください:")
    print("   [1] 年齢のみ表示（デフォルト / 例: 5y -> 8y -> 11y）")
    print("   [2] 経過年数表示（匿名公開向け / 例: 0y -> +3.0y -> +6.0y）")
    tm_ans = input(" 番号を入力 (Enterで [1]): ").strip() or "1"
    time_mode = "elapsed" if tm_ans == "2" else "age"

    print("")
    relay_ans = input("2×2パネル＋単画面4本に加えて、全4視点を1本に繋ぐリレー動画も作りますか？ (y/N): ").strip()
    with_relay = (relay_ans.lower() == "y")

    return {
        "patient_id": patient_id,
        "cases": chosen_cases,
        "ages": chosen_ages,
        "age_labels": chosen_age_labels,
        "ghost": enable_ghost,
        "time_mode": time_mode,
        "with_relay": with_relay,
    }


def run_longitudinal(
    output_root,
    fs_root,
    patient_id,
    cases,
    ages,
    age_labels,
    enable_ghost=True,
    time_mode="age",
    with_relay=False,
):
    if len(cases) < 2:
        raise ValueError("経時動画には2時点以上の症例が必要です。")

    # 手動選択・CLI指定で順序が前後していた場合も自動で年齢昇順へ統一
    order = sorted(range(len(cases)), key=lambda i: float(ages[i]))
    if order != list(range(len(cases))):
        print("  [案内] 指定された時点を年齢の昇順へ自動並び替えしました。")
        cases = [cases[i] for i in order]
        ages = [ages[i] for i in order]
        age_labels = [age_labels[i] for i in order]

    base_age = float(ages[0])
    if time_mode == "elapsed":
        time_labels = [format_elapsed_label(a - base_age) for a in ages]
    else:
        time_labels = list(age_labels)

    span = float(ages[-1] - ages[0])
    if span > 1e-4:
        norm_positions = [max(0.0, min(1.0, (float(a) - base_age) / span)) for a in ages]
    else:
        norm_positions = [float(i) / float(len(cases) - 1) for i in range(len(cases))]

    tag = f"{time_mode}_{'ghost' if enable_ghost else 'noghost'}"
    out_dir = os.path.join(output_root, "longitudinal", patient_id, tag)
    os.makedirs(out_dir, exist_ok=True)

    print("\n============================================================")
    print(f" 経時萎縮動画生成開始: {patient_id}")
    print(f"   時点       : {' -> '.join(f'{c} ({l})' for c, l in zip(cases, time_labels))}")
    print(f"   ゴースト   : {'ON（初回シルエット＋断面基準線）' if enable_ghost else 'OFF'}")
    print(f"   時間表示   : {'経過年数 (+X.Xy)' if time_mode == 'elapsed' else '年齢のみ'}")
    print(f"   出力先     : {out_dir}")
    print("============================================================")

    t0_case_dir = os.path.join(output_root, cases[0])
    t0_fs_dir = os.path.join(fs_root, cases[0]) if fs_root else None
    t0_meshes = load_case_meshes(t0_case_dir)

    if AUTO_LEVEL_HEAD:
        R_align, m0 = estimate_midline_alignment(t0_case_dir)
    else:
        R_align, m0 = np.eye(3, dtype=np.float64), None
    origin_t0 = compute_aligned_origin([t0_meshes["whole"]], R_align, m0)

    aligned_timepoints = []
    all_whole_polys = []

    for idx, cname in enumerate(cases):
        c_dir = os.path.join(output_root, cname)
        f_dir = os.path.join(fs_root, cname) if fs_root else None
        meshes = t0_meshes if idx == 0 else load_case_meshes(c_dir)

        if idx == 0:
            R_m2f = np.eye(3, dtype=np.float64)
            b_m2f = np.zeros(3, dtype=np.float64)
            print(f"  [時点 {idx + 1}/{len(cases)}] {cname} ({time_labels[idx]}) : 基準空間 (Baseline)")
        else:
            R_m2f, b_m2f, info = register_rigid_t1(t0_fs_dir, f_dir)
            if R_m2f is None:
                c0, _, _ = compute_combined_bounds([t0_meshes["whole"]])
                ck, _, _ = compute_combined_bounds([meshes["whole"]])
                R_m2f = np.eye(3, dtype=np.float64)
                b_m2f = c0 - ck
                info = "重心平行移動フォールバック（fastsurfer_out未検出）"
            print(f"  [時点 {idx + 1}/{len(cases)}] {cname} ({time_labels[idx]}) : {info}")

        R_comb = R_align @ R_m2f
        t_comb = R_align @ (b_m2f - origin_t0)

        tp_aligned = {
            "whole": apply_rigid_matrix(meshes["whole"], R_comb, t_comb),
            "gm": apply_rigid_matrix(meshes["gm"], R_comb, t_comb),
            "wm": apply_rigid_matrix(meshes["wm"], R_comb, t_comb) if meshes["wm"] is not None else None,
            "hollow": apply_rigid_matrix(meshes["hollow"], R_comb, t_comb),
            "is_two_tone": meshes["is_two_tone"],
        }
        aligned_timepoints.append(tp_aligned)
        all_whole_polys.append(tp_aligned["whole"])

    global_max_r = compute_max_radius(all_whole_polys)
    schedule = build_timeline_schedule(len(cases), norm_positions)
    print(f"  -> 共通スケール半径: {global_max_r:.1f} mm | 総フレーム数: {len(schedule)} ({len(schedule) / VIDEO_FPS:.1f}秒/周)")

    single_keyframes_per_view = []
    grid_keyframes_per_view = []
    baseline_lbl = time_labels[0]

    for v_idx, v_cfg in enumerate(DEFAULT_VIEWS, 1):
        print(f"\n  [視点 {v_idx}/{len(DEFAULT_VIEWS)}] '{v_cfg['title']}' の全{len(cases)}時点をレンダリング中...")
        raw_frames = render_view_keyframes(
            v_cfg, aligned_timepoints, global_max_r, int(SINGLE_PANEL_SIZE), enable_ghost
        )

        s_frames = []
        g_frames = []
        for k, fr in enumerate(raw_frames):
            pil_s = Image.fromarray(fr)
            draw_panel_overlay(
                pil_s,
                v_cfg["title"],
                show_ghost_legend=(enable_ghost and k > 0),
                baseline_label=baseline_lbl,
                small=False,
            )
            s_frames.append(np.asarray(pil_s, dtype=np.uint8))

            pil_g = Image.fromarray(fr).resize((int(GRID_PANEL_SIZE), int(GRID_PANEL_SIZE)), Image.Resampling.LANCZOS)
            draw_panel_overlay(
                pil_g,
                v_cfg["title"],
                show_ghost_legend=(enable_ghost and k > 0 and v_idx == 2),
                baseline_label=baseline_lbl,
                small=True,
            )
            g_frames.append(np.asarray(pil_g, dtype=np.uint8))

        single_keyframes_per_view.append(s_frames)
        grid_keyframes_per_view.append(g_frames)
        gc.collect()

    print("\n=== [出力A] 2×2 マルチパネル同期動画・GIFを書き出し中 ===")
    grid_composed_tp = [
        compose_grid_2x2([grid_keyframes_per_view[v][k] for v in range(4)])
        for k in range(len(cases))
    ]
    gh, gw, _ = grid_composed_tp[0].shape

    def gen_grid_frames():
        for ia, ib, alpha, prog, act, rf in schedule:
            blended = blend_rgb(grid_composed_tp[ia], grid_composed_tp[ib], alpha, reset_fade=rf)
            yield draw_time_badge_and_timeline(
                blended, time_labels, norm_positions, prog, act, int(GRID_FOOTER_H), is_grid=True
            )

    encode_frames_to_mp4_and_gif(
        gen_grid_frames(),
        gw,
        gh + int(GRID_FOOTER_H),
        os.path.join(out_dir, "grid_2x2.mp4"),
        os.path.join(out_dir, "grid_2x2_note.gif"),
        gif_max_side=int(GIF_GRID_SIZE),
    )

    print("\n=== [出力B] 各視点の単画面動画・GIF（4本）を書き出し中 ===")
    sh, sw, _ = single_keyframes_per_view[0][0].shape
    for v_idx, v_cfg in enumerate(DEFAULT_VIEWS, 1):
        s_tp = single_keyframes_per_view[v_idx - 1]
        prefix = os.path.join(out_dir, f"single_{v_idx:02d}_{v_cfg['id']}")

        def gen_single_frames(frames_tp=s_tp):
            for ia, ib, alpha, prog, act, rf in schedule:
                blended = blend_rgb(frames_tp[ia], frames_tp[ib], alpha, reset_fade=rf)
                yield draw_time_badge_and_timeline(
                    blended, time_labels, norm_positions, prog, act, int(SINGLE_FOOTER_H), is_grid=False
                )

        encode_frames_to_mp4_and_gif(
            gen_single_frames(),
            sw,
            sh + int(SINGLE_FOOTER_H),
            prefix + ".mp4",
            prefix + "_note.gif",
            gif_max_side=int(GIF_SINGLE_SIZE),
        )

    if with_relay:
        print("\n=== [出力C] 4視点リレー単画面動画・GIFを書き出し中 ===")

        def gen_relay_frames():
            for v_idx in range(len(DEFAULT_VIEWS)):
                s_tp = single_keyframes_per_view[v_idx]
                for ia, ib, alpha, prog, act, rf in schedule:
                    blended = blend_rgb(s_tp[ia], s_tp[ib], alpha, reset_fade=rf)
                    yield draw_time_badge_and_timeline(
                        blended, time_labels, norm_positions, prog, act, int(SINGLE_FOOTER_H), is_grid=False
                    )

        encode_frames_to_mp4_and_gif(
            gen_relay_frames(),
            sw,
            sh + int(SINGLE_FOOTER_H),
            os.path.join(out_dir, "single_relay.mp4"),
            os.path.join(out_dir, "single_relay_note.gif"),
            gif_max_side=int(GIF_SINGLE_SIZE),
        )

    print(f"\n=== 全出力完了: {out_dir} ===")


def main():
    parser = argparse.ArgumentParser(
        description="同一患者の複数時点FastSurfer/STLデータから経時萎縮3D動画（2×2パネル＋単画面）を生成"
    )
    parser.add_argument("--output_root", default="/stl_out", help="STL出力ルートディレクトリ (output/)")
    parser.add_argument("--fs_root", default="/fs_out", help="FastSurfer出力ルートディレクトリ (fastsurfer_out/)")
    parser.add_argument("--interactive", action="store_true", help="対話メニューで症例・オプションを選択")
    parser.add_argument("--patient_id", default=None, help="出力グループ名 (例: 0001_PLAN)")
    parser.add_argument("--cases", nargs="+", default=None, help="時系列順の症例フォルダ名リスト")
    parser.add_argument("--ages", nargs="+", type=float, default=None, help="各時点の年齢 [歳]（省略時はフォルダ名から自動取得）")
    parser.add_argument("--time_mode", choices=["age", "elapsed"], default="age", help="時間表示モード (age=年齢のみ / elapsed=+経過年数)")
    parser.add_argument("--no_ghost", action="store_true", help="初回ゴースト（半透明シルエット＆断面基準線）をOFFにする")
    parser.add_argument("--with_relay", action="store_true", help="全4視点を1本に繋いだ単画面リレー動画も出力する")
    args = parser.parse_args()

    if args.interactive or not args.cases:
        cfg = interactive_select(args.output_root)
        run_longitudinal(
            output_root=args.output_root,
            fs_root=args.fs_root,
            patient_id=cfg["patient_id"],
            cases=cfg["cases"],
            ages=cfg["ages"],
            age_labels=cfg["age_labels"],
            enable_ghost=cfg["ghost"],
            time_mode=cfg["time_mode"],
            with_relay=cfg["with_relay"],
        )
        return

    parsed = [parse_case_name(c) for c in args.cases]
    if args.ages is not None:
        if len(args.ages) != len(args.cases):
            raise ValueError("--ages の個数は --cases と一致させてください。")
        ages = list(args.ages)
        age_labels = [f"{int(round(a))}y" if abs(a - round(a)) < 1e-6 else f"{a:g}y" for a in ages]
    elif all(p[1] is not None for p in parsed):
        ages = [p[1] for p in parsed]
        age_labels = [p[2] for p in parsed]
    else:
        raise ValueError("フォルダ名に '_05y' 等の年齢が含まれていないため --ages を指定してください。")

    patient_id = args.patient_id or (parsed[0][0] if parsed[0][0] else "patient_longitudinal")
    run_longitudinal(
        output_root=args.output_root,
        fs_root=args.fs_root,
        patient_id=patient_id,
        cases=args.cases,
        ages=ages,
        age_labels=age_labels,
        enable_ghost=(not args.no_ghost),
        time_mode=args.time_mode,
        with_relay=args.with_relay,
    )


if __name__ == "__main__":
    main()