#!/usr/bin/env python3
import argparse
import gc
import json
import os
import struct
import subprocess
import tempfile

# VTKインポート前にOSMesaオフスクリーン描画を固定（ヘッドレスDockerでのEGLエラー防止）
os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkOSOpenGLRenderWindow")

import numpy as np
import nibabel as nib
import SimpleITK as sitk

import vtkmodules.vtkRenderingOpenGL2  # noqa: F401  (OpenGL2オブジェクトファクトリ登録に必須)
from vtkmodules.vtkCommonCore import vtkPoints, VTK_FLOAT, VTK_UNSIGNED_CHAR
from vtkmodules.vtkCommonDataModel import vtkImageData, vtkPolyData, vtkCellArray
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersCore import (
    vtkFlyingEdges3D,
    vtkCleanPolyData,
    vtkFeatureEdges,
    vtkPolyDataConnectivityFilter,
    vtkWindowedSincPolyDataFilter,
    vtkTriangleFilter,
    vtkDecimatePro,
    vtkQuadricDecimation,
    vtkPolyDataNormals,
    vtkAppendPolyData,
    vtkReverseSense,
)
from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
from vtkmodules.vtkFiltersModeling import vtkFillHolesFilter
from vtkmodules.vtkImagingStencil import vtkImageStencil, vtkPolyDataToImageStencil
from vtkmodules.vtkIOGeometry import vtkSTLWriter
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
# 【調整パラメータ】必要に応じてここだけ変更してください
# ==============================================================================
# 小脳・脳幹（T1連続値抽出）
PREFER_BRAINMASK = False      # True: brainmask.mgzを優先（硬膜をより強く除去） / False: T1.mgz優先
UPSAMPLE_SPACING = 0.5        # 小脳・脳幹アップサンプリング解像度 [mm]
CEREB_DILATE_MM = 0.3         # 小脳マスクの外側膨張量 [mm]
BRAINSTEM_DILATE_MM = 1.2     # 脳幹マスクの外側膨張量 [mm]
THRESHOLD = None              # Noneで自動算出

# 3Dプリント強度向上のための解剖学的ジョイント（推奨: どちらもTrue）
JOIN_VENTRAL_DC = True            # True: 脳幹に大脳脚上部・視床下部(28,60)を含め大脳底面へ強固に接合
ADD_CORPUS_CALLOSUM_JOINT = True  # True: 脳梁(251-255)を抽出し左右大脳半球を上側でもロック
CC_EXPAND_MM = 0.6                # 脳梁の左右大脳内側壁への食い込み膨張量 [mm]（0.4〜0.8推奨）
CC_SMOOTH_SIGMA = 0.6             # 脳梁の表面平滑化 [mm]

# 辺縁の薄い殻・浮遊ゴミの自動除去
CLEAN_OPEN_MM = 0.8           # 薄い膜・細いブリッジを切断する収縮量 [mm]
CLEAN_MARGIN_MM = 0.35        # コア再展開時の表面保護マージン [mm]

# CerebNet による小脳主要裂の溝彫り
USE_CEREBNET_GROOVE = True
GROOVE_DEPTH_MM = 2.2
GROOVE_SIGMA_MM = 0.55
GROOVE_STRENGTH = 0.78

# 左右の海馬・扁桃体
HIPPO_EXPAND_MM = 0.5         # 縮小プリント時でも大脳から脱落しない密着膨張量 [mm]（厳密形状なら0.0）
HIPPO_SMOOTH_SIGMA = 0.6

# メッシュ仕上げ（非収縮 Windowed Sinc / Taubin スムージング：脳溝を潰さず微細凹凸を除去）
TAUBIN_ITERATIONS = 20        # 小脳・脳幹用（溝を保ちつつ表面を滑らかに）
TAUBIN_PASSBAND = 0.1
PIAL_TAUBIN_ITERATIONS = 12   # 大脳 lh.pial / rh.pial 用（0で無加工、10〜15で溝を保ちつつ滑らか）
DECIMATE_REDUCTION = 0.0      # 通常STLのポリゴン削減率（0.0=削減なし）

# ------------------------------------------------------------------------------
# 【断面観察・マルチカラー2色断面用STL】cut_models/ へ出力
# ------------------------------------------------------------------------------
EXPORT_CUT_MODELS = True          # True: ①脳室くり抜き統合STL ＋ ②灰白質/白質2パーツSTLを出力
CUT_MODEL_SPACING = 0.6           # 断面モデルの内部解像度 [mm]（0.6推奨: 元MRI 1.0mmに対し約4.6倍密度・軽量）
CUT_USE_T1_REFINEMENT = True      # True: T1連続信号を併用し、拡大下角や皮質形成異常を原画像忠実に反映
CUT_GM_WM_RATIO = 0.52            # 大脳GM/WM境界のT1比率（小さいほど白質広め、大きいほど皮質厚め: 0.45〜0.58）
CUT_CB_GM_WM_RATIO = 0.50         # 小脳活樹（白質）のT1比率（0.45〜0.55推奨）
CUT_VENTRICLE_EXPAND_MM = 1.5     # 拡大脳室壁をT1信号で追跡・精密化する最大探索範囲 [mm]
CUT_CORTEX_PROTECT_MM = 1.0       # 大脳表層に白質が透けてボコつくのを防ぐ最外層保護厚 [mm]
CUT_SMOOTH_SIGMA_SCALE = 0.65     # ボクセル階段除去用の連続場ガウシアン係数（0.6mm時に0.39mm・脳溝維持）
CUT_TAUBIN_ITERATIONS = 22        # 削減前の非収縮スムージング回数（階段ノイズをしっかり除去）
CUT_TAUBIN_PASSBAND = 0.08        # 削減前のスムージング帯域（低いほど滑らか。0.06〜0.10推奨）
CUT_POST_SMOOTH_ITERATIONS = 3    # ポリゴン削減後の微小な角張り除去用スムージング回数
CUT_DECIMATE_REDUCTION = 0.75     # カット用STLの目標削減率（多段トポロジー完全保持）
CUT_MAX_ERROR_MM = 0.20           # 削減時の許容幾何誤差上限 [mm]（細部形状を保護しつつ平坦部を圧縮）
CUT_MIN_FACES = 180_000           # 過剰削減を防ぐ下限ポリゴン数（灰白質・統合用。白質は自動で半分）

# ------------------------------------------------------------------------------
# 【拡張出力】全脳統合STL / パワポ用軽量GLB / 回転MP4・note用GIF
# ------------------------------------------------------------------------------
EXPORT_WHOLE_STL = True       # WholeBrain_Combined.stl（左右大脳＋小脳＋脳幹＋海馬扁桃体＋脳梁）
EXPORT_LIGHT_GLB = True       # WholeBrain_light.glb（PowerPoint 3D埋め込み用・ライトグレー）
RENDER_SPIN_MEDIA = True      # brain_spin.mp4（パワポ・LINE用）＋ brain_spin_note.gif（note用）

# 見た目（GLB・動画共通のライトグレー）
BRAIN_COLOR_SRGB = (0.76, 0.78, 0.80)   # 脳の色（sRGB 0〜1。0.74〜0.80推奨）
GLB_ROUGHNESS = 0.62                    # GLBのマット感（0.55〜0.70推奨）
GLB_TARGET_FACES = 140_000              # パワポ用GLBの目標総ポリゴン数（10〜18万推奨・約3〜4MB）

# 回転アニメーション設定
VIDEO_BG_COLOR = (1.0, 1.0, 1.0)        # 背景色（純白 (1,1,1) / 濃灰 (0.10,0.11,0.13) 等）
VIDEO_SIZE = 720                        # MP4解像度 [px]（正方形・偶数に自動補正）
RENDER_SUPERSAMPLE = 1.2                # 描画時スーパーサンプリング倍率（ジャギー除去）
VIDEO_FPS = 24                          # MP4フレームレート
VIDEO_FRAMES = 120                      # 1周の総フレーム数（24fps × 120 = 5.0秒/周）
VIDEO_ELEVATION_DEG = 16.0              # カメラ見下ろし角度 [度]（12〜20度推奨）
ENABLE_SSAO = True                      # 脳溝の奥を自然に暗くするアンビエントオクルージョン

# note用GIF設定（note理想サイズ 1.5〜3.0MB を目標に自動最適化）
GIF_SIZE = 480                          # GIF解像度 [px]（note本文幅620pxに対し480pxで十分鮮明・軽量）
GIF_FPS = 12                            # GIFフレームレート（24fpsの1/2で等速・60フレーム）
GIF_MAX_COLORS = 48                     # パレット色数（ライトグレー単色なら48色で滑らかかつ高圧縮）
GIF_TARGET_MAX_MB = 3.0                 # 目標上限サイズ [MB]（超過時は自動で一段階軽量化。Noneで自動調整無効）
# ==============================================================================

RAS2LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def srgb_to_linear(c):
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def nib_to_sitk_lps(nib_img, dtype=np.float32):
    """NiBabel画像（RAS）を3D Slicerと同一のLPS座標系SimpleITK画像へ変換"""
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


def resample_to_ref(img, ref_img, interp=sitk.sitkNearestNeighbor, pixel_type=sitk.sitkInt32):
    same_geom = (
        img.GetSize() == ref_img.GetSize()
        and np.allclose(img.GetSpacing(), ref_img.GetSpacing(), atol=1e-4)
        and np.allclose(img.GetOrigin(), ref_img.GetOrigin(), atol=1e-3)
        and np.allclose(img.GetDirection(), ref_img.GetDirection(), atol=1e-4)
    )
    if same_geom:
        return sitk.Cast(img, pixel_type)
    return sitk.Resample(img, ref_img, sitk.Transform(), interp, 0, pixel_type)


def get_voxel_to_lps_matrix(sitk_img):
    spacing = np.array(sitk_img.GetSpacing(), dtype=np.float64)
    origin = np.array(sitk_img.GetOrigin(), dtype=np.float64)
    direction = np.array(sitk_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = direction @ np.diag(spacing)
    mat[:3, 3] = origin
    return mat


def extract_isosurface_lps(sitk_img, threshold):
    """SimpleITK画像（LPS）から等値面を抽出し、厳密なLPS物理座標メッシュを返す"""
    arr = np.ascontiguousarray(sitk.GetArrayFromImage(sitk_img), dtype=np.float32)  # (nz, ny, nx)
    nz, ny, nx = arr.shape

    vtk_img = vtkImageData()
    vtk_img.SetDimensions(nx, ny, nz)
    vtk_img.SetSpacing(1.0, 1.0, 1.0)
    vtk_img.SetOrigin(0.0, 0.0, 0.0)
    vtk_arr = numpy_support.numpy_to_vtk(arr.ravel(order="C"), deep=True, array_type=VTK_FLOAT)
    vtk_img.GetPointData().SetScalars(vtk_arr)

    iso = vtkFlyingEdges3D()
    iso.SetInputData(vtk_img)
    iso.SetValue(0, float(threshold))
    iso.ComputeNormalsOff()
    iso.Update()

    mat = get_voxel_to_lps_matrix(sitk_img)
    vtk_mat = vtkMatrix4x4()
    for r in range(4):
        for c in range(4):
            vtk_mat.SetElement(r, c, float(mat[r, c]))

    tf = vtkTransform()
    tf.SetMatrix(vtk_mat)

    tf_filter = vtkTransformPolyDataFilter()
    tf_filter.SetInputData(iso.GetOutput())
    tf_filter.SetTransform(tf)
    tf_filter.Update()
    poly = tf_filter.GetOutput()

    # 左手系変換だった場合は面の巻き順を反転して整合させる
    if np.linalg.det(mat[:3, :3]) < 0:
        rev = vtkReverseSense()
        rev.SetInputData(poly)
        rev.ReverseCellsOn()
        rev.ReverseNormalsOff()
        rev.Update()
        poly = rev.GetOutput()

    return poly


def rasterize_poly_to_mask(poly, ref_sitk_img):
    """
    閉曲面vtkPolyData（LPS物理座標）をref_sitk_imgのボクセルグリッドへ厳密にラスタライズする。
    斜め撮像（Direction回転）がある場合でも、逆アフィン変換でボクセル空間へ写像するため誤差0mmで一致。
    """
    nx, ny, nz = ref_sitk_img.GetSize()
    mat = get_voxel_to_lps_matrix(ref_sitk_img)
    inv_mat = np.linalg.inv(mat)

    vtk_inv = vtkMatrix4x4()
    for r in range(4):
        for c in range(4):
            vtk_inv.SetElement(r, c, float(inv_mat[r, c]))

    tf = vtkTransform()
    tf.SetMatrix(vtk_inv)

    tri = vtkTriangleFilter()
    tri.SetInputData(poly)
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()

    tf_filter = vtkTransformPolyDataFilter()
    tf_filter.SetInputData(tri.GetOutput())
    tf_filter.SetTransform(tf)
    tf_filter.Update()

    pol2stenc = vtkPolyDataToImageStencil()
    pol2stenc.SetInputData(tf_filter.GetOutput())
    pol2stenc.SetOutputOrigin(0.0, 0.0, 0.0)
    pol2stenc.SetOutputSpacing(1.0, 1.0, 1.0)
    pol2stenc.SetOutputWholeExtent(0, nx - 1, 0, ny - 1, 0, nz - 1)
    pol2stenc.Update()

    white_img = vtkImageData()
    white_img.SetSpacing(1.0, 1.0, 1.0)
    white_img.SetOrigin(0.0, 0.0, 0.0)
    white_img.SetExtent(0, nx - 1, 0, ny - 1, 0, nz - 1)
    white_img.AllocateScalars(VTK_UNSIGNED_CHAR, 1)
    white_arr = numpy_support.vtk_to_numpy(white_img.GetPointData().GetScalars())
    white_arr[:] = 1

    imgstenc = vtkImageStencil()
    imgstenc.SetInputData(white_img)
    imgstenc.SetStencilConnection(pol2stenc.GetOutputPort())
    imgstenc.ReverseStencilOff()
    imgstenc.SetBackgroundValue(0)
    imgstenc.Update()

    out_arr = numpy_support.vtk_to_numpy(
        imgstenc.GetOutput().GetPointData().GetScalars()
    ).reshape(nz, ny, nx)
    return (out_arr > 0)


def count_mesh_defects(poly):
    """境界エッジ（穴）と非多様体エッジの合計本数を計測する（完全閉曲面なら0）"""
    fe = vtkFeatureEdges()
    fe.SetInputData(poly)
    fe.BoundaryEdgesOn()
    fe.NonManifoldEdgesOn()
    fe.FeatureEdgesOff()
    fe.ManifoldEdgesOff()
    fe.Update()
    return int(fe.GetOutput().GetNumberOfCells())


def apply_windowed_sinc(poly, iterations, pass_band):
    """非収縮 Windowed Sinc（Taubin系）スムージングを適用（有機曲面向けに特徴エッジ固定を解除）"""
    if iterations <= 0:
        return poly
    smoother = vtkWindowedSincPolyDataFilter()
    smoother.SetInputData(poly)
    smoother.SetNumberOfIterations(int(iterations))
    smoother.SetPassBand(float(pass_band))
    smoother.BoundarySmoothingOff()
    smoother.FeatureEdgeSmoothingOn()
    smoother.NonManifoldSmoothingOn()
    smoother.NormalizeCoordinatesOn()
    smoother.Update()
    return smoother.GetOutput()


def polish_mesh(poly, keep_largest=True, taubin_iter=20, pass_band=0.1, decimate=0.0, fill_holes=True):
    if poly is None or poly.GetNumberOfCells() == 0:
        raise RuntimeError("生成されたメッシュが空です。")

    cleaner = vtkCleanPolyData()
    cleaner.SetInputData(poly)
    cleaner.Update()
    poly = cleaner.GetOutput()

    if keep_largest:
        conn = vtkPolyDataConnectivityFilter()
        conn.SetInputData(poly)
        conn.SetExtractionModeToLargestRegion()
        conn.Update()
        poly = conn.GetOutput()

    poly = apply_windowed_sinc(poly, taubin_iter, pass_band)

    if fill_holes:
        filler = vtkFillHolesFilter()
        filler.SetInputData(poly)
        filler.SetHoleSize(1000.0)
        filler.Update()
        poly = filler.GetOutput()

    tri = vtkTriangleFilter()
    tri.SetInputData(poly)
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()
    poly = tri.GetOutput()

    if decimate > 0.0:
        dec = vtkDecimatePro()
        dec.SetInputData(poly)
        dec.SetTargetReduction(min(float(decimate), 0.90))
        dec.PreserveTopologyOn()
        dec.SplittingOff()
        dec.BoundaryVertexDeletionOff()
        dec.Update()
        out = dec.GetOutput()
        if out is not None and out.GetNumberOfCells() > 0:
            cleaner2 = vtkCleanPolyData()
            cleaner2.SetInputData(out)
            cleaner2.Update()
            poly = cleaner2.GetOutput()

    normals = vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.ConsistencyOn()
    normals.SplittingOff()
    normals.AutoOrientNormalsOn()
    normals.ComputePointNormalsOn()
    normals.ComputeCellNormalsOff()
    normals.Update()
    return normals.GetOutput()


def polish_cut_mesh(
    poly,
    taubin_iter=CUT_TAUBIN_ITERATIONS,
    pass_band=CUT_TAUBIN_PASSBAND,
    decimate=0.0,
    min_faces=CUT_MIN_FACES,
    max_error_mm=CUT_MAX_ERROR_MM,
    post_smooth_iter=CUT_POST_SMOOTH_ITERATIONS,
):
    """
    内部空洞（脳室）や多重シェルを含む断面カット用メッシュの仕上げ。
    - keep_largest / AutoOrientNormals を使わず脳室の内殻を完全保持
    - 削減前に非収縮スムージング（FeatureEdgeSmoothingOn）でボクセル階段を徹底除去
    - トポロジー完全保持 vtkDecimatePro を最大3パス＋絶対幾何誤差上限(mm)で適用
    - 削減後に超軽い非収縮スムージングで三角形の角張りを取り、滑らかな表面を実現
    - 発散定理（符号付き体積総和）により「外殻=外向き・内殻=内向き」を数学的に保証
    """
    if poly is None or poly.GetNumberOfCells() == 0:
        raise RuntimeError("カット用メッシュが空です。")

    cleaner = vtkCleanPolyData()
    cleaner.SetInputData(poly)
    cleaner.Update()
    poly = cleaner.GetOutput()

    # 1. 削減前スムージング（ボクセル階段を非収縮フィルタで滑らかに整形）
    poly = apply_windowed_sinc(poly, taubin_iter, pass_band)

    tri = vtkTriangleFilter()
    tri.SetInputData(poly)
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()
    poly = tri.GetOutput()

    # 2. 多段トポロジー完全保持ポリゴン削減
    if decimate > 0.0:
        n0 = poly.GetNumberOfCells()
        r_total = min(float(decimate), 0.90)
        target_faces = max(int(min_faces), int(round(n0 * (1.0 - r_total))))

        for _ in range(3):
            cur = poly.GetNumberOfCells()
            if cur <= int(target_faces * 1.03):
                break
            rem_r = min(0.85, 1.0 - (float(target_faces) / float(cur)))
            if rem_r <= 0.02:
                break

            dec = vtkDecimatePro()
            dec.SetInputData(poly)
            dec.SetTargetReduction(rem_r)
            dec.PreserveTopologyOn()
            dec.SplittingOff()
            dec.BoundaryVertexDeletionOff()
            if max_error_mm is not None and float(max_error_mm) > 0.0:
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

        # 3. 削減後の微小な角張り（ファセット感）を取る超軽量仕上げ（トポロジー不変）
        if post_smooth_iter > 0:
            poly = apply_windowed_sinc(poly, post_smooth_iter, 0.15)

        final_n = poly.GetNumberOfCells()
        actual_red = (1.0 - float(final_n) / float(n0)) * 100.0 if n0 > 0 else 0.0
        defects = count_mesh_defects(poly)
        print(f"    -> 軽量化完了: {n0:,} -> {final_n:,} faces ({actual_red:.1f}%減, defects={defects})")

    # 4. 発散定理による全体の正味符号付き体積チェック（外殻>0、内殻<0 → 合計が必ず正になる向きへ統一）
    pts = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
    polys_vtk = poly.GetPolys()
    conn = numpy_support.vtk_to_numpy(polys_vtk.GetConnectivityArray())
    offs = numpy_support.vtk_to_numpy(polys_vtk.GetOffsetsArray())
    if len(conn) > 0 and np.all(np.diff(offs) == 3):
        tris = conn.reshape(-1, 3)
        p = pts - pts.mean(axis=0)
        v0 = p[tris[:, 0]]
        v1 = p[tris[:, 1]]
        v2 = p[tris[:, 2]]
        signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        if signed_vol < 0.0:
            rev = vtkReverseSense()
            rev.SetInputData(poly)
            rev.ReverseCellsOn()
            rev.ReverseNormalsOff()
            rev.Update()
            poly = rev.GetOutput()

    normals = vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.ConsistencyOff()
    normals.AutoOrientNormalsOff()
    normals.SplittingOff()
    normals.ComputePointNormalsOn()
    normals.ComputeCellNormalsOff()
    normals.Update()
    return normals.GetOutput()


def append_meshes(polys):
    appender = vtkAppendPolyData()
    for p in polys:
        appender.AddInputData(p)
    appender.Update()

    tri = vtkTriangleFilter()
    tri.SetInputData(appender.GetOutput())
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()

    cleaner = vtkCleanPolyData()
    cleaner.SetInputData(tri.GetOutput())
    cleaner.Update()
    return cleaner.GetOutput()


def build_corpus_callosum_mesh(subject_dir, ref_t1_img, fallback_aseg_img, fallback_aseg_path):
    """
    mri/aseg.mgz 等から脳梁(251〜255)を独立クロップ＋0.5mm化して抽出し、
    左右大脳半球を上側でも強固に繋ぐ内部ジョイントメッシュを返す。
    ラベルが無い場合はエラーにせず None を返す。
    """
    cc_ids = [251, 252, 253, 254, 255]
    candidates = [
        os.path.join(subject_dir, "mri/aseg.mgz"),
        os.path.join(subject_dir, "mri/aparc+aseg.mgz"),
        fallback_aseg_path,
    ]
    checked = set()
    cc_source_img = None
    cc_source_rel = None

    for path in candidates:
        if not path or not os.path.exists(path):
            continue
        norm = os.path.abspath(path)
        if norm in checked:
            continue
        checked.add(norm)

        if fallback_aseg_path and norm == os.path.abspath(fallback_aseg_path):
            img = fallback_aseg_img
        else:
            img = resample_to_ref(
                nib_to_sitk_lps(nib.load(path), dtype=np.int32),
                ref_t1_img,
                sitk.sitkNearestNeighbor,
                sitk.sitkInt32,
            )
        arr = sitk.GetArrayViewFromImage(img)
        if np.any(np.isin(arr, cc_ids)):
            cc_source_img = img
            cc_source_rel = os.path.relpath(path, subject_dir)
            break

    if cc_source_img is None:
        print("  -> [注意] 脳梁ラベル(251-255)が見つかりませんでした（脳梁ジョイントをスキップ）。")
        return None

    cc_full = sitk.GetArrayFromImage(cc_source_img)
    cc_mask = np.isin(cc_full, cc_ids)
    coords = np.argwhere(cc_mask)
    pad = 6
    z0, y0, x0 = np.maximum(coords.min(axis=0) - pad, 0)
    z1, y1, x1 = np.minimum(coords.max(axis=0) + pad + 1, cc_full.shape)
    roi_index = [int(x0), int(y0), int(z0)]
    roi_size = [int(x1 - x0), int(y1 - y0), int(z1 - z0)]

    cc_crop = sitk.RegionOfInterest(cc_source_img, size=roi_size, index=roi_index)
    orig_size = cc_crop.GetSize()
    orig_spacing = cc_crop.GetSpacing()
    new_spacing = [float(UPSAMPLE_SPACING)] * 3
    new_size = [max(2, int(round(osz * osp / nsp))) for osz, osp, nsp in zip(orig_size, orig_spacing, new_spacing)]

    cc_hi = sitk.Resample(
        cc_crop, new_size, sitk.Transform(), sitk.sitkNearestNeighbor,
        cc_crop.GetOrigin(), new_spacing, cc_crop.GetDirection(), 0, sitk.sitkInt32
    )
    cc_bin_arr = np.isin(sitk.GetArrayFromImage(cc_hi), cc_ids).astype(np.uint8)
    cc_bin_img = sitk.GetImageFromArray(cc_bin_arr)
    cc_bin_img.CopyInformation(cc_hi)

    cc_clean = sitk.Cast(sitk.RelabelComponent(sitk.ConnectedComponent(cc_bin_img), 50) > 0, sitk.sitkUInt8)
    if sitk.GetArrayViewFromImage(cc_clean).max() == 0:
        cc_clean = cc_bin_img
    if sitk.GetArrayViewFromImage(cc_clean).max() == 0:
        return None

    if CC_EXPAND_MM > 0:
        dist_cc = sitk.SignedMaurerDistanceMap(
            cc_clean, insideIsPositive=True, squaredDistance=False, useImageSpacing=True
        )
        cc_clean = sitk.Cast(dist_cc >= -float(CC_EXPAND_MM), sitk.sitkUInt8)

    cc_smooth = sitk.SmoothingRecursiveGaussian(sitk.Cast(cc_clean, sitk.sitkFloat32), float(CC_SMOOTH_SIGMA))
    cc_poly = polish_mesh(
        extract_isosurface_lps(cc_smooth, 0.5),
        keep_largest=True,
        taubin_iter=10,
        pass_band=TAUBIN_PASSBAND,
        decimate=DECIMATE_REDUCTION,
        fill_holes=True,
    )
    print(f"  -> 脳梁ジョイントを生成しました (参照: {cc_source_rel}, 膨張: +{CC_EXPAND_MM}mm)")
    return cc_poly


def remove_small_components(mask_bool, min_voxels):
    if min_voxels <= 1 or not np.any(mask_bool):
        return mask_bool
    img = sitk.GetImageFromArray(mask_bool.astype(np.uint8))
    cc = sitk.ConnectedComponent(img)
    relabeled = sitk.RelabelComponent(cc, int(min_voxels))
    return sitk.GetArrayFromImage(relabeled) > 0


def build_cut_ready_models(
    t1_img,
    aseg_img,
    whole_parts,
    cc_poly,
    cut_dir,
):
    """
    追加解析なしで以下3つの断面カット用STLを cut_models/ へ自動出力する：
      1) CutReady_WholeBrain_HollowVentricles.stl  (単色カット用：脳室くり抜き済み全脳統合)
      2) CutReady_GrayMatter.stl                   (2色断面マルチカラー用：灰白質・脳室くり抜き済み)
      3) CutReady_WhiteMatter.stl                  (2色断面マルチカラー用：白質＋脳幹＋脳梁・脳室くり抜き済み)
    """
    os.makedirs(cut_dir, exist_ok=True)
    if not whole_parts:
        print("  -> [警告] カットモデル用の元メッシュがありません（スキップ）。")
        return

    # 1. 全パーツを包含するバウンディングボックスを算出し、T1/asegを安全クロップ
    aseg_full = sitk.GetArrayFromImage(aseg_img)
    brain_nonzero = aseg_full > 0
    if not np.any(brain_nonzero):
        raise RuntimeError("カットモデル用の脳領域ラベルが見つかりません。")

    coords = np.argwhere(brain_nonzero)
    pad = 6
    z0, y0, x0 = np.maximum(coords.min(axis=0) - pad, 0)
    z1, y1, x1 = np.minimum(coords.max(axis=0) + pad + 1, aseg_full.shape)
    roi_index = [int(x0), int(y0), int(z0)]
    roi_size = [int(x1 - x0), int(y1 - y0), int(z1 - z0)]

    t1_crop = sitk.RegionOfInterest(t1_img, size=roi_size, index=roi_index)
    aseg_crop = sitk.RegionOfInterest(aseg_img, size=roi_size, index=roi_index)

    # 2. 症例ごとのT1輝度基準値を計測（大脳白質・大脳皮質・小脳白質・小脳皮質・脳室CSF）
    t1_c = sitk.GetArrayFromImage(t1_crop)
    as_c = sitk.GetArrayFromImage(aseg_crop)

    wm_vals = t1_c[np.isin(as_c, [2, 41])]
    ctx_mask_c = np.isin(as_c, [3, 42]) | ((as_c >= 1000) & (as_c < 3000))
    gm_vals = t1_c[ctx_mask_c]
    vent_vals = t1_c[np.isin(as_c, [4, 5, 14, 15, 43, 44])]
    cb_wm_vals = t1_c[np.isin(as_c, [7, 46])]
    cb_gm_vals = t1_c[np.isin(as_c, [8, 47])]

    wm_med = float(np.median(wm_vals)) if len(wm_vals) > 50 else 108.0
    gm_med = float(np.median(gm_vals)) if len(gm_vals) > 50 else wm_med * 0.70
    csf_med = float(np.median(vent_vals)) if len(vent_vals) > 50 else gm_med * 0.30
    cb_wm_med = float(np.median(cb_wm_vals)) if len(cb_wm_vals) > 50 else wm_med * 0.95
    cb_gm_med = float(np.median(cb_gm_vals)) if len(cb_gm_vals) > 50 else gm_med

    gm_wm_thresh = gm_med + float(CUT_GM_WM_RATIO) * (wm_med - gm_med)
    cb_gm_wm_thresh = cb_gm_med + float(CUT_CB_GM_WM_RATIO) * (cb_wm_med - cb_gm_med)
    csf_thresh = csf_med + 0.42 * (gm_med - csf_med)
    pnh_protect_thresh = csf_med + 0.72 * (gm_med - csf_med)

    print(
        f"  -> 断面T1基準: CSF={csf_med:.1f}, GM={gm_med:.1f}, WM={wm_med:.1f} | "
        f"しきい値: CSF<{csf_thresh:.1f}, 大脳WM>={gm_wm_thresh:.1f}, 小脳WM>={cb_gm_wm_thresh:.1f}"
    )

    del t1_c, as_c, ctx_mask_c, aseg_full, brain_nonzero

    # 3. 高解像度等方性グリッドへリサンプリング
    orig_size = t1_crop.GetSize()
    orig_spacing = t1_crop.GetSpacing()
    new_spacing = [float(CUT_MODEL_SPACING)] * 3
    new_size = [max(4, int(round(osz * osp / nsp))) for osz, osp, nsp in zip(orig_size, orig_spacing, new_spacing)]
    print(f"  -> 断面ボリューム構築中 ({new_size[0]}x{new_size[1]}x{new_size[2]}, {CUT_MODEL_SPACING}mm, "
          f"目標削減率={CUT_DECIMATE_REDUCTION:.2f}, 最大誤差={CUT_MAX_ERROR_MM}mm)...")

    t1_hi = sitk.Resample(
        t1_crop, new_size, sitk.Transform(), sitk.sitkBSpline,
        t1_crop.GetOrigin(), new_spacing, t1_crop.GetDirection(), 0.0, sitk.sitkFloat32
    )
    aseg_hi = sitk.Resample(
        aseg_crop, new_size, sitk.Transform(), sitk.sitkNearestNeighbor,
        t1_crop.GetOrigin(), new_spacing, t1_crop.GetDirection(), 0, sitk.sitkInt32
    )
    t1_arr = np.clip(sitk.GetArrayFromImage(t1_hi), 0.0, None)
    aseg_arr = sitk.GetArrayFromImage(aseg_hi)
    del t1_crop, aseg_crop, aseg_hi

    # 4. 全脳外形メッシュをパーツごとに個別ラスタライズして論理和統合（重なり部の偶数パリティ穴あき防止）
    whole_mask = np.zeros(t1_arr.shape, dtype=bool)
    cc_mask = np.zeros(t1_arr.shape, dtype=bool)
    for part in whole_parts:
        pm = rasterize_poly_to_mask(part, t1_hi)
        whole_mask |= pm
        if cc_poly is not None and part is cc_poly:
            cc_mask = pm

    # 5. 脳室空洞の生成（側脳室・側脳室下角・第3/第4脳室・脈絡叢 ＋ T1信号精密化）
    vent_core_ids = [4, 5, 14, 15, 43, 44, 72]
    choroid_ids = [31, 63]
    is_choroid = np.isin(aseg_arr, choroid_ids)
    vent_base = np.isin(aseg_arr, vent_core_ids) | is_choroid

    if CUT_USE_T1_REFINEMENT and np.any(vent_base):
        vb_img = sitk.GetImageFromArray(vent_base.astype(np.uint8))
        vb_img.CopyInformation(t1_hi)
        dist_v = sitk.GetArrayFromImage(
            sitk.SignedMaurerDistanceMap(vb_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
        )
        del vb_img

        # 5a. 拡大した側脳室下角などの取りこぼしをT1低信号で補完（脳室本体と連結する成分のみ採用）
        vent_near = (dist_v >= -float(CUT_VENTRICLE_EXPAND_MM)) & whole_mask
        vent_cand = vent_base | (vent_near & (t1_arr < csf_thresh))
        cc_v = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(vent_cand.astype(np.uint8))))
        keep_ids = np.unique(cc_v[vent_base])
        keep_ids = keep_ids[keep_ids > 0]
        vent_cavity = np.isin(cc_v, keep_ids)
        del cc_v, vent_cand, vent_near

        # 5b. 脳室壁に突出した明確な灰白質病変（PNH等）を脳室削りから保護（脈絡叢は除く）
        pnh_wall = (dist_v > 0.0) & (dist_v <= 1.5) & (~is_choroid) & (t1_arr >= pnh_protect_thresh)
        vent_cavity = vent_cavity & (~pnh_wall)
        del dist_v, pnh_wall
    else:
        vent_cavity = vent_base

    del vent_base, is_choroid

    # 6. 脳室くり抜き済み実質マスクのクリーンアップ（外周1層ゼロ保証で100%閉曲面化）
    vox_vol = float(CUT_MODEL_SPACING) ** 3
    solid_brain = whole_mask & (~vent_cavity)
    solid_brain[[0, -1], :, :] = False
    solid_brain[:, [0, -1], :] = False
    solid_brain[:, :, [0, -1]] = False

    # 外側の浮遊ゴミ除去（1,000 mm^3=1mL未満のみ除去し、接合OFF時や高度萎縮時でも半球・小脳を保持）
    min_solid_vox = max(50, int(round(1000.0 / vox_vol)))
    solid_filtered = remove_small_components(solid_brain, min_solid_vox)
    if np.any(solid_filtered):
        solid_brain = solid_filtered
    del solid_filtered

    # 内部の極小ピンホール（15 mm^3 未満）だけ埋め、脳室空洞は維持
    min_cavity_vox = max(20, int(round(15.0 / vox_vol)))
    bg_clean = remove_small_components(~solid_brain, min_cavity_vox)
    solid_brain = ~bg_clean
    solid_brain[[0, -1], :, :] = False
    solid_brain[:, [0, -1], :] = False
    solid_brain[:, :, [0, -1]] = False
    del bg_clean, vent_cavity

    # 7. 灰白質(GM) / 白質(WM) の排他分類（T1信号併用）
    # 7a. 脳表保護帯（大脳は白質透け・ボコつき防止のため厚め、小脳は活樹の細い枝を保つため薄めに保護）
    wm_img_tmp = sitk.GetImageFromArray(whole_mask.astype(np.uint8))
    wm_img_tmp.CopyInformation(t1_hi)
    dist_outer = sitk.GetArrayFromImage(
        sitk.SignedMaurerDistanceMap(wm_img_tmp, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
    )
    outer_shell_cerebrum = (dist_outer > 0.0) & (dist_outer <= float(CUT_CORTEX_PROTECT_MM))
    outer_shell_cb = (dist_outer > 0.0) & (dist_outer <= max(0.6, float(CUT_CORTEX_PROTECT_MM) * 0.65))
    del wm_img_tmp, dist_outer, whole_mask

    # 確定白質（脳幹・大脳脚/視床下部・脳梁）
    confirmed_wm = np.isin(aseg_arr, [16, 28, 60, 251, 252, 253, 254, 255]) | cc_mask
    # 確定灰白質（深部灰白質：視床・基底核・海馬・扁桃体・側坐核）
    confirmed_gm = np.isin(aseg_arr, [10, 11, 12, 13, 17, 18, 26, 49, 50, 51, 52, 53, 54, 58])
    # 小脳領域
    is_cb = np.isin(aseg_arr, [7, 8, 46, 47])
    is_cb_wm_label = np.isin(aseg_arr, [7, 46])

    if CUT_USE_T1_REFINEMENT:
        # 大脳（確定白質・確定灰白質・小脳以外）はT1信号で直接GM/WM分離（皮質形成異常を忠実再現）
        cerebrum_zone = solid_brain & (~confirmed_wm) & (~confirmed_gm) & (~is_cb)
        cerebrum_wm = cerebrum_zone & (t1_arr >= gm_wm_thresh) & (~outer_shell_cerebrum)

        # 小脳は小脳白質近傍1.0mm内でT1信号併用（小脳活樹 arbor vitae を鮮明に抽出）
        if np.any(is_cb_wm_label):
            cbw_img = sitk.GetImageFromArray(is_cb_wm_label.astype(np.uint8))
            cbw_img.CopyInformation(t1_hi)
            dist_cbw = sitk.GetArrayFromImage(
                sitk.SignedMaurerDistanceMap(cbw_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
            )
            cb_wm_zone = is_cb & (dist_cbw >= -1.0)
            del cbw_img, dist_cbw
        else:
            cb_wm_zone = is_cb
        cb_wm = cb_wm_zone & (t1_arr >= cb_gm_wm_thresh) & (~outer_shell_cb)
        del cerebrum_zone, cb_wm_zone
    else:
        cerebrum_wm = np.isin(aseg_arr, [2, 41, 77]) & (~confirmed_gm) & (~outer_shell_cerebrum)
        cb_wm = is_cb_wm_label & (~outer_shell_cb)

    wm_mask = (confirmed_wm | cerebrum_wm | cb_wm) & solid_brain & (~confirmed_gm)
    del (
        confirmed_wm,
        confirmed_gm,
        is_cb,
        is_cb_wm_label,
        cerebrum_wm,
        cb_wm,
        outer_shell_cerebrum,
        outer_shell_cb,
        cc_mask,
        t1_arr,
        aseg_arr,
    )

    # 微小ノイズ粒（約6 mm^3 未満）を整理（異所性灰白質など有意な構造は確実に保持）
    min_part_vox = max(20, int(round(6.0 / vox_vol)))
    wm_mask = remove_small_components(wm_mask, min_part_vox) & solid_brain
    gm_mask = remove_small_components(solid_brain & (~wm_mask), min_part_vox) & solid_brain
    wm_mask = solid_brain & (~gm_mask)
    del gm_mask

    # 8. 連続場（暗黙的CSG）による隙間ゼロの3モデル抽出
    smooth_sigma = max(0.25, float(CUT_SMOOTH_SIGMA_SCALE) * float(CUT_MODEL_SPACING))
    sb_img = sitk.GetImageFromArray(solid_brain.astype(np.float32))
    sb_img.CopyInformation(t1_hi)
    solid_s = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(sb_img, smooth_sigma))
    # 平滑化後も外周1層を0.0固定し、FOV端接触症例でも全3モデルの閉曲面(defects=0)を保証
    solid_s[[0, -1], :, :] = 0.0
    solid_s[:, [0, -1], :] = 0.0
    solid_s[:, :, [0, -1]] = 0.0
    del sb_img, solid_brain

    wm_img = sitk.GetImageFromArray(wm_mask.astype(np.float32))
    wm_img.CopyInformation(t1_hi)
    wm_s = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(wm_img, smooth_sigma))
    del wm_img, wm_mask

    # ① 脳室くり抜き済みカット用統合STL
    print("  -> ① 脳室くり抜き統合STL (CutReady_WholeBrain_HollowVentricles.stl) を抽出中...")
    solid_field_img = sitk.GetImageFromArray(solid_s.astype(np.float32))
    solid_field_img.CopyInformation(t1_hi)
    hollow_poly = polish_cut_mesh(
        extract_isosurface_lps(solid_field_img, 0.5),
        taubin_iter=CUT_TAUBIN_ITERATIONS,
        pass_band=CUT_TAUBIN_PASSBAND,
        decimate=CUT_DECIMATE_REDUCTION,
        min_faces=CUT_MIN_FACES,
        max_error_mm=CUT_MAX_ERROR_MM,
        post_smooth_iter=CUT_POST_SMOOTH_ITERATIONS,
    )
    write_stl(hollow_poly, os.path.join(cut_dir, "CutReady_WholeBrain_HollowVentricles.stl"))
    del solid_field_img, hollow_poly

    # ②-1 灰白質パーツSTL（min(solid_s, 1 - wm_s) により脳表・脳室壁・GM/WM境界が厳密一致）
    print("  -> ②-1 灰白質STL (CutReady_GrayMatter.stl) を抽出中...")
    gm_field = np.minimum(solid_s, 1.0 - wm_s).astype(np.float32)
    gm_field_img = sitk.GetImageFromArray(gm_field)
    gm_field_img.CopyInformation(t1_hi)
    gm_poly = polish_cut_mesh(
        extract_isosurface_lps(gm_field_img, 0.5),
        taubin_iter=CUT_TAUBIN_ITERATIONS,
        pass_band=CUT_TAUBIN_PASSBAND,
        decimate=CUT_DECIMATE_REDUCTION,
        min_faces=CUT_MIN_FACES,
        max_error_mm=CUT_MAX_ERROR_MM,
        post_smooth_iter=CUT_POST_SMOOTH_ITERATIONS,
    )
    write_stl(gm_poly, os.path.join(cut_dir, "CutReady_GrayMatter.stl"))
    del gm_field, gm_field_img, gm_poly

    # ②-2 白質パーツSTL（GM/WM境界面のみ +0.08 ≒ 約0.08mm 微小噛み合わせで削減時の隙間＆剥がれを防止）
    print("  -> ②-2 白質STL (CutReady_WhiteMatter.stl) を抽出中...")
    wm_field = np.minimum(solid_s, wm_s + 0.08).astype(np.float32)
    wm_field_img = sitk.GetImageFromArray(wm_field)
    wm_field_img.CopyInformation(t1_hi)
    wm_poly = polish_cut_mesh(
        extract_isosurface_lps(wm_field_img, 0.5),
        taubin_iter=CUT_TAUBIN_ITERATIONS,
        pass_band=CUT_TAUBIN_PASSBAND,
        decimate=CUT_DECIMATE_REDUCTION,
        min_faces=max(90_000, int(CUT_MIN_FACES // 2)),
        max_error_mm=CUT_MAX_ERROR_MM,
        post_smooth_iter=CUT_POST_SMOOTH_ITERATIONS,
    )
    write_stl(wm_poly, os.path.join(cut_dir, "CutReady_WhiteMatter.stl"))
    del wm_field, wm_field_img, wm_poly, solid_s, wm_s, t1_hi
    gc.collect()


def decimate_part_for_glb(part_poly, reduction):
    """単一パーツごとに体積保持Quadricデシメーション＋外向き法線再計算を行う"""
    n_cells = part_poly.GetNumberOfCells()
    if reduction <= 0.01 or n_cells <= 2000:
        return part_poly

    # 小パーツ（海馬・扁桃体・脳梁など）が潰れすぎないよう下限2000面を保護
    max_safe_reduction = max(0.0, 1.0 - (2000.0 / float(n_cells)))
    actual_reduction = min(float(reduction), max_safe_reduction, 0.92)
    if actual_reduction <= 0.01:
        return part_poly

    tri = vtkTriangleFilter()
    tri.SetInputData(part_poly)
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()

    dec = vtkQuadricDecimation()
    dec.SetInputData(tri.GetOutput())
    dec.SetTargetReduction(actual_reduction)
    dec.VolumePreservationOn()
    dec.Update()
    out = dec.GetOutput()
    if out is None or out.GetNumberOfCells() == 0:
        return part_poly

    cleaner = vtkCleanPolyData()
    cleaner.SetInputData(out)
    cleaner.Update()

    normals = vtkPolyDataNormals()
    normals.SetInputData(cleaner.GetOutput())
    normals.ConsistencyOn()
    normals.SplittingOff()
    normals.AutoOrientNormalsOn()
    normals.ComputePointNormalsOn()
    normals.ComputeCellNormalsOff()
    normals.Update()
    return normals.GetOutput()


def write_stl(poly, filepath):
    writer = vtkSTLWriter()
    writer.SetFileName(filepath)
    writer.SetInputData(poly)
    writer.SetFileTypeToBinary()
    if writer.Write() != 1:
        raise RuntimeError(f"STLの書き出しに失敗しました: {filepath}")
    b = poly.GetBounds()
    mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"  [STL出力] {os.path.basename(filepath)} ({mb:.2f} MB, faces: {poly.GetNumberOfCells():,}, "
          f"LPS: X[{b[0]:.1f},{b[1]:.1f}] Y[{b[2]:.1f},{b[3]:.1f}] Z[{b[4]:.1f},{b[5]:.1f}])")


def write_glb(poly, filepath, color_srgb=BRAIN_COLOR_SRGB, roughness=GLB_ROUGHNESS):
    """
    LPS(mm)のvtkPolyDataを glTF 2.0 準拠バイナリ(.glb)へ直接出力する。
    - 座標系: LPS(mm) -> glTF右手系 Y-up(m)、中心原点、(X, Y, Z)_gltf = (X_lps, Z_lps, -Y_lps)
      ※行列式 +1 の直交回転のため左右反転なし・三角面巻き順維持・PowerPointのターンテーブルが水平回転
    - 色空間: sRGB -> Linear RGB へ変換して PBR baseColorFactor に設定
    """
    tri = vtkTriangleFilter()
    tri.SetInputData(poly)
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()

    cleaner = vtkCleanPolyData()
    cleaner.SetInputData(tri.GetOutput())
    cleaner.Update()
    mesh = cleaner.GetOutput()

    normals_vtk = mesh.GetPointData().GetNormals()
    if normals_vtk is None:
        nf = vtkPolyDataNormals()
        nf.SetInputData(mesh)
        nf.ConsistencyOn()
        nf.SplittingOff()
        nf.AutoOrientNormalsOff()
        nf.ComputePointNormalsOn()
        nf.ComputeCellNormalsOff()
        nf.Update()
        mesh = nf.GetOutput()
        normals_vtk = mesh.GetPointData().GetNormals()

    verts_lps = numpy_support.vtk_to_numpy(mesh.GetPoints().GetData()).astype(np.float64)
    norms_lps = numpy_support.vtk_to_numpy(normals_vtk).astype(np.float64)

    polys_vtk = mesh.GetPolys()
    conn = numpy_support.vtk_to_numpy(polys_vtk.GetConnectivityArray())
    offs = numpy_support.vtk_to_numpy(polys_vtk.GetOffsetsArray())
    if len(conn) == 0 or not np.all(np.diff(offs) == 3):
        raise RuntimeError("GLB出力用の三角形メッシュ抽出に失敗しました。")

    indices = np.ascontiguousarray(conn, dtype="<u4")

    # LPS(mm) -> glTF Y-up(m), 原点中央揃え, 前面(+Z) = Anterior(-Y_lps)
    center = 0.5 * (verts_lps.min(axis=0) + verts_lps.max(axis=0))
    v = (verts_lps - center) * 0.001
    verts_gltf = np.empty_like(v, dtype="<f4")
    verts_gltf[:, 0] = v[:, 0]
    verts_gltf[:, 1] = v[:, 2]
    verts_gltf[:, 2] = -v[:, 1]
    verts_gltf = np.ascontiguousarray(np.nan_to_num(verts_gltf, nan=0.0, posinf=0.0, neginf=0.0), dtype="<f4")

    norms_gltf = np.empty_like(norms_lps, dtype=np.float64)
    norms_gltf[:, 0] = norms_lps[:, 0]
    norms_gltf[:, 1] = norms_lps[:, 2]
    norms_gltf[:, 2] = -norms_lps[:, 1]
    norms_gltf = np.nan_to_num(norms_gltf, nan=0.0, posinf=0.0, neginf=0.0)
    lengths = np.linalg.norm(norms_gltf, axis=1, keepdims=True)
    zero_mask = lengths[:, 0] < 1e-8
    lengths[zero_mask] = 1.0
    norms_gltf = (norms_gltf / lengths).astype("<f4")
    norms_gltf[zero_mask] = np.array([0.0, 1.0, 0.0], dtype="<f4")
    norms_gltf = np.ascontiguousarray(norms_gltf, dtype="<f4")

    idx_bytes = indices.tobytes()
    pos_bytes = verts_gltf.tobytes()
    nrm_bytes = norms_gltf.tobytes()

    offset_idx = 0
    offset_pos = len(idx_bytes)
    offset_nrm = offset_pos + len(pos_bytes)
    bin_data = idx_bytes + pos_bytes + nrm_bytes
    bin_pad = (-len(bin_data)) % 4
    if bin_pad:
        bin_data += b"\x00" * bin_pad

    base_color_linear = [srgb_to_linear(c) for c in color_srgb] + [1.0]

    gltf = {
        "asset": {"version": "2.0", "generator": "brain3d-stl-pipeline"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "WholeBrain"}],
        "materials": [
            {
                "name": "LightGrayBrain",
                "pbrMetallicRoughness": {
                    "baseColorFactor": base_color_linear,
                    "metallicFactor": 0.0,
                    "roughnessFactor": float(roughness),
                },
                "doubleSided": False,
            }
        ],
        "meshes": [
            {
                "name": "WholeBrain",
                "primitives": [
                    {
                        "attributes": {"POSITION": 1, "NORMAL": 2},
                        "indices": 0,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": offset_idx,
                "byteLength": len(idx_bytes),
                "target": 34963,
            },
            {
                "buffer": 0,
                "byteOffset": offset_pos,
                "byteLength": len(pos_bytes),
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": offset_nrm,
                "byteLength": len(nrm_bytes),
                "target": 34962,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5125,
                "count": int(len(indices)),
                "type": "SCALAR",
                "min": [int(indices.min())],
                "max": [int(indices.max())],
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": int(len(verts_gltf)),
                "type": "VEC3",
                "min": [float(x) for x in verts_gltf.min(axis=0)],
                "max": [float(x) for x in verts_gltf.max(axis=0)],
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": int(len(norms_gltf)),
                "type": "VEC3",
            },
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    if json_pad:
        json_bytes += b" " * json_pad

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
    with open(filepath, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_length))
        f.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        f.write(json_bytes)
        f.write(struct.pack("<I4s", len(bin_data), b"BIN\x00"))
        f.write(bin_data)

    mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"  [GLB出力] {os.path.basename(filepath)} ({mb:.2f} MB, faces: {len(indices) // 3:,})")


def render_spin_media(poly, mp4_path, gif_path):
    """
    ライトグレーの全脳360度水平回転アニメーション（MP4 + note用GIF）をOSMesaオフスクリーン描画で自動生成する。
    """
    out_size = int(VIDEO_SIZE) + (int(VIDEO_SIZE) % 2)
    render_size = int(round(out_size * max(1.0, float(RENDER_SUPERSAMPLE))))
    render_size += render_size % 2
    n_frames = max(12, int(VIDEO_FRAMES))

    verts = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
    center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    max_r = float(np.linalg.norm(verts - center, axis=1).max())
    scene_size = max(2.0 * max_r, 1.0)

    mapper = vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.ScalarVisibilityOff()

    actor = vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*BRAIN_COLOR_SRGB)
    prop.SetAmbient(0.16)
    prop.SetDiffuse(0.80)
    prop.SetSpecular(0.12)
    prop.SetSpecularPower(22.0)
    prop.SetInterpolationToPhong()
    prop.BackfaceCullingOn()

    renderer = vtkRenderer()
    renderer.AutomaticLightCreationOff()
    renderer.AddActor(actor)
    renderer.SetBackground(*VIDEO_BG_COLOR)

    # カメラ追従のニュートラル3点＋ヘッドライト（360度どこから見ても均一な陰影）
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
    render_window.SetMultiSamples(0)  # スーパーサンプリング縮小でアンチエイリアス（SSAOとの競合回避）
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

    fov_deg = 30.0
    dist = (max_r / np.sin(np.radians(fov_deg * 0.5))) * 1.15
    elev_rad = np.radians(float(VIDEO_ELEVATION_DEG))
    r_horiz = dist * np.cos(elev_rad)
    cam_z = center[2] + dist * np.sin(elev_rad)
    clip_near = max(1.0, dist - max_r * 1.6)
    clip_far = dist + max_r * 1.6

    camera = renderer.GetActiveCamera()
    camera.SetViewAngle(fov_deg)
    camera.SetFocalPoint(float(center[0]), float(center[1]), float(center[2]))
    camera.SetViewUp(0.0, 0.0, 1.0)
    camera.SetClippingRange(clip_near, clip_far)

    def set_camera_angle(frame_idx):
        theta = 2.0 * np.pi * frame_idx / n_frames
        cam_x = center[0] + r_horiz * np.sin(theta)
        cam_y = center[1] - r_horiz * np.cos(theta)
        camera.SetPosition(float(cam_x), float(cam_y), float(cam_z))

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

    # フレーム0で描画テスト（SSAOで単色フレームになった場合は標準シェーディングへ自動フォールバック）
    set_camera_angle(0)
    try:
        frame0 = capture_frame()
        if ssao_active and float(frame0.std()) < 1.0:
            raise RuntimeError("SSAO出力が単色フレームになりました")
    except Exception as e:
        if ssao_active:
            print(f"  [動画] SSAO描画の異常を検知したため標準シェーディングへ切り替えます: {e}")
            renderer.SetPass(None)
            ssao_active = False
            frame0 = capture_frame()
        else:
            render_window.Finalize()
            raise

    if float(frame0.std()) < 1.0:
        render_window.Finalize()
        raise RuntimeError("オフスクリーン描画結果が単色フレームです（OpenGL/OSMesa設定を確認してください）。")

    h, w, _ = frame0.shape
    print(f"  [動画] 回転レンダリング開始 ({n_frames} frames, {w}x{h} -> {out_size}x{out_size}, "
          f"SSAO={'ON' if ssao_active else 'OFF'})...")

    # MP4エンコード（ffmpegへ生RGBフレームを直接パイプ・一時PNG不要）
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
                set_camera_angle(i)
                frame = capture_frame()
                proc.stdin.write(frame.tobytes())
                if (i + 1) % 30 == 0 or (i + 1) == n_frames:
                    print(f"    -> 描画進捗: {i + 1}/{n_frames} frames")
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

    # note用 2パスパレット最適化GIF生成（弱ディザ＋bicubic＋目標上限MB超過時の自動段階軽量化）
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
            print(f"    -> GIFサイズ超過 ({gif_mb:.2f} MB > {GIF_TARGET_MAX_MB} MB) のため軽量プリセットで再最適化中...")

    print(
        f"  [GIF出力] {os.path.basename(gif_path)} "
        f"({gif_mb:.2f} MB, {final_spec[0]}x{final_spec[0]}, {final_spec[1]}fps, {final_spec[2]}色, note用)"
    )


def convert_pial_to_lps_poly(pial_path, ref_nib):
    """FreeSurferサーフェス (tkRAS) を ref_nib と完全一致する LPS 座標の vtkPolyData へ変換"""
    coords, faces, meta = nib.freesurfer.read_geometry(pial_path, read_metadata=True)
    coords = coords.astype(np.float64)

    if hasattr(ref_nib.header, "get_vox2ras") and hasattr(ref_nib.header, "get_vox2ras_tkr"):
        vox2ras = ref_nib.header.get_vox2ras()
        vox2ras_tkr = ref_nib.header.get_vox2ras_tkr()
        tkr2ras = vox2ras @ np.linalg.inv(vox2ras_tkr)
        tkr2lps = RAS2LPS @ tkr2ras
        coords_lps = (coords @ tkr2lps[:3, :3].T) + tkr2lps[:3, 3]
    else:
        cras = np.asarray(meta.get("cras", [0.0, 0.0, 0.0]), dtype=np.float64)
        coords_ras = coords + cras
        coords_lps = coords_ras * np.array([-1.0, -1.0, 1.0])

    vtk_pts = vtkPoints()
    vtk_pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(coords_lps, dtype=np.float32), deep=True))

    cells = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64), faces.astype(np.int64)]).ravel()
    vtk_ids = numpy_support.numpy_to_vtkIdTypeArray(cells, deep=True)
    cell_array = vtkCellArray()
    cell_array.SetCells(len(faces), vtk_ids)

    poly = vtkPolyData()
    poly.SetPoints(vtk_pts)
    poly.SetPolys(cell_array)

    return polish_mesh(
        poly,
        keep_largest=True,
        taubin_iter=PIAL_TAUBIN_ITERATIONS,
        pass_band=TAUBIN_PASSBAND,
        decimate=DECIMATE_REDUCTION,
        fill_holes=False,
    )


def pick_existing(subject_dir, candidates):
    for rel in candidates:
        full = os.path.join(subject_dir, rel)
        if os.path.exists(full):
            return full
    return None


def process_subject(subject_dir, output_dir):
    print(f"=== STL・3Dメディア生成開始: {subject_dir} ===")
    os.makedirs(output_dir, exist_ok=True)
    parts_dir = os.path.join(output_dir, "parts")
    os.makedirs(parts_dir, exist_ok=True)

    # 1. 入力ファイルの検出
    t1_candidates = (
        ["mri/brainmask.mgz", "mri/T1.mgz", "mri/orig_nu.mgz", "mri/nu.mgz", "mri/orig.mgz"]
        if PREFER_BRAINMASK
        else ["mri/T1.mgz", "mri/orig_nu.mgz", "mri/nu.mgz", "mri/brainmask.mgz", "mri/orig.mgz"]
    )
    t1_path = pick_existing(subject_dir, t1_candidates)
    aseg_path = pick_existing(subject_dir, [
        "mri/aparc.DKTatlas+aseg.deep.mgz",
        "mri/aparc+aseg.mgz",
        "mri/aseg.mgz",
    ])
    cereb_path = pick_existing(subject_dir, [
        "mri/cerebellum.CerebNet.nii.gz",
        "mri/cerebellum.CerebNet.mgz",
    ])
    lh_pial_path = pick_existing(subject_dir, ["surf/lh.pial.T1", "surf/lh.pial"])
    rh_pial_path = pick_existing(subject_dir, ["surf/rh.pial.T1", "surf/rh.pial"])

    if not t1_path or not aseg_path:
        raise FileNotFoundError(f"必須ファイルが見つかりません (T1={t1_path}, aseg={aseg_path})")

    print(f"  T1    : {os.path.relpath(t1_path, subject_dir)}")
    print(f"  Aseg  : {os.path.relpath(aseg_path, subject_dir)}")
    print(f"  Cereb : {os.path.relpath(cereb_path, subject_dir) if cereb_path else 'なし（溝彫りスキップ）'}")

    # 2. ボリューム読込＆LPSグリッド統一
    t1_nib = nib.load(t1_path)
    t1_img = nib_to_sitk_lps(t1_nib, dtype=np.float32)
    aseg_img = resample_to_ref(nib_to_sitk_lps(nib.load(aseg_path), dtype=np.int32), t1_img, sitk.sitkNearestNeighbor, sitk.sitkInt32)
    cereb_img = (
        resample_to_ref(nib_to_sitk_lps(nib.load(cereb_path), dtype=np.int32), t1_img, sitk.sitkNearestNeighbor, sitk.sitkInt32)
        if (cereb_path and USE_CEREBNET_GROOVE)
        else None
    )

    # 3. バウンディングボックスでクロップ（小脳＋脳幹＋VentralDC＋海馬・扁桃体）
    aseg_full = sitk.GetArrayFromImage(aseg_img)
    bs_labels = [16, 28, 60] if JOIN_VENTRAL_DC else [16]
    target_ids = [7, 8, 17, 18, 46, 47, 53, 54] + bs_labels
    target_mask = np.isin(aseg_full, target_ids)
    if not np.any(target_mask):
        raise RuntimeError("対象ラベル（小脳・脳幹・海馬・扁桃体）が見つかりません。")

    coords = np.argwhere(target_mask)
    pad = 8
    z0, y0, x0 = np.maximum(coords.min(axis=0) - pad, 0)
    z1, y1, x1 = np.minimum(coords.max(axis=0) + pad + 1, aseg_full.shape)
    roi_index = [int(x0), int(y0), int(z0)]
    roi_size = [int(x1 - x0), int(y1 - y0), int(z1 - z0)]

    t1_crop = sitk.RegionOfInterest(t1_img, size=roi_size, index=roi_index)
    aseg_crop = sitk.RegionOfInterest(aseg_img, size=roi_size, index=roi_index)
    cereb_crop = sitk.RegionOfInterest(cereb_img, size=roi_size, index=roi_index) if cereb_img else None

    # 4. しきい値自動算出（欠損・術後症例でもNaNにならない安全ガード付き）
    t1_crop_arr = sitk.GetArrayFromImage(t1_crop)
    aseg_crop_arr = sitk.GetArrayFromImage(aseg_crop)
    gm_vals_cb = t1_crop_arr[np.isin(aseg_crop_arr, [8, 47])]
    wm_vals_cb = t1_crop_arr[np.isin(aseg_crop_arr, [7, 46, 16])]
    wm_med = float(np.median(wm_vals_cb)) if len(wm_vals_cb) > 0 else 100.0
    gm_med = float(np.median(gm_vals_cb)) if len(gm_vals_cb) > 0 else wm_med * 0.75
    csf_vals = t1_crop_arr[np.isin(aseg_crop_arr, [15, 24])]

    if THRESHOLD is not None:
        thresh = float(THRESHOLD)
    elif len(csf_vals) > 50:
        csf_med = float(np.median(csf_vals))
        thresh = round(csf_med + 0.45 * (gm_med - csf_med), 1)
    else:
        thresh = round(gm_med * 0.55, 1)
    print(f"  輝度目安 -> WM: {wm_med:.1f}, 小脳皮質: {gm_med:.1f}, 使用しきい値: {thresh:.1f}")

    # 5. 0.5mm アップサンプリング
    orig_size = t1_crop.GetSize()
    orig_spacing = t1_crop.GetSpacing()
    new_spacing = [float(UPSAMPLE_SPACING)] * 3
    new_size = [max(2, int(round(osz * osp / nsp))) for osz, osp, nsp in zip(orig_size, orig_spacing, new_spacing)]

    t1_hi = sitk.Resample(
        t1_crop, new_size, sitk.Transform(), sitk.sitkBSpline,
        t1_crop.GetOrigin(), new_spacing, t1_crop.GetDirection(), 0.0, sitk.sitkFloat32
    )
    aseg_hi = sitk.Resample(
        aseg_crop, new_size, sitk.Transform(), sitk.sitkNearestNeighbor,
        t1_crop.GetOrigin(), new_spacing, t1_crop.GetDirection(), 0, sitk.sitkInt32
    )
    t1_hi_arr = np.clip(sitk.GetArrayFromImage(t1_hi), 0.0, None)
    aseg_hi_arr = sitk.GetArrayFromImage(aseg_hi)

    # --------------------------------------------------------------------------
    # パートA：小脳＋脳幹（＋大脳脚/視床下部接合 ＋ 薄い殻除去 ＋ CerebNet溝彫り）
    # --------------------------------------------------------------------------
    vdc_note = "＋大脳脚・視床下部接合" if JOIN_VENTRAL_DC else ""
    print(f"  [1/6] 小脳＋脳幹（クリーニング＋CerebNet溝彫り{vdc_note}）を処理中...")
    cb_img = sitk.GetImageFromArray(np.isin(aseg_hi_arr, [7, 8, 46, 47]).astype(np.uint8))
    cb_img.CopyInformation(t1_hi)
    bs_img = sitk.GetImageFromArray(np.isin(aseg_hi_arr, bs_labels).astype(np.uint8))
    bs_img.CopyInformation(t1_hi)

    dist_cb = sitk.SignedMaurerDistanceMap(cb_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
    dist_bs = sitk.SignedMaurerDistanceMap(bs_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
    dilated = (sitk.GetArrayFromImage(dist_cb) >= -float(CEREB_DILATE_MM)) | (
        sitk.GetArrayFromImage(dist_bs) >= -float(BRAINSTEM_DILATE_MM)
    )

    # 大脳脚・視床下部接合時は、直上の視床(10,49)方向へも1.2mmアンカー食い込みを許可
    allowed_ids = [0, 4, 5, 7, 8, 14, 15, 16, 24, 43, 44, 46, 47, 72]
    if JOIN_VENTRAL_DC:
        allowed_ids += [28, 60, 10, 49]
    other_tissue = ~np.isin(aseg_hi_arr, allowed_ids)
    cutout_img = sitk.GetImageFromArray((dilated & (~other_tissue)).astype(np.float32))
    cutout_img.CopyInformation(t1_hi)
    t1_cb_bs_arr = t1_hi_arr * sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(cutout_img, 0.30))

    # 辺縁の薄い殻・浮遊ゴミ除去
    if CLEAN_OPEN_MM > 0.0:
        fg_img = sitk.GetImageFromArray((t1_cb_bs_arr >= thresh).astype(np.uint8))
        fg_img.CopyInformation(t1_hi)
        dist_fg = sitk.SignedMaurerDistanceMap(fg_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
        eroded = sitk.Cast(dist_fg >= float(CLEAN_OPEN_MM), sitk.sitkUInt8)
        if sitk.GetArrayViewFromImage(eroded).max() > 0:
            main_core = sitk.Cast(sitk.RelabelComponent(sitk.ConnectedComponent(eroded)) == 1, sitk.sitkUInt8)
            dist_core = sitk.SignedMaurerDistanceMap(main_core, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
            keep_mask = sitk.Cast(dist_core >= -(float(CLEAN_OPEN_MM) + float(CLEAN_MARGIN_MM)), sitk.sitkFloat32)
            t1_cb_bs_arr = t1_cb_bs_arr * sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(keep_mask, 0.25))

    # CerebNet 小葉境界の溝彫り
    if cereb_crop is not None:
        cereb_hi = sitk.Resample(
            cereb_crop, new_size, sitk.Transform(), sitk.sitkNearestNeighbor,
            t1_crop.GetOrigin(), new_spacing, t1_crop.GetDirection(), 0, sitk.sitkInt32
        )
        cereb_arr = sitk.GetArrayFromImage(cereb_hi)
        boundary = np.zeros(cereb_arr.shape, dtype=bool)
        for axis in range(3):
            s1, s2 = [slice(None)] * 3, [slice(None)] * 3
            s1[axis], s2[axis] = slice(0, -1), slice(1, None)
            t1_s, t2_s = tuple(s1), tuple(s2)
            diff = (cereb_arr[t1_s] >= 601) & (cereb_arr[t2_s] >= 601) & (cereb_arr[t1_s] != cereb_arr[t2_s])
            boundary[t1_s] |= diff
            boundary[t2_s] |= diff

        cereb_total_img = sitk.GetImageFromArray((cereb_arr > 0).astype(np.uint8))
        cereb_total_img.CopyInformation(t1_hi)
        dist_in = sitk.GetArrayFromImage(
            sitk.SignedMaurerDistanceMap(cereb_total_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
        )
        groove_bin = (boundary & (cereb_arr > 0) & (dist_in <= float(GROOVE_DEPTH_MM))).astype(np.float32)
        if groove_bin.max() > 0:
            groove_img = sitk.GetImageFromArray(groove_bin)
            groove_img.CopyInformation(t1_hi)
            groove_field = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(groove_img, float(GROOVE_SIGMA_MM)))
            groove_field = np.clip(groove_field / max(float(groove_field.max()), 1e-6), 0.0, 1.0)
            t1_cb_bs_arr = t1_cb_bs_arr * (1.0 - float(GROOVE_STRENGTH) * groove_field)
            print("  -> CerebNet溝彫りを適用しました。")

    cb_bs_out_img = sitk.GetImageFromArray(t1_cb_bs_arr.astype(np.float32))
    cb_bs_out_img.CopyInformation(t1_hi)
    cb_bs_poly = polish_mesh(
        extract_isosurface_lps(cb_bs_out_img, thresh),
        keep_largest=True,
        taubin_iter=TAUBIN_ITERATIONS,
        pass_band=TAUBIN_PASSBAND,
        decimate=DECIMATE_REDUCTION,
    )
    write_stl(cb_bs_poly, os.path.join(parts_dir, "AutoBrain_Cerebellum_Brainstem.stl"))

    # --------------------------------------------------------------------------
    # パートB：左右の海馬・扁桃体 ＋ 脳梁（左右大脳半球の上部ロック用ジョイント）
    # --------------------------------------------------------------------------
    print("  [2/6] 左右の海馬・扁桃体および脳梁ジョイントを処理中...")
    ha_polys = []
    for side, labels in [("L", [17, 18]), ("R", [53, 54])]:
        ha_img = sitk.GetImageFromArray(np.isin(aseg_hi_arr, labels).astype(np.uint8))
        ha_img.CopyInformation(t1_hi)
        ha_clean = sitk.Cast(sitk.RelabelComponent(sitk.ConnectedComponent(ha_img), 50) > 0, sitk.sitkUInt8)
        if sitk.GetArrayViewFromImage(ha_clean).max() == 0:
            ha_clean = ha_img
        if HIPPO_EXPAND_MM > 0:
            dist_ha = sitk.SignedMaurerDistanceMap(ha_clean, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
            ha_clean = sitk.Cast(dist_ha >= -float(HIPPO_EXPAND_MM), sitk.sitkUInt8)
        ha_smooth = sitk.SmoothingRecursiveGaussian(sitk.Cast(ha_clean, sitk.sitkFloat32), float(HIPPO_SMOOTH_SIGMA))
        ha_poly = polish_mesh(
            extract_isosurface_lps(ha_smooth, 0.5),
            keep_largest=False,
            taubin_iter=10,
            pass_band=TAUBIN_PASSBAND,
            decimate=DECIMATE_REDUCTION,
        )
        write_stl(ha_poly, os.path.join(parts_dir, f"AutoBrain_Hippo_Amyg_{side}.stl"))
        ha_polys.append(ha_poly)

    # 小脳＋脳幹（大脳脚・視床下部含む）＋海馬・扁桃体の統合STL出力
    subcortical_poly = append_meshes([cb_bs_poly] + ha_polys)
    write_stl(subcortical_poly, os.path.join(output_dir, "AutoBrain_ALL_Combined.stl"))

    # 脳梁ジョイント（parts/ へ個別保存し、WholeBrain_Combined.stl / GLB / 動画 / 断面モデルに統合）
    cc_poly = None
    if ADD_CORPUS_CALLOSUM_JOINT:
        cc_poly = build_corpus_callosum_mesh(subject_dir, t1_img, aseg_img, aseg_path)
        if cc_poly is not None:
            write_stl(cc_poly, os.path.join(parts_dir, "AutoBrain_CorpusCallosum.stl"))

    # パートA・Bの中間配列を先に解放（後続の断面モデル生成のピークメモリ削減）
    del t1_hi_arr, aseg_hi_arr, t1_cb_bs_arr, t1_crop, aseg_crop, cereb_crop, t1_hi, aseg_hi, aseg_full
    gc.collect()

    # --------------------------------------------------------------------------
    # パートC：大脳 lh.pial / rh.pial のSTL出力 ＋ 全脳統合STL出力
    # --------------------------------------------------------------------------
    print("  [3/6] 大脳 lh.pial / rh.pial および全脳統合STLを処理中...")
    whole_parts = [cb_bs_poly] + ha_polys
    if cc_poly is not None:
        whole_parts.append(cc_poly)

    for hemi, ppath in [("lh_pial.stl", lh_pial_path), ("rh_pial.stl", rh_pial_path)]:
        if ppath:
            pial_poly = convert_pial_to_lps_poly(ppath, t1_nib)
            write_stl(pial_poly, os.path.join(output_dir, hemi))
            whole_parts.append(pial_poly)
        else:
            print(f"  [警告] {hemi} の元サーフェスが見つかりませんでした（スキップ）")

    whole_poly = append_meshes(whole_parts)
    if EXPORT_WHOLE_STL:
        write_stl(whole_poly, os.path.join(output_dir, "WholeBrain_Combined.stl"))

    # --------------------------------------------------------------------------
    # パートD：断面カット用モデル（①脳室くり抜き統合 ＋ ②灰白質/白質2パーツ分離）
    # --------------------------------------------------------------------------
    if EXPORT_CUT_MODELS:
        print("  [4/6] 断面カット用STL (脳室くり抜き統合 ＋ 灰白質/白質2パーツ) を生成中...")
        build_cut_ready_models(
            t1_img=t1_img,
            aseg_img=aseg_img,
            whole_parts=whole_parts,
            cc_poly=cc_poly,
            cut_dir=os.path.join(output_dir, "cut_models"),
        )
    else:
        print("  [4/6] 断面カット用STLスキップ (EXPORT_CUT_MODELS=False)")

    # --------------------------------------------------------------------------
    # パートE：PowerPoint用 軽量ライトグレーGLB出力
    # --------------------------------------------------------------------------
    if EXPORT_LIGHT_GLB:
        print("  [5/6] パワポ用軽量GLB (WholeBrain_light.glb) を生成中...")
        total_faces = sum(p.GetNumberOfCells() for p in whole_parts)
        if total_faces > int(GLB_TARGET_FACES):
            target_reduction = 1.0 - (float(GLB_TARGET_FACES) / float(total_faces))
            light_parts = [decimate_part_for_glb(p, target_reduction) for p in whole_parts]
            light_poly = append_meshes(light_parts)
        else:
            light_poly = whole_poly
        write_glb(light_poly, os.path.join(output_dir, "WholeBrain_light.glb"))
    else:
        print("  [5/6] GLB出力スキップ (EXPORT_LIGHT_GLB=False)")

    # --------------------------------------------------------------------------
    # パートF：ライトグレー360度回転 MP4 ＆ note用GIF 生成
    # --------------------------------------------------------------------------
    if RENDER_SPIN_MEDIA:
        print("  [6/6] 回転アニメーション (MP4 / note用GIF) を生成中...")
        render_spin_media(
            whole_poly,
            os.path.join(output_dir, "brain_spin.mp4"),
            os.path.join(output_dir, "brain_spin_note.gif"),
        )
    else:
        print("  [6/6] 回転アニメーション生成スキップ (RENDER_SPIN_MEDIA=False)")

    print(f"=== 完了: {output_dir} ===\n")


def main():
    parser = argparse.ArgumentParser(description="FastSurfer出力から3Dプリント用脳STL・断面用2色STL・軽量GLB・回転動画を自動生成")
    parser.add_argument("--subject_dir", required=True, help="FastSurfer症例出力ディレクトリ")
    parser.add_argument("--output_dir", required=True, help="STL・メディア出力先ディレクトリ")
    args = parser.parse_args()
    process_subject(args.subject_dir, args.output_dir)


if __name__ == "__main__":
    main()