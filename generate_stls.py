#!/usr/bin/env python3
import argparse
import os
import sys
import numpy as np
import nibabel as nib
import SimpleITK as sitk

from vtkmodules.vtkCommonCore import vtkPoints, VTK_FLOAT
from vtkmodules.vtkCommonDataModel import vtkImageData, vtkPolyData, vtkCellArray
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersCore import (
    vtkFlyingEdges3D,
    vtkCleanPolyData,
    vtkPolyDataConnectivityFilter,
    vtkWindowedSincPolyDataFilter,
    vtkTriangleFilter,
    vtkDecimatePro,
    vtkPolyDataNormals,
    vtkAppendPolyData,
    vtkReverseSense,
)
from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
from vtkmodules.vtkFiltersModeling import vtkFillHolesFilter
from vtkmodules.vtkIOGeometry import vtkSTLWriter
from vtkmodules.util import numpy_support

# ==============================================================================
# 【調整パラメータ】必要に応じてここだけ変更してください
# ==============================================================================
# 小脳・脳幹（T1連続値抽出）
PREFER_BRAINMASK = False     # True: brainmask.mgzを優先（硬膜をより強く除去） / False: T1.mgz優先
UPSAMPLE_SPACING = 0.5       # アップサンプリング解像度 [mm]
CEREB_DILATE_MM = 0.3        # 小脳マスクの外側膨張量 [mm]
BRAINSTEM_DILATE_MM = 1.2    # 脳幹マスクの外側膨張量 [mm]
THRESHOLD = None             # Noneで自動算出

# 辺縁の薄い殻・浮遊ゴミの自動除去
CLEAN_OPEN_MM = 0.8          # 薄い膜・細いブリッジを切断する収縮量 [mm]
CLEAN_MARGIN_MM = 0.35       # コア再展開時の表面保護マージン [mm]

# CerebNet による小脳主要裂の溝彫り
USE_CEREBNET_GROOVE = True
GROOVE_DEPTH_MM = 2.2
GROOVE_SIGMA_MM = 0.55
GROOVE_STRENGTH = 0.78

# 左右の海馬・扁桃体
HIPPO_EXPAND_MM = 0.3
HIPPO_SMOOTH_SIGMA = 0.6

# メッシュ仕上げ（非収縮 Taubin スムージング）
TAUBIN_ITERATIONS = 15       # 小脳・脳幹用
TAUBIN_PASSBAND = 0.1
PIAL_TAUBIN_ITERATIONS = 5   # 大脳 lh.pial / rh.pial 用の軽いスムージング（0で無加工）
DECIMATE_REDUCTION = 0.0     # ポリゴン削減率（0.0=削減なし）
# ==============================================================================

RAS2LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def nib_to_sitk_lps(nib_img, dtype=np.float32):
    """NiBabel画像（RAS）を3D Slicerと同一のLPS座標系SimpleITK画像へ変換"""
    data = np.asarray(nib_img.dataobj, dtype=dtype)
    if data.ndim == 4:
        data = np.squeeze(data, axis=-1)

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

    # ボクセルindex (i, j, k) -> LPS物理座標への4x4変換行列
    spacing = np.array(sitk_img.GetSpacing(), dtype=np.float64)
    origin = np.array(sitk_img.GetOrigin(), dtype=np.float64)
    direction = np.array(sitk_img.GetDirection(), dtype=np.float64).reshape(3, 3)

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = direction @ np.diag(spacing)
    mat[:3, 3] = origin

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


def polish_mesh(poly, keep_largest=True, taubin_iter=15, pass_band=0.1, decimate=0.0, fill_holes=True):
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

    if taubin_iter > 0:
        smoother = vtkWindowedSincPolyDataFilter()
        smoother.SetInputData(poly)
        smoother.SetNumberOfIterations(int(taubin_iter))
        smoother.SetPassBand(float(pass_band))
        smoother.BoundarySmoothingOff()
        smoother.FeatureEdgeSmoothingOff()
        smoother.NonManifoldSmoothingOn()
        smoother.NormalizeCoordinatesOn()
        smoother.Update()
        poly = smoother.GetOutput()

    if fill_holes:
        filler = vtkFillHolesFilter()
        filler.SetInputData(poly)
        filler.SetHoleSize(1000.0)
        filler.Update()
        poly = filler.GetOutput()

    tri = vtkTriangleFilter()
    tri.SetInputData(poly)
    tri.Update()
    poly = tri.GetOutput()

    if decimate > 0.0:
        dec = vtkDecimatePro()
        dec.SetInputData(poly)
        dec.SetTargetReduction(float(decimate))
        dec.PreserveTopologyOn()
        dec.Update()
        poly = dec.GetOutput()

    normals = vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.ConsistencyOn()
    normals.SplittingOff()
    normals.AutoOrientNormalsOn()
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
    print(f"  [STL出力] {os.path.basename(filepath)} (faces: {poly.GetNumberOfCells():,}, "
          f"LPS bounds: X[{b[0]:.1f},{b[1]:.1f}] Y[{b[2]:.1f},{b[3]:.1f}] Z[{b[4]:.1f},{b[5]:.1f}])")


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
    print(f"=== STL生成開始: {subject_dir} ===")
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
    lh_pial_path = pick_existing(subject_dir, ["surf/lh.pial", "surf/lh.pial.T1"])
    rh_pial_path = pick_existing(subject_dir, ["surf/rh.pial", "surf/rh.pial.T1"])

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

    # 3. バウンディングボックスでクロップ
    aseg_full = sitk.GetArrayFromImage(aseg_img)
    target_ids = [7, 8, 16, 17, 18, 46, 47, 53, 54]
    target_mask = np.isin(aseg_full, target_ids)
    if not np.any(target_mask):
        raise RuntimeError("対象ラベル（7,8,16,17,18,46,47,53,54）が見つかりません。")

    coords = np.argwhere(target_mask)
    pad = 8
    z0, y0, x0 = np.maximum(coords.min(axis=0) - pad, 0)
    z1, y1, x1 = np.minimum(coords.max(axis=0) + pad + 1, aseg_full.shape)
    roi_index = [int(x0), int(y0), int(z0)]
    roi_size = [int(x1 - x0), int(y1 - y0), int(z1 - z0)]

    t1_crop = sitk.RegionOfInterest(t1_img, size=roi_size, index=roi_index)
    aseg_crop = sitk.RegionOfInterest(aseg_img, size=roi_size, index=roi_index)
    cereb_crop = sitk.RegionOfInterest(cereb_img, size=roi_size, index=roi_index) if cereb_img else None

    # 4. しきい値自動算出
    t1_crop_arr = sitk.GetArrayFromImage(t1_crop)
    aseg_crop_arr = sitk.GetArrayFromImage(aseg_crop)
    gm_med = float(np.median(t1_crop_arr[np.isin(aseg_crop_arr, [8, 47])]))
    wm_med = float(np.median(t1_crop_arr[np.isin(aseg_crop_arr, [7, 46, 16])]))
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
    new_size = [int(round(osz * osp / nsp)) for osz, osp, nsp in zip(orig_size, orig_spacing, new_spacing)]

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
    # パートA：小脳＋脳幹（部位別マスク ＋ 薄い殻除去 ＋ CerebNet溝彫り）
    # --------------------------------------------------------------------------
    print("  [1/3] 小脳＋脳幹（クリーニング＋CerebNet溝彫り）を処理中...")
    cb_img = sitk.GetImageFromArray(np.isin(aseg_hi_arr, [7, 8, 46, 47]).astype(np.uint8))
    cb_img.CopyInformation(t1_hi)
    bs_img = sitk.GetImageFromArray((aseg_hi_arr == 16).astype(np.uint8))
    bs_img.CopyInformation(t1_hi)

    dist_cb = sitk.SignedMaurerDistanceMap(cb_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
    dist_bs = sitk.SignedMaurerDistanceMap(bs_img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
    dilated = (sitk.GetArrayFromImage(dist_cb) >= -float(CEREB_DILATE_MM)) | (
        sitk.GetArrayFromImage(dist_bs) >= -float(BRAINSTEM_DILATE_MM)
    )

    allowed_ids = [0, 4, 5, 7, 8, 14, 15, 16, 24, 43, 44, 46, 47, 72]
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
    # パートB：左右の海馬・扁桃体
    # --------------------------------------------------------------------------
    print("  [2/3] 左右の海馬・扁桃体を処理中...")
    ha_polys = []
    for side, labels in [("L", [17, 18]), ("R", [53, 54])]:
        ha_img = sitk.GetImageFromArray(np.isin(aseg_hi_arr, labels).astype(np.uint8))
        ha_img.CopyInformation(t1_hi)
        ha_clean = sitk.Cast(sitk.RelabelComponent(sitk.ConnectedComponent(ha_img), 50) > 0, sitk.sitkUInt8)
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

    # 統合STL出力
    appender = vtkAppendPolyData()
    appender.AddInputData(cb_bs_poly)
    for p in ha_polys:
        appender.AddInputData(p)
    appender.Update()
    cleaner = vtkCleanPolyData()
    cleaner.SetInputData(appender.GetOutput())
    cleaner.Update()
    write_stl(cleaner.GetOutput(), os.path.join(output_dir, "AutoBrain_ALL_Combined.stl"))

    # --------------------------------------------------------------------------
    # パートC：大脳 lh.pial / rh.pial のSTL出力（完全同一LPS座標）
    # --------------------------------------------------------------------------
    print("  [3/3] 大脳 lh.pial / rh.pial をSTL変換中...")
    for hemi, ppath in [("lh_pial.stl", lh_pial_path), ("rh_pial.stl", rh_pial_path)]:
        if ppath:
            pial_poly = convert_pial_to_lps_poly(ppath, t1_nib)
            write_stl(pial_poly, os.path.join(output_dir, hemi))
        else:
            print(f"  [警告] {hemi} の元サーフェスが見つかりませんでした（スキップ）")

    print(f"=== 完了: {output_dir} ===\n")


def main():
    parser = argparse.ArgumentParser(description="FastSurfer出力から3Dプリント用脳STLを自動生成")
    parser.add_argument("--subject_dir", required=True, help="FastSurfer症例出力ディレクトリ")
    parser.add_argument("--output_dir", required=True, help="STL出力先ディレクトリ")
    args = parser.parse_args()
    process_subject(args.subject_dir, args.output_dir)


if __name__ == "__main__":
    main()