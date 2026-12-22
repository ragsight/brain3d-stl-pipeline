#!/usr/bin/env python3
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import nibabel as nib


def get_shape_str(path):
    try:
        hdr = nib.load(path).header
        return f"shape={hdr.get_data_shape()}, zoom={tuple(round(float(z), 2) for z in hdr.get_zooms()[:3])}"
    except Exception:
        return "shape=unknown"


def is_3d_volume(path, min_slices=32):
    try:
        shape = nib.load(path).header.get_data_shape()
        return len(shape) >= 3 and min(shape[:3]) >= min_slices
    except Exception:
        return True


def convert_dicom_folder(dicom_dir, output_nifti):
    out_abs = os.path.abspath(output_nifti)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = [
            "dcm2niix",
            "-z", "y",
            "-b", "n",
            "-x", "n",
            "-i", "y",
            "-o", tmpdir,
            "-f", "series_%s",
            dicom_dir,
        ]
        print(f"  [DICOM変換] dcm2niix 実行中: {dicom_dir}")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError(f"dcm2niix がエラーで終了しました (code={proc.returncode})")

        niftis = sorted(glob.glob(os.path.join(tmpdir, "*.nii.gz")))
        if not niftis:
            raise RuntimeError(
                f"DICOMからNIfTIを生成できませんでした: {dicom_dir}\n"
                "フォルダ内に有効な3D T1WIのDICOMファイルが入っているか確認してください。"
            )

        # 複数生成時はまず2Dスカウト等（最小軸<32）を除外
        if len(niftis) > 1:
            vols_3d = [p for p in niftis if is_3d_volume(p, min_slices=32)]
            if len(vols_3d) >= 1 and len(vols_3d) < len(niftis):
                print(f"  [DICOM変換] スカウト/2D画像 {len(niftis) - len(vols_3d)} 件を除外しました。")
                niftis = vols_3d

        # スライス間隔不均一時に生成される _Eq_ ペアを自動整理
        if len(niftis) > 1:
            eq_files = [p for p in niftis if "_Eq_" in os.path.basename(p)]
            non_eq = [p for p in niftis if "_Eq_" not in os.path.basename(p)]
            if len(eq_files) == 1 and len(non_eq) == 1:
                print(f"  [DICOM変換] 等間隔補正版を自動選択しました: {os.path.basename(eq_files[0])}")
                selected = eq_files[0]
            else:
                details = "\n    - ".join(f"{os.path.basename(p)} ({get_shape_str(p)})" for p in niftis)
                raise RuntimeError(
                    f"フォルダ内に複数の3Dシリーズ/再構成画像が混在しています ({dicom_dir}):\n"
                    f"    - {details}\n"
                    "誤解析を防ぐため停止しました。1フォルダにつき『3D T1WI の1シリーズのみ』を入れて再実行してください。"
                )
        else:
            selected = niftis[0]

        # bind mount先での権限エラー＆中断時の破損ファイル残留を防ぐ原子的コピー
        tmp_out = out_abs + ".part"
        try:
            shutil.copyfile(selected, tmp_out)
            os.replace(tmp_out, out_abs)
        except Exception:
            if os.path.exists(tmp_out):
                try:
                    os.remove(tmp_out)
                except OSError:
                    pass
            raise

        print(f"  [DICOM変換] 完了 -> {os.path.basename(out_abs)} ({get_shape_str(out_abs)})")


def main():
    parser = argparse.ArgumentParser(description="単一シリーズのDICOMフォルダをNIfTI(.nii.gz)へ安全に変換")
    parser.add_argument("--dicom_dir", required=True, help="DICOMフォルダパス")
    parser.add_argument("--output_nifti", required=True, help="出力先 .nii.gz パス")
    args = parser.parse_args()
    convert_dicom_folder(args.dicom_dir, args.output_nifti)


if __name__ == "__main__":
    main()