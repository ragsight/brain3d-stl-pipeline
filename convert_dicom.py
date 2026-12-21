#!/usr/bin/env python3
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile


def convert_dicom_folder(dicom_dir, output_nifti):
    os.makedirs(os.path.dirname(os.path.abspath(output_nifti)), exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        # -z y: .nii.gz出力 / -b n: JSON不要 / -x n: 自動クロップ無効 / -i y: スカウト・派生画像を無視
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

        # スライス間隔不均一時に生成される _Eq_1 ペアを自動整理
        if len(niftis) > 1:
            eq_files = [p for p in niftis if "_Eq_" in os.path.basename(p)]
            non_eq = [p for p in niftis if "_Eq_" not in os.path.basename(p)]
            if len(eq_files) == 1 and len(non_eq) == 1:
                print(f"  [DICOM変換] 等間隔補正版を自動選択しました: {os.path.basename(eq_files[0])}")
                selected = eq_files[0]
            else:
                names = "\n    - ".join(os.path.basename(p) for p in niftis)
                raise RuntimeError(
                    f"フォルダ内に複数のMRIシリーズが混在しています ({dicom_dir}):\n"
                    f"    - {names}\n"
                    "誤解析を防ぐため停止しました。1フォルダにつき『3D T1WI の1シリーズのみ』を入れて再実行してください。"
                )
        else:
            selected = niftis[0]

        shutil.move(selected, output_nifti)
        print(f"  [DICOM変換] 完了 -> {os.path.basename(output_nifti)}")


def main():
    parser = argparse.ArgumentParser(description="単一シリーズのDICOMフォルダをNIfTI(.nii.gz)へ安全に変換")
    parser.add_argument("--dicom_dir", required=True, help="DICOMフォルダパス")
    parser.add_argument("--output_nifti", required=True, help="出力先 .nii.gz パス")
    args = parser.parse_args()
    convert_dicom_folder(args.dicom_dir, args.output_nifti)


if __name__ == "__main__":
    main()