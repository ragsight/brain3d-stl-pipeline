# Brain 3D-Printable STL Auto Pipeline

頭部単純MRI（3D T1WI）の **DICOMフォルダ** または **NIfTIファイル** を `input/` に入れるだけで、**FastSurfer による脳解析から 3Dプリント用STL・断面観察用2色STL（脳室くり抜き済み）・PowerPoint用軽量GLB・回転アニメーション（MP4 / note用GIF）の書き出しまでを全自動実行**するDockerパイプラインです。

さらに付属の **動画・GIFスタジオ（`render_videos.py`）** を使うことで、生成済みのSTLから**左右傾きを自動補正した小脳萎縮観察回転・縦回転・仏壇開き（両扉）・本型観音開き・スライド半割**など、多彩なプレゼン・記事用MP4/GIFを1本あたり10〜20秒で追加生成できます。

3D Slicer や Blender などのGUIソフトを手動操作する必要はありません。Mac / Windows のどちらでも同じ品質のモデルとアニメーションを出力できます。

---

## 生成されるデータの特徴

1症例ごとに `output/<症例名>/` へ以下が自動出力されます。STLファイルはすべて座標系（LPS）が完全に一致しているため、そのまま3Dプリンター用スライサーソフトへドロップするだけでズレなく組み上がります。

### 1. 外形3Dプリント・造形用STL
* **`WholeBrain_Combined.stl`**（外形・単色プリント最推奨）：左右大脳・小脳・脳幹（大脳脚・視床下部含む）・左右海馬/扁桃体・脳梁を1ファイルに統合したモデル
  * **下部（大脳脚・視床下部 `VentralDC`）** と **上部（脳梁 `Corpus Callosum`）** の2点アンカー構造により、脳幹〜大脳・左右大脳半球間が強固に接合されます。
* **`lh_pial.stl` / `rh_pial.stl`**：左右大脳半球（脳溝が鮮明な pial サーフェス）
* **`AutoBrain_ALL_Combined.stl`**：左右小脳（白質＋灰白質）＋脳幹（大脳脚・視床下部含む）＋左右海馬・扁桃体の統合モデル
  * 小脳・脳幹はバイナリマスクではなく **T1WIの連続的な濃淡値から直接等値面抽出（0.5 mmアップサンプリング）** するため、橋・延髄・小脳の立体感が鮮明に出ます。
  * **CerebNet** の小葉境界を用いた主要小脳裂の自動強調と、辺縁の硬膜・静脈洞ノイズの自動クリーニングを組み込んでいます。
  * 海馬・扁桃体は3Dプリント時の脱落を防ぐため、大脳内側壁に密着する微膨張（初期値 `0.5 mm`）を行っています。
* **`parts/` フォルダ**：小脳＋脳幹、左・右海馬扁桃体、脳梁（`AutoBrain_CorpusCallosum.stl`）の個別STL（マルチカラー印刷や個別編集用）

### 2. 断面観察・マルチカラー2色断面用STL（`cut_models/` フォルダ）
スライサーの「カット」機能で好きな角度に切断するだけで、**拡大した側脳室下角の空洞・小脳萎縮・皮質形成異常（皮質肥厚・多小脳回・異所性灰白質など）**を断面で観察できる内部構造付きSTLです。トポロジー完全保持の多段軽量化（許容誤差 `0.20 mm` 以内）と非収縮平滑化により、軽快なスライサー操作と滑らかな表面を両立しています。
* **`CutReady_GrayMatter.stl`** ＋ **`CutReady_WhiteMatter.stl`**（マルチカラー2色断面用）：灰白質（皮質・深部灰白質）と白質（大脳白質・小脳活樹・脳幹・脳梁）の2パーツ分離モデル（脳室くり抜き済み・T1連続信号併用）
* **`CutReady_WholeBrain_HollowVentricles.stl`**（単色断面用）：脳室（側脳室・側脳室下角・第3/第4脳室）を空洞化した全脳統合モデル

### 3. プレゼン・SNS・記事共有用メディア（ライトグレー自動レンダリング）
* **`brain_spin.mp4`**（PowerPoint・LINE用）：ライトグレー・白背景・脳溝陰影強調（SSAO）付きの360度水平回転動画（720×720 / 24 fps / 5秒ループ / H.264）
* **`brain_spin_note.gif`**（note記事用）：noteの仕様に合わせて2パス最適化された軽量ループGIF（480×480 / 12 fps / 48色 / 3.0 MB以下へ自動最適化）
* **`WholeBrain_light.glb`**（PowerPoint 3D埋め込み用）：約14万ポリゴンに軽量化したライトグレー質感付き glTF 2.0 バイナリ（Y-up・原点中央揃え済み）
* **`videos/` フォルダ**（任意・動画スタジオ出力）：`make_videos_mac.command` / `make_videos_win.bat` で追加生成した各種アングル・仏壇開き・観音開き・半割断面の MP4 / note用GIF

---

## 動作環境・事前準備（初回のみ）

必要なものは **Docker Desktop** と **FreeSurfer無料ライセンス** の2つだけです（実行環境は FastSurfer v2.6.1（CPU: `cpu-v2.6.1` / GPU: `cu126-v2.6.1`、解像度 `VOX_SIZE=1.0` 固定）および実機検証済みの固定バージョンPythonライブラリで構成されています）。

### 1. 本ツールのダウンロード

#### 方法A：`git clone` で取得する（Macの方は推奨・権限設定不要）
ターミナル（Windowsはコマンドプロンプト）で保存先フォルダへ移動し、以下を実行します。Macでも実行権限が自動で付与され、セキュリティ警告も出ません。
```bash
git clone https://github.com/ragsight/brain3d-stl-pipeline.git
```

#### 方法B：ブラウザからZIPでダウンロードする
GitHubページ右上の **`<> Code` → `Download ZIP`** をクリックし、ダウンロードしたZIPファイルを解凍してください。

> **【Macで方法B（ZIP）を選んだ方のみ・初回だけ実施】**
>
> ブラウザからZIPでダウンロードしたファイルは、macOSのセキュリティ仕様により実行ブロックがかかります。以下の手順で初回のみロックを解除してください。
> 1. **ターミナル**を開き、`cd `（`cd` の後に半角スペース1つ）と入力する。
> 2. 解凍したフォルダをそのままターミナル画面へドラッグ＆ドロップし、`Enter` を押す。
> 3. 下の1行をコピー＆ペーストして `Enter` を押す（実行権限の付与と警告解除を一括で行います）。
>    ```bash
>    chmod +x run_mac.command make_videos_mac.command && xattr -d com.apple.quarantine run_mac.command make_videos_mac.command 2>/dev/null || true
>    ```

### 2. Docker Desktop のインストールとメモリ設定
1. [Docker Desktop](https://www.docker.com/products/docker-desktop/) をインストールして起動します。
2. Docker Desktop の **Settings → Resources** で、割り当てメモリを **最低 8 GB（推奨 10〜12 GB 以上）** に設定して **Apply & Restart** します。
   * ※Windows（WSL2）環境でメモリ上限が足りない場合は、`C:\Users\<ユーザー名>\.wslconfig` に以下を記載して再起動してください。
     ```ini
     [wsl2]
     memory=12GB
     ```
   * ※Apple Silicon Mac（M1〜M5）は Docker Desktop の **Settings → General → `Use Rosetta for x86_64/amd64 emulation on Apple Silicon`** を ON にしてください（OFF のままだと大幅に遅くなります）。

### 3. FreeSurfer 無料ライセンス（`license.txt`）の取得
1. [FreeSurfer 登録ページ](https://surfer.nmr.mgh.harvard.edu/registration.html) から無料登録すると、メールで `license.txt` が届きます。
2. 届いた **`license.txt`** を、このフォルダの直下（`run_mac.command` や `run_win.bat` と同じ階層）に配置してください。

---

## データの入れ方（DICOM / NIfTI 両対応）

`input/` フォルダの中にデータを入れます。**DICOM と NIfTI を混在させて複数症例をまとめて入れることも可能**です。

```text
input/
├── case01/                ← 【DICOMの場合】症例ごとにサブフォルダを作り、中に3D T1WIのDICOMを入れる
│   ├── IM_0001.dcm
│   ├── IM_0002.dcm
│   └── ...
├── case02/                ← 複数症例を並べて一括処理可能（サブフォルダ内が階層構造でもOK）
│   └── ...
├── case03.nii.gz          ← 【NIfTIの場合】そのまま input/ 直下に置く
└── case04.nii
```

### ⚠️ DICOMを入れる際の重要なルール
1. **必ず「症例ごとのサブフォルダ」に入れてください**
   * ⭕ 良い例：`input/case01/IM_0001.dcm ...`（フォルダ名 `case01` がそのまま出力名になります）
   * ❌ 悪い例：`input/IM_0001.dcm ...`（`input/` 直下に `.dcm` を裸で置くと処理されません）
2. **1フォルダにつき「3D T1WI の1シリーズのみ」を入れてください**
   * MPRAGE / TFE / FSPGR / BRAVO などの **等方性に近い3D T1WI（スライス厚 0.8〜1.2 mm 推奨）** のみを入れてください。
   * 同じフォルダに T2WI・FLAIR・DWI などの別シリーズが混在している場合、誤解析を防ぐため自動停止します（2Dスカウト画像は自動除外されます）。
   * DICOMファイル拡張子が `.dcm` でない場合（拡張子なしのPACS出力ファイル等）でもそのまま変換できます。
3. **フォルダ名・ファイル名は半角英数字と `_` のみにしてください**
   * 日本語やスペースを含めるとエラーの原因になります（例：`case_01`, `brain_2026`）。

---

## 実行手順（STL・GLB・基本動画の自動生成）

1. **Docker Desktop** が起動していることを確認します。
2. ランチャーをダブルクリックして実行します。
   * **Mac**：`run_mac.command` をダブルクリック
   * **Windows**：`run_win.bat` をダブルクリック
     * ※NVIDIA GPU 搭載のWindows PC（VRAM 4 GB以上推奨）で高速化したい場合は、`run_win.bat` をメモ帳で開き `set "USE_GPU=1"` に書き換えて保存してから実行してください（標準の `cu126-v2.6.1` は RTX 40系まで対応。RTX 50系の場合は `FASTSURFER_IMAGE_GPU` を `deepmi/fastsurfer:cu132-v2.6.1` へ変更してください）。
3. 初回のみ Docker イメージのダウンロード・ビルド（数分）が自動で走ります。
4. 完了後、**`output/<症例名>/`** に以下がすべて生成されます。
   * `WholeBrain_Combined.stl`（全脳統合STL・脳幹と脳梁の2点接合済み）
   * `lh_pial.stl` / `rh_pial.stl`（左右大脳STL）
   * `AutoBrain_ALL_Combined.stl`（小脳＋脳幹＋海馬・扁桃体STL）
   * `parts/`（部位別STL：小脳脳幹・左右海馬扁桃体・脳梁）
   * `cut_models/`（断面観察用STL：脳室くり抜き統合STL・灰白質/白質2パーツSTL）
   * `WholeBrain_light.glb`（PowerPoint 3D埋め込み用軽量GLB）
   * `brain_spin.mp4`（PowerPoint・LINE用回転動画）
   * `brain_spin_note.gif`（note記事用ループGIF）

### 所要時間の目安（1症例あたり）
* **CPU環境（MacBook / 一般的なPC）**：FastSurfer 約40〜90分 ＋ STL・断面モデル・GLB・動画生成 約2〜3分
* **NVIDIA GPU環境（Windows + `USE_GPU=1`）**：FastSurfer 約20〜30分 ＋ STL・断面モデル・GLB・動画生成 約2〜3分
* ※複数症例を `input/` に入れておけば夜間などにまとめて連続処理できます。

---

## カスタム動画・GIFスタジオ（`render_videos.py`）

`output/<症例名>/` にSTLが出力済みの症例から、**小脳萎縮観察・縦回転・仏壇開き・本型観音開き・スライド半割**の MP4 と note用軽量GIF（3.0 MB以下）を追加生成できます。既存のDockerイメージをそのまま使い、STLから直接レンダリングするため**コンテナ再ビルド不要・1本あたり約10〜20秒**で仕上がります。

### 起動方法（対話式ランチャー）
1. ランチャーをダブルクリックします。
   * **Mac**：`make_videos_mac.command`
   * **Windows**：`make_videos_win.bat`
2. 画面の案内に従って **症例番号** と **作りたい動画番号**（スペース区切りで複数可、または `all`）を入力します。
3. 断面系プリセットを選んだ場合のみ、以下の2点を確認します（回転系のみの場合はスキップされます）。
   * **断面露出後の左右スイング（`Y/n`）**
     * `Y`（初期値）：断面が開いたあとにゆっくり左右へ揺らし、脳室空洞や扉の立体感を強調（**note・SNS・一般向けデモ推奨**）。
     * `n`（`--no_swing`）：真正面でピタッと静止ホールドし、末尾 `_static` 付きで保存（**学会発表・左右差比較・読影解説推奨**）。
   * **残す側／扉側・蝶番側の反転（`y/N`）**
     * `N`（初期値・**通常はこちらを推奨**）：臨床MRIの冠状断と同じ左右向き（向かって左＝患者右）になり、小脳・脳幹・側脳室下角が中央に残ります。
     * `y`（`--flip_cut`）：残す側と開く側（または蝶番側）を反転し、末尾 `_flipped` 付きで保存します（右半球の矢状断内側面を見たい場合など）。
4. 完了後、**`output/<症例名>/videos/`** に MP4 と `*_note.gif` が保存されます。

### プリセット一覧（全11種類）

| 番号 | プリセット名 | 動き・見せ方 | 主な観察対象 |
|---|---|---|---|
| **1** | `cerebellum_spin` | **前傾 22°（お辞儀）＋ 後方スタート ＋ わずかに見上げ（-6°）で水平360°回転** | 片側小脳萎縮・小脳虫部・橋/延髄・後頭蓋窩 |
| **2** | `vertical_spin` | **縦360°回転**（前面 → 脳底・小脳下面 → 後面 → 頭頂面 → 前面） | 脳底面・頭頂面の左右差・前後方向の全体把握 |
| **3** | `coronal_doors` | **冠状断 仏壇開き**（位置・サイズ固定のまま、前方を正中2分割して両扉が開き中央断面を正面表示） | 側脳室下角拡大・海馬・皮質形成異常の左右差比較 |
| **4** | `scp_oblique_doors` | **上小脳脚 斜め冠状断 仏壇開き**（脳幹長軸に沿う約 18° 傾斜面で仏壇開き） | 上小脳脚・片側小脳萎縮・側脳室下角を1断面で同時観察 |
| **5** | `coronal_hinge` | **冠状断 本型観音開き**（側頭葉外側の縦軸を蝶番に前後2面が160°開き、画面いっぱいに並べて表示） | 前側断面と後側断面の両方を同時比較 |
| **6** | `scp_oblique_hinge` | **上小脳脚 斜め冠状断 本型観音開き**（約 18° 傾斜面で本型観音開き） | 上小脳脚・小脳・脳幹・側脳室下角の前後2面比較 |
| **7** | `coronal_split` | **冠状断 スライド半割**（前側が横へ退避し、後方2色断面＋脳室空洞が露出） | 側脳室下角・海馬・脳幹・皮質 |
| **8** | `scp_oblique_split` | **上小脳脚 斜め冠状断 スライド半割** | 上小脳脚・小脳・側脳室下角 |
| **9** | `sagittal_split` | **矢状断 スライド半割**（正中で右半球が退避し、左半球内側面が露出） | 脳梁・脳幹正中・小脳虫部・第4脳室 |
| **10** | `axial_split` | **軸位断（水平断）スライド半割**（頭頂側が退避し、上から見下ろす水平断面が露出） | 側脳室・基底核・視床・シルビウス裂・皮質 |
| **11** | `horizontal_spin` | 標準 水平360°回転（見下ろし 16°・傾き自動補正済み） | 全脳外観の標準プレゼン用 |

### 頭の傾き自動補正（`AUTO_LEVEL_HEAD = True`）
* MRI撮像時の頭の傾き（左右のロール・首振りヨー）をそのまま保持するSTLに対し、動画生成時は **`lh_pial.stl` と `rh_pial.stl` の間にある大脳縦裂（正中矢状面）を自動検出して水平・正面へ自動補正**します。
* 脳全体の重心ではなく大脳縦裂の面から正中線を求めるため、片側小脳萎縮や左右非対称がある症例でも正中が真っ直ぐ垂直に立ち、冠状断も左右対称に切れます。

### コマンドラインからの詳細カスタム（上級者向け）
`render_videos.py` 冒頭の `PRESET_CONFIG` を書き換えるほか、CLI引数で断面位置（`--offset_mm`）や角度を1ミリ・1度単位で指定して単発生成することも可能です。

```bash
docker run --rm --platform linux/amd64 \
  -u "$(id -u):$(id -g)" \
  -v "$PWD/render_videos.py:/app/render_videos.py:ro" \
  -v "$PWD/output:/stl_out" \
  brain-stl-builder:latest \
  /app/render_videos.py \
  --case_dir /stl_out/case01 \
  --presets coronal_doors scp_oblique_doors \
  --offset_mm 12.0 \
  --no_swing
```

主なCLIオプション：
* `--offset_mm <mm>`：切断面の前後/左右/上下オフセットを上書き（例：冠状断で `+12.0` にするとより後方・小脳寄り）
* `--open_deg <度>`：仏壇開き／本型観音開きの開き角度を上書き
* `--tilt_deg <度>` / `--elevation_deg <度>`：小脳観察回転の前傾角度・カメラ仰角を上書き
* `--swing_deg <度>` / `--no_swing`：断面露出後のスイング角度を変更、または静止ホールド
* `--flip_cut`：残す側／扉側（または蝶番側）を反転
* `--no_auto_level` / `--roll_deg <度>` / `--yaw_deg <度>`：自動水平補正のOFF、またはロール・ヨーの手動微調整

---

## 3Dプリントの推奨ワークフロー

### A. 外形モデルを単色で一発プリント（最手軽）
* **`WholeBrain_Combined.stl`** だけをスライサーへドロップします。
* 推奨設定：**壁ループ 3層 / ジャイロイドインフィル 12〜15% / ツリーサポート（ビルドプレートのみ）**。

### B. マルチカラーで「2色断面（灰白質＋白質＋脳室空洞）」をプリント
1. `output/<症例名>/cut_models/` から **`CutReady_GrayMatter.stl`** と **`CutReady_WhiteMatter.stl`** の**2ファイルだけ**を選択し、スライサーへ同時にドラッグ＆ドロップします。
   * ⚠️ `CutReady_WholeBrain_HollowVentricles.stl` は同じ空間を重複して占める単色用モデルのため、**同時にドロップしないでください**。
2. **「複数パーツを含む1つのオブジェクトとして読み込みますか？」** の確認ダイアログで **「はい（Yes）」** を選びます。
3. 灰白質（例：ライトグレー／ベージュ系）と白質（例：ホワイト／アイボリー系）に別々のフィラメントを割り当てます。
4. スライサーの **「カット（Cut）」** ツールで好きな角度（上小脳脚や側脳室下角を通る斜断面など）に切断し、**「切断面を下にして配置」** を選んで印刷します（観察したい断面がビルドプレートに完全接地し、サポート痕ゼロで綺麗に仕上がります）。

### C. 単色で「脳室空洞の断面」をプリント
* `cut_models/CutReady_WholeBrain_HollowVentricles.stl` **1ファイルだけ**をスライサーへドロップし、カットツールで好きな角度に切断して印刷します。

### D. 外形を部位別カラー（大脳／小脳・脳幹）で色分けプリント
* `lh_pial.stl`・`rh_pial.stl`・`parts/AutoBrain_CorpusCallosum.stl`（大脳色）と `AutoBrain_ALL_Combined.stl`（小脳・脳幹色）を1つの複数パーツオブジェクトとして同時に読み込み、色分けして印刷します。

---

## PowerPoint・note・LINE への貼り付け方

| 貼り付け先 | 使用ファイル | 手順 |
|---|---|---|
| **PowerPoint（動画・推奨）** | `brain_spin.mp4` / `videos/*.mp4` | スライドへドラッグ＆ドロップ →「再生」タブで **開始：自動** ＋ **停止するまで繰り返す** にチェック |
| **PowerPoint（3D操作）** | `WholeBrain_light.glb` | 「挿入」→「3Dモデル」で読み込み →「アニメーション」タブ→「強調効果」で **ターンテーブル** を設定 |
| **note** | `brain_spin_note.gif` / `videos/*_note.gif` | 記事編集画面の画像挿入からそのままアップロードするだけで自動ループ再生されます（3.0 MB以下に最適化済み） |
| **LINE** | `brain_spin.mp4` / `videos/*.mp4` | トーク画面へそのまま動画として送信（高画質・軽量でそのまま再生されます） |

---

## 仕上がりの微調整・再生成（1〜3分で再実行）

一度 FastSurfer の解析が終わった症例（`fastsurfer_out/<症例名>/` が存在するもの）は、再実行時に **FastSurfer を自動でスキップし、STL・断面モデル・GLB・動画生成だけやり直します。**

見た目やノイズ除去の強さを変えたい場合は、以下の手順で調整してください。

1. `generate_stls.py` 冒頭のパラメータを書き換えて保存します。
   * **断面モデルの灰白質／白質バランス調整**：大脳皮質を厚めにするなら `CUT_GM_WM_RATIO` を `0.56〜0.60` に上げる、小脳活樹（白質）を強調するなら `CUT_CB_GM_WM_RATIO` を `0.42〜0.46` に下げる
   * **断面モデルの滑らかさ・容量調整**：さらに滑らかにするなら `CUT_TAUBIN_ITERATIONS` を `28〜30`／`CUT_TAUBIN_PASSBAND` を `0.06` に調整。より軽くしたい場合は `CUT_MODEL_SPACING = 0.7` や `CUT_DECIMATE_REDUCTION = 0.80`（さらに高精細にするなら `0.5`、不要なら `EXPORT_CUT_MODELS = False`）
   * **脳幹〜大脳接合・脳梁ロックの切替**：`JOIN_VENTRAL_DC = False` / `ADD_CORPUS_CALLOSUM_JOINT = False`
   * **硬膜・静脈洞のゴミ除去強化**：`PREFER_BRAINMASK = True` にする、または `CLEAN_OPEN_MM` を `1.0` に上げる
   * **小脳の主要裂を強調**：`GROOVE_STRENGTH` を `0.85〜0.92` に上げる
   * **大脳表面の平滑化**：初期値は `PIAL_TAUBIN_ITERATIONS = 12`。さらに滑らかにするなら `15〜20` に上げる（無加工の原サーフェスにしたい場合は `0`）
   * **回転速度・角度・色・GIF上限**：1周の秒数 ＝ `VIDEO_FRAMES ÷ VIDEO_FPS`（ゆっくり8秒/周なら `VIDEO_FRAMES = 192`）、見下ろし角度は `VIDEO_ELEVATION_DEG`、色は `BRAIN_COLOR_SRGB`・`VIDEO_BG_COLOR`、note用GIFの上限容量は `GIF_TARGET_MAX_MB`（初期値 `3.0` MB）
   * **STL・断面モデルだけ高速に作り直したい**：`EXPORT_LIGHT_GLB = False` および `RENDER_SPIN_MEDIA = False` にする
2. 再度 `run_mac.command` / `run_win.bat` を実行します（変更を検知してコンテナが自動更新され、調整済みのデータが出力されます）。

---

## トラブルシューティング

| 症状・エラー | 原因と対処法 |
|---|---|
| 【Mac】`アクセス権がありません` または `開発元が未確認のため開けません` と出る | 上記「方法B」の解除コマンド（`chmod +x run_mac.command make_videos_mac.command && xattr -d com.apple.quarantine run_mac.command make_videos_mac.command`）を1回実行してください。それでも開けない場合は、ターミナルでこのフォルダへ移動し **`bash run_mac.command`**（動画スタジオは **`bash make_videos_mac.command`**）と打つと確実に起動します。 |
| `フォルダ内に複数の3Dシリーズ/再構成画像が混在しています` | DICOMフォルダ内にT1WI以外のシリーズ（T2WI/FLAIR等）や別の再構成画像が入っています。3D T1WIの1シリーズのみ残して再実行してください。 |
| FastSurferの途中で `Killed` / メモリ不足エラーになる | Docker Desktop のメモリ割り当て不足です。割り当てを 10〜12 GB 以上に増やし、必要ならランチャー内の `THREADS=2` に下げてください。 |
| 0.7812 mm 等の端数解像度MRIで `conform.py` エラーが出る | 最新の `run_mac.command` / `run_win.bat` では `VOX_SIZE=1.0` を明示指定して FastSurfer v2.6.1 の丸め不整合を回避しています。途中停止したフォルダは次回起動時に自動で初期化されてやり直されます。 |
| `input/` に置いたファイルが認識されない | DICOMファイルをサブフォルダに入れず直置きしていないか、ファイル名に全角文字・スペースが入っていないか確認してください。 |
| 過去に解析済みのFastSurfer出力から断面2色STLや動画だけ作りたい | `fastsurfer_out/<症例名>/` に解析済みフォルダをそのまま置いて `run_mac.command` / `run_win.bat` を実行してください（`input/` へのファイル配置は不要です）。※出力済みSTLしか残っていない場合は内部構造を再構築できないため、元MRIから再実行してください。 |

---

## 注意事項・免責

* 本ツールは教育・可視化・3D造形支援を目的としており、医療機器・診断用途ではありません。
* 患者のDICOM/NIfTIデータおよび `license.txt` は `.gitignore` で除外設定していますが、リポジトリへコミット・公開する際は個人情報（PHI）が含まれないよう十分ご注意ください。
* 本パイプラインは [FastSurfer](https://github.com/Deep-MI/FastSurfer)（Apache 2.0）、[dcm2niix](https://github.com/rordenlab/dcm2niix)（BSD）、[FFmpeg](https://ffmpeg.org/) を利用しています。研究・発表等で利用する場合は各ツールのライセンスおよび引用規約に従ってください。