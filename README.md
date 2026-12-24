# Brain 3D-Printable STL Auto Pipeline

頭部単純MRI（3D T1WI）の **DICOMフォルダ** または **NIfTIファイル** を `input/` に入れるだけで、**FastSurfer による脳解析から 3Dプリント用STL・断面観察用2色STL（脳室くり抜き済み）・PowerPoint用軽量GLB・回転アニメーション（MP4 / note用GIF）の書き出しまでを全自動実行**するDockerパイプラインです。

さらに、生成済みのSTLデータをそのまま活用できる **6つの専用スタジオツール** と **モニター上展示用OpenSCADデータ（`cad/`）** を同梱しており、Mac / Windows それぞれ **統合ランチャー1本（`Start_Mac.command` / `Start_Win.bat`）** から全機能をメニュー選択で呼び出せます。

1. **カスタム動画・GIFスタジオ（`scripts/render_videos.py`）**：左右傾きを自動補正した小脳萎縮観察回転・縦回転・仏壇開き（両扉）・本型観音開き・スライド半割など全11種の MP4 / note用GIF を1本10〜20秒で生成
2. **経時萎縮 3D動画スタジオ（`scripts/render_longitudinal.py`）**：同一患者の複数時点MRIを6自由度剛体位置合わせし、2×2マルチパネル＋単画面で萎縮の進行を可視化（初回ゴースト・年齢／経過年数表示切替対応）
3. **専用フローティング台座生成（`scripts/generate_stand.py`）**：40%縮小や100%実寸など任意の縮小率に合わせて、萎縮脳・術後脳にもフィットするサポート不要の3点トライポッド台座を自動生成
4. **仏壇開きメロンパン入れ生成（`scripts/generate_melonpan_case.py`）**：包装メロンパンをそのまま収納できる仏壇開き脳ケース（赤道密着フラッシュ蝶番・ネオジム磁石ポケット・`φ164 mm` スイープスタンド・D断面ピン一式）を自動生成
5. **マトリョーシカ入れ子脳生成（`scripts/generate_nested_brain.py`）**：メロンパン入れ内部の空洞にぴったり収まり、開くと中からもう1つの脳が現れる入れ子用ミニ脳STLを自動生成
6. **モニター上ギャラリー用 脳STL生成（`scripts/generate_monitor_brain.py` ＋ `cad/`）**：接着剤・ネジ不要の汎用スリムレール（360°回転円形ピン式）に症例を並べて飾れる30%全脳・2色カット脳STLを自動生成

3D Slicer や Blender などのGUIソフトを手動操作する必要はありません。Mac / Windows のどちらでも同じ品質のモデルとアニメーションを出力できます。

---

## リポジトリ構成

```text
brain3d-stl-pipeline/
├── Start_Mac.command          ← 【Mac】これ1本をダブルクリックして全機能を実行
├── Start_Win.bat              ← 【Windows】これ1本をダブルクリックして全機能を実行
├── Dockerfile                 ← 解析・レンダリング用コンテナ定義（バージョン完全固定）
├── .dockerignore              ← ビルド時に scripts/ 以外の大容量データを除外
├── .gitignore                 ← 医用画像・出力STL・license.txt をGit管理から除外
├── README.md
├── input/                     ← DICOMフォルダまたはNIfTIファイルの投入先
├── cad/                       ← モニター上ギャラリー用 汎用レール一式（OpenSCAD）
│   ├── monitor_rail.scad      ← 連結式スリムレール（3スロット×58mm・45°ラチェット溝）
│   ├── monitor_rear_foot.scad ← ツールレス背面調整脚×2（5〜45mm厚・曲面背面対応）
│   └── monitor_pins.scad      ← 360°回転ピン×6（平置き高強度・軸位断用40°前傾ピン切替可）
└── scripts/                   ← 各機能のPythonスクリプト本体
    ├── convert_dicom.py
    ├── generate_stls.py
    ├── render_videos.py
    ├── render_longitudinal.py
    ├── generate_stand.py
    ├── generate_melonpan_case.py
    ├── generate_nested_brain.py
    └── generate_monitor_brain.py
```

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
スライサーの「カット」機能で好きな角度に切断するだけで、**拡大した側脳室下角の空洞・小脳萎縮・皮質形成異常（皮質肥厚・多小脳回・異所性灰白質など）**を断面で観察できる内部構造付きSTLです。
* **`CutReady_GrayMatter.stl`** ＋ **`CutReady_WhiteMatter.stl`**（マルチカラー2色断面用）：灰白質（皮質・視床・基底核・海馬・扁桃体）と白質（大脳白質・小脳活樹・脳梁・腹側間脳 `VentralDC`・脳幹）の2パーツ分離モデル（脳室くり抜き済み・T1連続信号併用）
* **`CutReady_WholeBrain_HollowVentricles.stl`**（単色断面用）：脳室（側脳室・側脳室下角・第3/第4脳室）を空洞化した全脳統合モデル

### 3. プレゼン・SNS・記事共有用メディア（ライトグレー自動レンダリング）
* **`brain_spin.mp4`**（PowerPoint・LINE用）：ライトグレー・白背景・脳溝陰影強調（SSAO）付きの360度水平回転動画（720×720 / 24 fps / 5秒ループ / H.264）
* **`brain_spin_note.gif`**（note記事用）：noteの仕様に合わせて2パス最適化された軽量ループGIF（480×480 / 12 fps / 48色 / 3.0 MB以下へ自動最適化）
* **`WholeBrain_light.glb`**（PowerPoint 3D埋め込み用）：約14万ポリゴンに軽量化したライトグレー質感付き glTF 2.0 バイナリ（Y-up・原点中央揃え済み）

### 4. 追加スタジオツールの出力先
* **`output/<症例名>/videos/`**：カスタム動画・GIFスタジオ（メニュー `[2]`）
* **`output/longitudinal/<患者ID>/`**：経時萎縮 3D動画スタジオ（メニュー `[3]`）
* **`output/<症例名>/stands/`**：専用フローティング台座STL ＆ 4面プレビューPNG（メニュー `[4]`）
* **`output/<症例名>/melonpan_case/`**：仏壇開きメロンパン入れ全5パーツSTL・マトリョーシカ入れ子脳STL ＆ 4面プレビューPNG（メニュー `[5]` / `[6]`）
* **`output/<症例名>/monitor_gallery/`**：モニター上ギャラリー用 30%全脳／2色カットSTL ＆ 4面装着プレビューPNG（メニュー `[7]`）

---

## 動作環境・事前準備（初回のみ）

必要なものは **Docker Desktop** と **FreeSurfer無料ライセンス** の2つだけです（実行環境は FastSurfer v2.6.1（CPU: `cpu-v2.6.1` / GPU: `cu126-v2.6.1`、解像度 `VOX_SIZE=1.0` 固定）および実機検証済みの固定バージョンPythonライブラリで構成されています）。

### 1. 本ツールのダウンロード

#### 方法A：`git clone` で取得する（Macの方は推奨・権限設定不要）
```bash
git clone https://github.com/ragsight/brain3d-stl-pipeline.git
```

#### 方法B：ブラウザからZIPでダウンロードする
GitHubページ右上の **`Code` → `Download ZIP`** をクリックし、解凍してください。

> **【Macで方法B（ZIP）を選んだ方のみ・初回だけ実施】**
>
> ターミナルで解凍フォルダへ移動し、以下を1回実行して実行権限付与と検疫属性解除を行います。
> ```bash
> chmod +x Start_Mac.command && xattr -d com.apple.quarantine Start_Mac.command 2>/dev/null || true
> ```

### 2. Docker Desktop のインストールとメモリ設定
1. [Docker Desktop](https://www.docker.com/products/docker-desktop/) をインストールして起動します。
2. **Settings → Resources** で割り当てメモリを **最低 8 GB（推奨 10〜12 GB 以上）** に設定して **Apply & Restart** します。
   * ※Windows（WSL2）環境でメモリ上限が足りない場合は、`C:\Users\<ユーザー名>\.wslconfig` に以下を記載して再起動してください。
     ```ini
     [wsl2]
     memory=12GB
     ```
   * ※Apple Silicon Mac（M1〜M5）は **Settings → General → `Use Rosetta for x86_64/amd64 emulation on Apple Silicon`** を ON にしてください。

### 3. FreeSurfer 無料ライセンス（`license.txt`）の取得
1. [FreeSurfer 登録ページ](https://surfer.nmr.mgh.harvard.edu/registration.html) から無料登録すると、メールで `license.txt` が届きます。
2. 届いた **`license.txt`** を、このフォルダ直下（`Start_Mac.command` / `Start_Win.bat` と同じ階層）に配置してください。

---

## データの入れ方（DICOM / NIfTI 両対応）

`input/` フォルダの中にデータを入れます。**DICOM と NIfTI を混在させて複数症例をまとめて入れることも可能**です。

```text
input/
├── 0001_PLAN_05y/         ← 【DICOMの場合】症例ごとにサブフォルダを作り、中に3D T1WIのDICOMを入れる
│   ├── IM_0001.dcm
│   └── ...
├── 0001_PLAN_08y/         ← 経時動画を作る場合は末尾に「_年齢（ゼロ埋め2桁）」を付けると自動認識
│   └── ...
├── case03.nii.gz          ← 【NIfTIの場合】そのまま input/ 直下に置く
└── case04.nii
```

### ⚠️ DICOMを入れる際の重要なルール
1. **必ず「症例ごとのサブフォルダ」に入れてください**（`input/` 直下に `.dcm` を裸で置くと処理されません）。
2. **1フォルダにつき「3D T1WI の1シリーズのみ」**（スライス厚 0.8〜1.2 mm 推奨）を入れてください。別シリーズ（T2WI/FLAIR等）が混在すると誤解析防止のため自動停止します（2Dスカウト画像は自動除外）。
3. **フォルダ名・ファイル名は半角英数字と `_` のみ**にしてください。経時動画を作る場合は **`<患者ID>_<疾患名>_<年齢>`**（例：`0001_PLAN_05y`, `0001_PLAN_08y`, `0001_PLAN_11y06m`）にすると自動でグループ化・年齢順ソートされます。

---

## 起動方法（統合ランチャー）

1. **Docker Desktop** が起動していることを確認します。
2. 統合ランチャーをダブルクリックしてメニューから実行したい番号を選びます（終了時にメニューへ戻るため、複数ツールの連続実行も可能です）。
   * **Mac**：**`Start_Mac.command`** をダブルクリック
   * **Windows**：**`Start_Win.bat`** をダブルクリック
     * ※NVIDIA GPU 搭載のWindows PC（VRAM 4 GB以上推奨）で高速化したい場合は、`Start_Win.bat` をメモ帳で開き `set "USE_GPU=1"` に書き換えて保存してください（RTX 50系の場合は `FASTSURFER_IMAGE_GPU` を `deepmi/fastsurfer:cu132-v2.6.1` へ変更）。

```text
  [1] MRI解析 → STL・GLB・基本回転動画の一括生成 (FastSurfer + STL)
  [2] カスタム動画・GIFスタジオ (11種アングル・仏壇開き・観音開き)
  [3] 経時萎縮 3D動画・GIFスタジオ (同一患者の複数時点比較)
  [4] 専用フローティング台座 STL生成 (40%縮小・100%実寸など任意対応)
  [5] 仏壇開きメロンパン入れ STL一式生成 (ケース＋スタンド＋ピン)
  [6] マトリョーシカ入れ子脳 STL生成 (メロンパン入れ内部専用)
  [7] モニター上ギャラリー用 脳STL生成 (30%全脳・2色カット／汎用レール対応)
  [b] Dockerコンテナを再ビルド (Dockerfile更新時)
  [q] 終了
```

### CLI（コマンドライン）から直接呼び出すことも可能
```bash
# 例（Mac。Windowsは ./Start_Mac.command を Start_Win.bat に読み替え）
./Start_Mac.command run
./Start_Mac.command videos --case_dir /stl_out/case01 --presets cerebellum_spin coronal_doors --no_swing
./Start_Mac.command stand --case_dir /stl_out/case01 --scale 40
./Start_Mac.command melonpan --case_dir /stl_out/case01 --ballast_recess
./Start_Mac.command nested --case_dir /stl_out/case01
./Start_Mac.command monitor --case_dir /stl_out/case01 --mode whole --scale 30
./Start_Mac.command monitor --case_dir /stl_out/case01 --mode coronal_2color --scale 30
```

### メイン解析（`[1]`）の所要時間目安（1症例あたり）
* **CPU環境（MacBook / 一般的なPC）**：FastSurfer 約40〜90分 ＋ STL・断面モデル・GLB・動画生成 約2〜3分
* **NVIDIA GPU環境（Windows + `USE_GPU=1`）**：FastSurfer 約20〜30分 ＋ STL・断面モデル・GLB・動画生成 約2〜3分

---

## 各スタジオツールの詳細

### メニュー `[2]`：カスタム動画・GIFスタジオ（`scripts/render_videos.py`）
`output/<症例名>/` のSTLから、頭の傾きを自動水平補正した全11種類の MP4 / note用軽量GIF（3.0 MB以下）を生成します（1本10〜20秒）。

| 番号 | プリセット名 | 動き・見せ方 | 主な観察対象 |
|---|---|---|---|
| **1** | `cerebellum_spin` | **前傾 22°＋後方スタート＋見上げ（-6°）で水平360°回転** | 片側小脳萎縮・小脳虫部・橋/延髄 |
| **2** | `vertical_spin` | **縦360°回転**（前面→脳底/小脳→後面→頭頂→前面） | 脳底面・頭頂面の左右差・全体把握 |
| **3** | `coronal_doors` | **冠状断 仏壇開き**（前方2分割が開き中央断面を正面表示） | 側脳室下角拡大・海馬・皮質形成異常 |
| **4** | `scp_oblique_doors` | **上小脳脚 斜め冠状断 仏壇開き**（脳幹軸に沿う約 18° 傾斜） | 上小脳脚・片側小脳萎縮・側脳室下角 |
| **5** | `coronal_hinge` | **冠状断 本型観音開き**（前後2面が160°開いて並列表示） | 前側断面と後側断面の同時比較 |
| **6** | `scp_oblique_hinge` | **上小脳脚 斜め冠状断 本型観音開き**（約 18° 傾斜面） | 上小脳脚・小脳・脳幹の前後2面比較 |
| **7** | `coronal_split` | **冠状断 スライド半割**（前側退避・2色断面＋脳室空洞） | 側脳室下角・海馬・脳幹・皮質 |
| **8** | `scp_oblique_split` | **上小脳脚 斜め冠状断 スライド半割** | 上小脳脚・小脳・側脳室下角 |
| **9** | `sagittal_split` | **矢状断 スライド半割**（正中2色断面） | 脳梁・脳幹正中・小脳虫部・第4脳室 |
| **10** | `axial_split` | **軸位断（水平断）スライド半割**（上面視2色断面） | 側脳室・基底核・視床・シルビウス裂 |
| **11** | `horizontal_spin` | 標準 水平360°回転（見下ろし 16°・傾き自動補正済み） | 全脳外観の標準プレゼン用 |

---

### メニュー `[3]`：経時萎縮 3D動画スタジオ（`scripts/render_longitudinal.py`）
同一患者の複数時点データから **6自由度剛体位置合わせ（スケール1.0固定）** で全時点を初回基準空間へ揃え、カメラ完全固定で萎縮の進行を可視化します（出力先：`output/longitudinal/<患者ID>/`）。
* **2×2 マルチパネル同期動画**（小脳後方・冠状断2色・正中矢状断2色・全脳斜め上）＋ **各視点の高精細単画面（720×720）** を一括出力。
* **初回ゴースト（ON/OFF切替）** ＆ **時間表示切替（年齢のみ / 匿名公開用の経過年数 `+Xy`）** に対応。

---

### メニュー `[4]`：専用フローティング台座生成（`scripts/generate_stand.py`）
任意の縮小率（初期値 `40%` / 実寸 `100%` 等）・前傾角度（`0°` / `15°`）・底面ID刻印に合わせて、萎縮脳や術後欠損脳にもフィットする **サポート不要の3点トライポッド台座** と 4面完成予想図PNG を生成します（出力先：`output/<症例名>/stands/`）。
* スライサーには **100%のまま** 配置し、**サポートOFF / 壁ループ3層 / インフィル25〜40%**（100%脳用は50%以上推奨）で印刷してください。

---

### メニュー `[5]`：仏壇開きメロンパン入れ生成（`scripts/generate_melonpan_case.py`）
包装されたままのメロンパンを水平収納できる仏壇開き脳ケース＋大型スイープスタンド＋ピン一式（全5パーツ＋4面プレビューPNG）を自動生成します（出力先：`output/<症例名>/melonpan_case/`）。

| ファイル名 | 内容 | 印刷・組み立てのポイント |
|---|---|---|
| `MelonpanBrain_BackBody.stl` | 背面本体（水平棚＋45°ドーム天井＋赤道密着フラッシュ上下ナックル＋磁石穴4＋ホゾ穴） | **STLそのままの正立で印刷**。ツリーサポート（ビルドプレートのみ・ピン穴/磁石穴はサポート禁止） |
| `MelonpanBrain_DoorLeft.stl` / `DoorRight.stl` | 左右前扉（中央ナックル＋磁石穴各2） | **正立で印刷**。ツリーサポート＋転倒防止ブリム `8〜10 mm` |
| `MelonpanBrain_Stand.stl`（おもり溝ON時は `*_Ballast.stl`） | 着脱式スイープスタンド（直径 `164 mm`・回転防止ホゾ・横ピン穴） | **サポート不要**。通常PLA/PETG推奨（壁4〜5層・インフィル40%以上） |
| `MelonpanBrain_HardwarePins.stl` | 蝶番ピン×2本（`φ3.2 mm`）＋スタンド固定ピン×1本（`φ4.0 mm`） | **サポート不要**（D断面・平置き）。通常PLA/PETG推奨 |

* **シルクPLA印刷のコツ：** 脳3パーツをすべて同じ「正立」で揃え、壁ループ **4層**・外側壁速度 **`40〜60 mm/s` 固定**・上面Z距離 `0.20〜0.24 mm` にすると、光沢の色ズレとサポート癒着を防げます。スタンドとピンは層間強度の高い通常PLA/PETGを推奨します。
* **市販部品互換（ホームセンター・100均）：**
  * 磁石ポケット（深さ `3.7 mm`・片手開閉最適化済み）：市販定番 **`φ6 × 3 mm` ネオジム磁石**（計8個）
  * 蝶番ピン穴（`φ3.5 mm`・底付き段付き穴＋底面押出穴）：付属ピンまたは市販 **M3 × 40 mm 小ねじ** / **`φ3 mm` 金属丸棒**
  * スタンド固定ロックピン穴（`φ4.3 mm`）：付属ピンまたは市販 **M4 × 40 mm ボルト＋ナット**（分解不要なら2液エポキシ接着が最強）
  * オプションおもりザグリ（`--ballast_recess` または対話メニューでON・サポート不要）：**JIS M16 並 平座金（`φ32 × 2.6 mm`）× 16枚（約190 g）** または **建築用丸座金 M12用（`φ32 × 3.2 mm`）× 16枚（約270 g）** に対応。

---

### メニュー `[6]`：マトリョーシカ入れ子脳生成（`scripts/generate_nested_brain.py`）
メロンパン入れ（メニュー `[5]`）の空洞にぴったり収まる縮小サイズの脳モデル（底面フラット処理・詳細脳溝保持／スムース切替・自動最適フィット縮尺算出）と 4面プレビューPNG を自動生成します（出力先：`output/<症例名>/melonpan_case/`）。

---

### メニュー `[7]`：モニター上ギャラリー用 脳STL生成（`scripts/generate_monitor_brain.py` ＋ `cad/`）
モニター上端へ **接着剤・ネジ不要** で固定できる汎用スリムレールに、30%縮小（前後約 `51 mm`・約 `19 g`）の脳モデルをピン直挿しで並べて飾れるギャラリーキットです。症例が増えたら脳モデルだけ印刷して差し替え・増設できます（出力先：`output/<症例名>/monitor_gallery/`）。

#### 1. 脳モデルの生成（メニュー `[7]`）
* **全脳モード（`whole`・基本推奨）**：正中水平補正＋30%縮小＋3D重心直下へ **360°回転可能な円形ピン穴（`φ4.35 mm`・入口45°面取り・45°円錐天井）** を自動くり抜き。全症例でレールからの浮き（最小 `4.0 mm`）・差し込み深さ（約 `10 mm`）を統一します。
* **2色カットモード（`coronal_2color` / `scp_oblique_2color` / `sagittal_2color`）**：厚肉ソリッド差分（`Whole_HollowVentricles \ WM`）＋外側皮質最小肉厚保護（`0.62 mm`）＋厳密離散ガウス平滑化（`SURFACE_SMOOTH_VOX = 1.35`）により、30%縮小でも皮質の破れや階段状段差のない滑らかな2色モデル（`*_GM.stl` ＋ `*_WM.stl`）を同時出力します。
* **印刷設定（脳側）**：積層 `0.16 mm`・壁 `3〜4層`・インフィル `15%`（ジャイロイド）・ツリーサポート（ビルドプレートのみ）。**底面の丸穴（`φ4.35 mm`）だけサポート禁止ペイント** をかけて印刷してください。

#### 2. 汎用レール一式の作成（`cad/*.scad`・すべてサポート完全不要）
各ファイルを OpenSCAD で開き **`F6`（レンダリング）→ STLエクスポート** するだけで印刷最適な姿勢で出力されます。

| ファイル名 | 内容・特徴 | 推奨印刷設定 |
|---|---|---|
| `cad/monitor_rail.scad` | 3スロット×`58 mm` ピッチ（全長 `174 mm`）・前面リップ `4.0 mm`・左右連結ダブテール付き（※単体や右端用は `enable_right_joint = false;`） | 天面下・**マットブラック PLA/PETG**・積層 `0.20 mm`・壁4層・インフィル25%・**サポートOFF** |
| `cad/monitor_rear_foot.scad` | ツールレス45°ラチェット背面脚×2（`5〜45 mm` 厚・曲面背面対応、自重で自動ロック） | 横倒し・**マットブラック PLA/PETG**・積層 `0.20 mm`・壁4層・インフィル30%・**サポートOFF** |
| `cad/monitor_pins.scad` | `φ4.0 × 27 mm`（露出 `22 mm`）360°回転ピン×6本。市販 **`φ4.0 × 27 mm` 金属／カーボン丸棒** とも完全互換。軸位断カットを見やすくする **40°前傾ピン** も `num_tilted_pins = 1;` で出力可能 | 平置き・通常PLA/PLA+/PETG（シルクPLA不可）・積層 `0.16 mm`・壁5層・**サポートOFF** |

* **仕上げのコツ：** 前面リップ内側と背面脚先端のフラット面に **`1 mm` 厚の滑り止めゴムテープ** を貼ると、傷防止と横ズレ防止になり安定します。

---

## 3Dプリントの推奨ワークフロー（通常モデル）

* **単色外形プリント：** `WholeBrain_Combined.stl` をドロップ（壁3層 / ジャイロイド12〜15% / ツリーサポート・ビルドプレートのみ）。
* **マルチカラー2色断面プリント：** `cut_models/` から **`CutReady_GrayMatter.stl`** と **`CutReady_WhiteMatter.stl`** の**2ファイルだけ**を同時にドロップ → 複数パーツオブジェクトとして読み込み → 2色を割り当てて「カット」ツールで切断・切断面を下にして印刷。
* **単色・脳室空洞断面プリント：** `cut_models/CutReady_WholeBrain_HollowVentricles.stl` を1ファイルだけドロップしてカット印刷。

---

## PowerPoint・note・LINE への貼り付け方

| 貼り付け先 | 使用ファイル | 手順 |
|---|---|---|
| **PowerPoint（動画・推奨）** | `brain_spin.mp4` / `videos/*.mp4` / `longitudinal/**/*.mp4` | スライドへドロップ →「再生」タブで **開始：自動** ＋ **停止するまで繰り返す** |
| **PowerPoint（3D操作）** | `WholeBrain_light.glb` | 「挿入」→「3Dモデル」→「アニメーション」→「ターンテーブル」 |
| **note** | `*_note.gif` | 記事編集画面の画像挿入からアップロード（3.0 MB以下・自動ループ） |
| **LINE** | `*.mp4` | トーク画面へそのまま動画送信 |

---

## 仕上がりの微調整・再生成（1〜3分で再実行）

一度 FastSurfer が完了した症例（`fastsurfer_out/<症例名>/` が存在するもの）は、再実行時に **FastSurfer を自動スキップして STL・GLB・動画生成だけやり直します。**
`scripts/generate_stls.py`（または各ツール `scripts/*.py`）の冒頭パラメータを書き換えて保存し、そのまま `Start_Mac.command` / `Start_Win.bat` を再実行するだけで即反映されます（コンテナ再ビルド不要）。

---

## トラブルシューティング

| 症状・エラー | 原因と対処法 |
|---|---|
| 【Mac】`アクセス権がありません` / `開発元が未確認のため開けません` | `chmod +x Start_Mac.command && xattr -d com.apple.quarantine Start_Mac.command` を1回実行してください。ターミナルから `bash Start_Mac.command` でも確実に起動します。 |
| `フォルダ内に複数の3Dシリーズ/再構成画像が混在しています` | DICOMフォルダ内に3D T1WI以外のシリーズが入っています。1シリーズのみ残して再実行してください。 |
| FastSurferの途中で `Killed` / メモリ不足になる | Docker Desktop のメモリ割り当てを 10〜12 GB 以上に増やし、必要ならランチャー冒頭の `THREADS=2` に下げてください。 |
| 0.7812 mm 等の端数解像度MRIで `conform.py` エラーが出る | `VOX_SIZE=1.0` 固定で回避済みです。途中停止フォルダも次回起動時に自動初期化されます。 |
| 解析済み FastSurfer 出力から STL・動画だけ作りたい | `fastsurfer_out/<症例名>/` へフォルダを置き、メニュー `[1]` を実行してください（`input/` への配置不要）。 |

---

## 注意事項・免責

* 本ツールは教育・可視化・3D造形支援を目的としており、医療機器・診断用途ではありません。
* 患者のDICOM/NIfTIデータおよび `license.txt` は `.gitignore` で除外設定していますが、リポジトリへコミット・公開する際は個人情報（PHI）が含まれないよう十分ご注意ください。
* 本パイプラインは [FastSurfer](https://github.com/Deep-MI/FastSurfer)（Apache 2.0）、[dcm2niix](https://github.com/rordenlab/dcm2niix)（BSD）、[FFmpeg](https://ffmpeg.org/) を利用しています。研究・発表等で利用する場合は各ツールのライセンスおよび引用規約に従ってください。