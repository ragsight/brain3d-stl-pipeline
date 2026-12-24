// ============================================================================
// Monitor-Top Brain Gallery - Universal Slim Rail (monitor_rail.scad)
// ----------------------------------------------------------------------------
// ・印刷向き : 天面を下（ビルドプレート側）にした状態で自動配置済み → サポート完全不要
// ・推奨素材 : マットブラック PLA / PLA+ / PETG（モニター枠に同化させる黒系推奨）
// ・推奨設定 : 積層 0.20mm / 壁 4層 / インフィル 25% / サポート OFF
// ・連結方法 : 左＝メスあり溝、右＝オスあり溝（右端用や1本単体時は enable_right_joint=false）
// ============================================================================

$fn = 64;

// --- 基本パラメータ（30%全脳・前後約51mm×幅約41mm に最適化した推奨値） ---
num_slots          = 3;      // 1レールあたりの脳配置数（3スロット×58mm = 全長174mm：220mmベッド余裕）
slot_pitch         = 58.0;   // ピン間隔 [mm]（30%脳を90°横向き回転しても隣と約7mm余裕あり）

rail_depth         = 54.0;   // レール前後奥行 [mm]（5〜45mm厚のモニター・曲面背面まで対応）
rail_thick         = 7.0;    // レール本体厚 [mm]（前面45°面取りにより正面見え掛かりは4.5mm）
front_chamfer      = 2.5;    // 正面エッジの45°面取り [mm]（正面からの存在感を極小化）

// 前面ベゼル引っ掛けリップ（狭額縁モニターの表示領域に被らない4.0mm設計）
front_lip_thick    = 3.0;    // 前面リップ厚 [mm]
front_lip_drop     = 4.0;    // ベゼル前面への垂れ下がり量 [mm]（極薄ベゼルなら3.0mmへ変更可）

// 円形ピン差し込みソケット（φ4.0mm印刷ピン / 市販φ4mm金属丸棒 兼用・底付き）
pin_y_from_bezel   = 16.0;   // ベゼル前面内壁からピン中心までの後方距離 [mm]（重心後方化で手前転倒ゼロ）
pin_socket_dia     = 4.20;   // ソケット内径 [mm]（φ4.0mmピンを程よく保持する軽圧入〜スナッグ設定）
pin_socket_depth   = 5.0;    // ソケット深さ [mm]（底肉厚 2.0mm 確保）
pin_socket_chamfer = 0.6;    // ピン挿入口の面取り [mm]

// 背面調整脚用 45°ラチェットダブテール溝（1レールに2本：左右の脚が独立スライドし曲面背面にも対応）
foot_track_x_off   = 29.0;   // 中心からのトラック左右オフセット [mm]（ピン位置 ±58, 0 と完全非干渉）
track_y_start      = 5.0;    // 溝の前端位置（ベゼル内壁からの距離 [mm]：5mm厚の極薄OLED対応）
track_deck_thick   = 2.0;    // 溝天井上のソリッド板厚 [mm]
track_w_wide       = 14.4;   // 溝奥の幅 [mm]
track_h_straight   = 2.2;    // 溝奥のストレート部高さ [mm]（歯高1.0mm＋スライド余裕）
track_h_bevel      = 2.8;    // 45°すぼまり高さ [mm]（開口幅 = 14.4 - 2*2.8 = 8.8mm）
tooth_pitch        = 2.5;    // ラチェット歯ピッチ [mm]
tooth_height       = 1.0;    // ラチェット歯高さ [mm]（45°三角歯・自重で確実にロック）

// 左右レール連結ダブテール設定（複数連結時は端の不要側だけ false にする）
enable_left_joint  = true;   // 左端：メスあり溝（単体使用でも目立たない）
enable_right_joint = true;   // 右端：オスあり溝（右端用・単体用なら false 推奨）
joint_y_center     = 22.0;   // 連結ダブテールのY中心位置 [mm]
joint_neck_w       = 11.0;   // 連結ダブテール首幅 [mm]
joint_head_w       = 16.0;   // 連結ダブテール頭幅 [mm]
joint_depth        = 6.5;    // 連結ダブテール突出長 [mm]
joint_clearance    = 0.18;   // 連結クリアランス（片側）[mm]

// --- 内部計算 ---
rail_len = num_slots * slot_pitch;
eps = 0.05;

// ============================================================================
// 造形座標系（印刷姿勢のまま定義：Z=0がレール天面＝ビルドプレート側、Z=rail_thickがレール底面）
// Y=0 がモニターベゼル前面の内壁。Y<0 が前面リップ、Y>0 がモニター上方〜背面方向。
// ============================================================================

module dovetail_2d(neck_w, head_w, depth, expand=0) {
    polygon(points = [
        [-eps,            -(neck_w/2 + expand)],
        [depth + expand,  -(head_w/2 + expand)],
        [depth + expand,   (head_w/2 + expand)],
        [-eps,             (neck_w/2 + expand)]
    ]);
}

module foot_track_cutout() {
    len_y = rail_depth - track_y_start + 1.0;
    z0 = track_deck_thick;
    z1 = z0 + track_h_straight;
    z2 = rail_thick + eps;
    w_open = track_w_wide - 2.0 * (z2 - z1);

    translate([0, track_y_start, 0])
    rotate([-90, 0, 0])
    linear_extrude(height = len_y)
        polygon(points = [
            [-track_w_wide/2, -z0],
            [ track_w_wide/2, -z0],
            [ track_w_wide/2, -z1],
            [ w_open/2,       -z2],
            [-w_open/2,       -z2],
            [-track_w_wide/2, -z1]
        ]);
}

module foot_track_teeth() {
    n_teeth = floor((rail_depth - track_y_start - 2.0) / tooth_pitch);
    for (i = [0 : n_teeth - 1]) {
        y_t = track_y_start + 1.0 + i * tooth_pitch;
        translate([-(track_w_wide/2 - 0.1), y_t, track_deck_thick - eps])
        rotate([0, 90, 0])
        linear_extrude(height = track_w_wide - 0.2)
            polygon(points = [
                [0,                     0],
                [-(tooth_height + eps), tooth_pitch * 0.5],
                [0,                     tooth_pitch]
            ]);
    }
}

module rail_body_raw() {
    lip_top_z = rail_thick + front_lip_drop;
    rotate([0, 90, 0])
    translate([0, 0, -rail_len/2])
    linear_extrude(height = rail_len)
        polygon(points = [
            [-front_chamfer,     -front_lip_thick],
            [0,                  -front_lip_thick + front_chamfer],
            [0,                   rail_depth - 1.5],
            [-1.5,                rail_depth],
            [-rail_thick,         rail_depth],
            [-rail_thick,         0],
            [-(lip_top_z - 0.8),  0],
            [-lip_top_z,         -0.8],
            [-lip_top_z,         -(front_lip_thick - 0.8)],
            [-(lip_top_z - 0.8), -front_lip_thick]
        ]);
}

module monitor_rail() {
    track_xs = (num_slots == 1) ? [0] :
               (num_slots == 2) ? [-slot_pitch/2, slot_pitch/2] :
                                  [-foot_track_x_off, foot_track_x_off];

    union() {
        difference() {
            union() {
                rail_body_raw();

                if (enable_right_joint) {
                    translate([rail_len/2, joint_y_center, 0])
                    linear_extrude(height = rail_thick)
                        dovetail_2d(joint_neck_w, joint_head_w, joint_depth, expand = -joint_clearance);
                }
            }

            if (enable_left_joint) {
                translate([-rail_len/2, joint_y_center, -eps])
                linear_extrude(height = rail_thick + 2*eps)
                    dovetail_2d(joint_neck_w, joint_head_w, joint_depth, expand = +joint_clearance);
            }

            // 脳ピン用 円形底付きソケット（Z=0面から +Z へ pin_socket_depth 掘る）
            for (i = [0 : num_slots - 1]) {
                px = -rail_len/2 + slot_pitch * (i + 0.5);
                translate([px, pin_y_from_bezel, -eps]) {
                    cylinder(h = pin_socket_depth + eps, d = pin_socket_dia);
                    cylinder(h = pin_socket_chamfer + eps,
                             d1 = pin_socket_dia + 2*pin_socket_chamfer,
                             d2 = pin_socket_dia);
                }
            }

            // 背面脚スライド用 45°ダブテール溝
            for (tx = track_xs) {
                translate([tx, 0, 0])
                    foot_track_cutout();
            }
        }

        // 溝内部の45°ラチェット歯
        for (tx = track_xs) {
            translate([tx, 0, 0])
                foot_track_teeth();
        }
    }
}

monitor_rail();
