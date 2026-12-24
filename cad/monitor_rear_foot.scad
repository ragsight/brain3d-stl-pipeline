// ============================================================================
// Monitor-Top Brain Gallery - Ratchet Rear Support Foot (monitor_rear_foot.scad)
// ----------------------------------------------------------------------------
// ・印刷向き : 横倒し（X面をビルドプレートへ密着）で自動配置済み → サポート完全不要＆最強強度
// ・個数     : 1レールにつき2個使用（デフォルト num_feet = 2 で1回印刷完結）
// ・調整方法 : レールの後ろから溝へ差し込み、モニター背面に当てて離すだけで歯が自動ロック
// ・推奨設定 : 積層 0.20mm / 壁 4層 / インフィル 30% / サポート OFF
// ・仕上げ   : 脚先端のモニター接触面（平坦部）に 1mm厚の滑り止めゴムテープを貼ると盤石
// ============================================================================

$fn = 48;

// --- 基本パラメータ（monitor_rail.scad と完全一致させる） ---
num_feet           = 2;      // 1回で並べて出力する脚の個数（1レール＝2個）
foot_spacing       = 45.0;   // 複数印刷時の間隔 [mm]（幅37mm＋余白8mm）

leg_drop           = 32.0;   // モニター背面への垂れ下がり長さ [mm]（曲面背面にも安定接地）
leg_thick          = 6.5;    // 脚の前後厚み [mm]
slider_len         = 20.0;   // 溝内スライダー長 [mm]（傾きモーメントで確実に歯が噛み合う長さ）

// スライダー断面寸法（monitor_rail.scad の45°ダブテール溝と完全整合）
slider_w_wide      = 11.4;   // 溝奥の翼幅 [mm]（開口8.8mmに対し片側1.3mm抜け止め）
slider_w_neck      = 8.0;    // 溝開口を通る首幅 [mm]（開口8.8mmに対し片側0.4mm余裕）
slider_h_body      = 1.1;    // 翼ストレート部高さ [mm]
tooth_pitch        = 2.5;    // ラチェット歯ピッチ [mm]（レールと同一）
tooth_height       = 1.0;    // ラチェット歯高さ [mm]
neck_height        = 2.9;    // 翼下面〜レール底面(Z=0)までの首高さ [mm]

eps = 0.05;

// ============================================================================
// 設計座標（直立使用時基準 → 最後に横倒し回転して Z_min = 0 へ自動着地）
//   X : 左右幅（-slider_w_wide/2 .. +slider_w_wide/2）
//   Y : 前後（Y=0 が脚前面＝モニター背面へ当たる面、+Y が後方）
//   Z : 上下（Z=0 がレール底面、+Z がレール溝内部、-Z がモニター背面へ垂れる脚）
// ============================================================================

module slider_teeth_2d() {
    z_base = neck_height + slider_h_body;
    n_t = floor((slider_len - 2.0) / tooth_pitch);
    for (i = [0 : n_t - 1]) {
        y0 = 1.0 + i * tooth_pitch;
        polygon(points = [
            [y0,                    z_base - eps],
            [y0 + tooth_pitch*0.5,  z_base + tooth_height],
            [y0 + tooth_pitch,      z_base - eps]
        ]);
    }
}

module single_rear_foot_upright() {
    z_sh_bot = neck_height;
    z_sh_top = neck_height + slider_h_body;
    flare_h = (slider_w_wide - slider_w_neck) * 0.5;  // 1.7mm (45°遷移)
    leg_root_y = min(slider_len, leg_thick + 5.0);    // 11.5mm

    union() {
        // 1) スライダー本体（幅 slider_w_wide：溝奥の抜け止め翼＋ラチェット歯）
        translate([-slider_w_wide/2, 0, 0])
        rotate([90, 0, 90])
        linear_extrude(height = slider_w_wide) {
            union() {
                polygon(points = [
                    [0,          z_sh_bot],
                    [slider_len, z_sh_bot],
                    [slider_len, z_sh_top],
                    [0,          z_sh_top]
                ]);
                slider_teeth_2d();
            }
        }

        // 2) 首部（幅 slider_w_neck：溝開口8.8mmを片側0.4mm余裕で通過）
        translate([-slider_w_neck/2, 0, 0])
        rotate([90, 0, 90])
        linear_extrude(height = slider_w_neck) {
            polygon(points = [
                [0,          -flare_h - 0.5],
                [leg_root_y, -flare_h - 0.5],
                [slider_len,  0],
                [slider_len,  z_sh_bot + eps],
                [0,           z_sh_bot + eps]
            ]);
        }

        // 3) 背面垂れ下がり脚（幅 slider_w_wide＝翼と同幅のため横倒し時に全面がベッド密着！）
        translate([-slider_w_wide/2, 0, 0])
        rotate([90, 0, 90])
        linear_extrude(height = slider_w_wide) {
            polygon(points = [
                [0,                -flare_h],
                [leg_root_y,       -flare_h],
                [leg_thick + 1.5,  -leg_drop + 4.0],
                [leg_thick,        -leg_drop],
                [1.0,              -leg_drop],
                [0,                -leg_drop + 1.5]
            ]);
        }

        // 4) 首(8.0mm)から脚(11.4mm)への45°補強テーパー（幅・Y座標を厳密一致）
        hull() {
            translate([-slider_w_neck/2, 0, -eps])
                cube([slider_w_neck, leg_root_y, 0.2]);
            translate([-slider_w_wide/2, 0, -flare_h - 0.1])
                cube([slider_w_wide, leg_root_y, 0.2]);
        }
    }
}

module single_rear_foot_print_ready() {
    // 横倒し（X軸を +Z へ回転）にしてビルドプレート Z=0 へ完全着地
    translate([0, 0, slider_w_wide/2])
    rotate([0, -90, 0])
        single_rear_foot_upright();
}

for (i = [0 : num_feet - 1]) {
    translate([i * foot_spacing, 0, 0])
        single_rear_foot_print_ready();
}
