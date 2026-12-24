// ============================================================================
// Monitor-Top Brain Gallery - 360° Rotatable High-Strength Pins (monitor_pins.scad)
// ----------------------------------------------------------------------------
// ・印刷向き : 片面を0.25mmだけフラットにした『平置き』配置 → サポート不要＆折れない長手積層
// ・回転機能 : 脳側の丸穴(φ4.35mm)に対して360°自由に回転可能（正面・斜め・小脳見せ自在）
// ・共通寸法 : レール差し込み 5.0mm ＋ 露出 22.0mm = 全長 27.0mm
//              （25〜40%全脳・小児脳・カット半割モデルのすべてに共通対応）
// ・推奨設定 : 積層 0.16mm / 壁 5層（実質100%ソリッド） / 通常PLA・PLA+・PETG推奨 / サポートOFF
// ※金属派の方は市販の φ4.0mm×27mm ステンレス/真鍮/カーボン丸棒でも完全互換です
// ============================================================================

$fn = 48;

// --- 基本パラメータ ---
num_straight_pins  = 6;      // 標準ストレートピンの出力本数（1レール3本＋予備3本）
num_tilted_pins    = 0;      // 軸位断など水平カットを見やすくする「前傾ピン」の本数（必要な時だけ1〜2に変更）

pin_dia            = 4.00;   // ピン軸径 [mm]（レール穴φ4.20mm / 脳穴φ4.35mm）
pin_rail_depth     = 5.0;    // レール差し込み深さ [mm]
pin_stickout       = 22.0;   // レール天面からのピン露出高 [mm]（generate_monitor_brain.py と同期）
pin_flat_cut       = 0.25;   // ベッド密着＆強度確保用の極小フラット削り量 [mm]（丸穴内で360°回転可）
pin_tip_chamfer    = 0.8;    // 両端の差し込み面取り [mm]
pin_spacing        = 9.0;    // 並べ間隔 [mm]

// 前傾ピン用設定（num_tilted_pins > 0 の場合のみ出力：軸位断カットモデルを前方へ傾けて見せる用）
tilt_angle_deg     = 40.0;   // 前傾角度 [度]
tilt_stem_h        = 9.0;    // 垂直立ち上がり部（レール5mm＋首4mm）[mm]
tilt_arm_len       = 14.0;   // 前傾アーム長（脳穴差し込み部）[mm]

pin_total_len = pin_rail_depth + pin_stickout;  // 27.0 mm

module straight_pin_flat() {
    r = pin_dia * 0.5;
    zc = r - pin_flat_cut;
    intersection() {
        translate([-pin_total_len/2, 0, zc])
        rotate([0, 90, 0])
        union() {
            cylinder(h = pin_tip_chamfer, r1 = r - pin_tip_chamfer*0.65, r2 = r);
            translate([0, 0, pin_tip_chamfer])
                cylinder(h = pin_total_len - 2*pin_tip_chamfer, r = r);
            translate([0, 0, pin_total_len - pin_tip_chamfer])
                cylinder(h = pin_tip_chamfer, r1 = r, r2 = r - pin_tip_chamfer*0.65);
        }
        translate([-pin_total_len, -pin_dia, 0])
            cube([pin_total_len*2, pin_dia*2, pin_dia*2]);
    }
}

module tilted_pin_flat() {
    // XY平面で40°曲げた前傾ピンを平置き（層が折れ曲がりに沿うため極めて高強度）
    r = pin_dia * 0.5;
    zc = r - pin_flat_cut;
    ang = tilt_angle_deg;
    intersection() {
        translate([0, 0, zc]) {
            hull() {
                translate([-tilt_stem_h, 0, 0])
                    sphere(r = r * 0.82);
                translate([-tilt_stem_h + 1.0, 0, 0])
                    sphere(r = r);
                sphere(r = r);
            }
            hull() {
                sphere(r = r);
                translate([cos(ang) * (tilt_arm_len - 1.0), sin(ang) * (tilt_arm_len - 1.0), 0])
                    sphere(r = r);
                translate([cos(ang) * tilt_arm_len, sin(ang) * tilt_arm_len, 0])
                    sphere(r = r * 0.82);
            }
        }
        translate([-40, -40, 0])
            cube([80, 80, 20]);
    }
}

if (num_straight_pins > 0) {
    for (i = [0 : num_straight_pins - 1]) {
        translate([0, i * pin_spacing, 0])
            straight_pin_flat();
    }
}

if (num_tilted_pins > 0) {
    y_start = num_straight_pins * pin_spacing + 8.0;
    for (j = [0 : num_tilted_pins - 1]) {
        translate([0, y_start + j * 18.0, 0])
            tilted_pin_flat();
    }
}
