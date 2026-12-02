# Experiment matrix for consolidated PMNet (physics_data.py + train_eval.py).
# Run from the folder with model.py, physics_data.py, and train_eval.py:   .\run_matrix_pmnet-v2.ps1
# 1) Put the options of YOUR small PMNet in $model (the first line printed by a run shows its parameter count).
# 2) A finished run (results.json exists) is skipped; an interrupted run resumes: you can stop and restart the script.
# 3) Comment out ("#") the stages you do not want to run yet.
$model = @("--width", "0.22")

# Precompute LoS, reflection, and diffraction geometry maps once if geom_cache does not exist yet
if (-not (Test-Path "geom_cache")) {
    python physics_data.py --out geom_cache --mask-valid-los --check
}

function Run($name, $extra) {
    if (Test-Path "runs/$name/results.json") { Write-Host "skip $name (done)"; return }
    python train_eval.py @model @extra --out "runs/$name"
}

# Stage 1, seed 0, base 7 input channels: loss function comparison
Run "pm_mse_nolos_s0"   @("--loss", "mse")
Run "pm_l1_nolos_s0"    @("--loss", "l1")
Run "pm_huber_nolos_s0" @("--loss", "huber")
Run "pm_combo_nolos_s0" @("--loss", "combo")

# Stage 2, seed 0: line-of-sight channel (--los) and asymmetric floor loss
Run "pm_mse_los_s0"        @("--loss", "mse", "--los", "--geom-cache", "geom_cache")
Run "pm_combo_los_s0"      @("--loss", "combo", "--los", "--geom-cache", "geom_cache")
Run "pm_combo_los_asym_s0" @("--loss", "combo", "--los", "--geom-cache", "geom_cache", "--floor-method", "asymmetric")

# Stage 3, seeds 1 and 2 for the key non-physics configurations (3 seeds total per setup)
foreach ($s in 1, 2) {
    Run "pm_mse_nolos_s$s"      @("--loss", "mse", "--seed", "$s")
    Run "pm_combo_nolos_s$s"    @("--loss", "combo", "--seed", "$s")
    Run "pm_combo_los_s$s"      @("--loss", "combo", "--los", "--geom-cache", "geom_cache", "--seed", "$s")
    Run "pm_combo_los_asym_s$s" @("--loss", "combo", "--los", "--geom-cache", "geom_cache", "--floor-method", "asymmetric", "--seed", "$s")
}

# Stage 4, seeds 0, 1, 2: physics-informed channels (--reflection and --diffraction)
# Includes ablation (reflection only, diffraction only, both) plus the full combo + asymmetric + physics setup
foreach ($s in 0, 1, 2) {
    if ($s -gt 0) { Run "pm_mse_los_s$s" @("--loss", "mse", "--los", "--geom-cache", "geom_cache", "--seed", "$s") }
    Run "pm_mse_los_refl_s$s"              @("--loss", "mse", "--los", "--reflection", "--geom-cache", "geom_cache", "--seed", "$s")
    Run "pm_mse_los_diff_s$s"              @("--loss", "mse", "--los", "--diffraction", "--geom-cache", "geom_cache", "--seed", "$s")
    Run "pm_mse_los_refl_diff_s$s"         @("--loss", "mse", "--los", "--reflection", "--diffraction", "--geom-cache", "geom_cache", "--seed", "$s")
    Run "pm_combo_los_asym_refl_diff_s$s"  @("--loss", "combo", "--los", "--reflection", "--diffraction", "--geom-cache", "geom_cache", "--floor-method", "asymmetric", "--seed", "$s")
}
