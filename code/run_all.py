"""Run the complete pipeline: data -> panel -> descriptives -> diagnostics -> tests -> estimation -> robustness
-> calibration -> inference checks -> Monte-Carlo summaries -> CCE anatomy -> PMG weak identification -> validation.

Usage (from the project root):
    python code/run_all.py              # everything using the cached Monte-Carlo draws in output/mc_r1/
    python code/run_all.py --download   # also refresh the raw data (World Bank, UNDP, WDI archives)
    python code/run_all.py --montecarlo # also re-run the Monte-Carlo study (all experiments, several hours on 12 cores)
                                        # and the size/power study of the cointegration and unit-root tests (~1 h)
The macro file output/tables/macros.tex (numbers quoted in the paper) is rebuilt from scratch on every run.
"""
import subprocess, sys, time, os
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
steps = []                                       # (script path, extra args)
if "--download" in sys.argv:
    steps += [(CODE / "01_download_data.py", []), (CODE / "01b_download_vintages.py", [])]
for f in ["02_build_panel.py", "03_descriptives.py", "04_diagnostics.py", "05_cointegration.py",
          "06_estimation.py", "07_causality.py", "08_robustness.py", "09_accounting.py", "12_calibration.py", "16_reliability_check.py", "14_inference_checks.py"]:
    steps.append((CODE / f, []))
if "--montecarlo" in sys.argv:
    steps.append((CODE / "10_montecarlo.py", ["run"]))
steps.append((CODE / "10_montecarlo.py", ["summarize"]))
steps.append((CODE / "15_pooled_targets.py", []))
steps.append((CODE / "11_cce_anatomy.py", []))
steps.append((CODE / "13_pmg_weakid.py", []))
steps.append((ROOT / "tests" / "validate_code.py", []))
steps.append((ROOT / "tests" / "export_validation.py", []))
steps.append((ROOT / "validation" / "compare_external.py", []))   # needs validation/external_results_r.csv (Rscript validation/check_r.R)
steps.append((ROOT / "tests" / "power_cointegration.py", ["500", "99"] if "--montecarlo" in sys.argv else ["summarize"]))

if "--keep-macros" not in sys.argv:                # rebuild the macro registry from scratch
    for f in (ROOT / "output" / "tables" / "macros.json", ROOT / "output" / "tables" / "macros.tex"):
        if f.exists():
            f.unlink()
env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore"}
for s, args in steps:
    t0 = time.time()
    tag = s.stem + ("_" + args[0] if args else "")
    print(f"\n=== {s.name} {' '.join(args)} ===", flush=True)
    log = ROOT / "output" / "logs" / (tag + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as fh:
        r = subprocess.run([sys.executable, str(s), *args], cwd=str(s.parent), env=env, stdout=fh, stderr=subprocess.STDOUT)
    print(f"   exit {r.returncode}  ({time.time() - t0:.0f}s)  log: {log.relative_to(ROOT)}", flush=True)
    if r.returncode != 0:
        print(log.read_text(encoding="utf-8")[-1500:])
        sys.exit(r.returncode)
print("\nDone. Copy output/tables and output/figures into the manuscript folder to compile it.")
