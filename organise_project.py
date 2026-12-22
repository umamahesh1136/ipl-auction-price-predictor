"""Organise the project folder into the layout required by the project document.

Run from inside the project folder (Anaconda Prompt):

    python organise_project.py          -> PREVIEW only, nothing is moved
    python organise_project.py --run    -> backup, then move files

Close the notebook first (File -> Close and Shut Down Notebook).
"""
import datetime
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEMPLATES = ROOT / "templates"
DRY_RUN = "--run" not in sys.argv

# ----------------------------------------------------------------------------- RULES
FOLDERS = ["data/processed", "notebooks", "src", "src/_old", "models", "app", "app/_old", "reports"]
KEEP_AT_ROOT = {"requirements.txt", "README.md", ".gitignore", "organise_project.py"}
STRUCTURE_DIRS = {"data", "notebooks", "src", "models", "app", "reports", "templates"}

RENAME = {                       # exact file name -> new place (and name)
    "features.py": "src/preprocessing.py",
    "save_model.py": "src/train.py",
    "app.py": "app/app.py",
    "model.joblib": "models/model.pkl",
}
MOVE_DIRS = {"eda_graphs": "reports/eda_graphs", "model_graphs": "reports/model_graphs"}
PROCESSED = {"ipl_auction_clean.csv", "ipl_auction_encoded.csv", "ipl_auction_features.csv",
             "ipl_auction_outliers_treated.csv", "train.csv", "test.csv", "train_scaled.csv", "test_scaled.csv"}
REPORT_CSV = {"outlier_report.csv", "model_comparison.csv", "tuning_results.csv",
              "final_evaluation.csv", "baseline_results.csv"}
REPORT_EXT = {".docx", ".pdf", ".png", ".jpg", ".pptx"}


def destination(path: Path):
    """Return the new relative location of a root-level item, or None to leave it."""
    name, low = path.name, path.name.lower()
    if name.startswith(".") or name in KEEP_AT_ROOT or name in STRUCTURE_DIRS:
        return None
    if name in RENAME:
        return RENAME[name]
    if path.is_dir():
        return MOVE_DIRS.get(name)
    if path.suffix == ".ipynb":
        return f"notebooks/{name}"
    if path.suffix == ".csv":
        if "performance_analytics" in low:
            return f"data/{name}"
        if name in REPORT_CSV:
            return f"reports/{name}"
        return f"data/processed/{name}"          # every other CSV is a processed/split file
    if path.suffix in REPORT_EXT:
        return f"reports/{name}"
    if path.suffix == ".py":
        return f"src/{name}"
    if path.suffix in {".pkl", ".joblib"}:
        return f"models/{name}"
    return None


# ----------------------------------------------------------------------------- PLAN
plan = []
for item in sorted(ROOT.iterdir()):
    dest = destination(item)
    if dest:
        plan.append((item, ROOT / dest))
left_alone = [p.name for p in sorted(ROOT.iterdir())
              if destination(p) is None and not p.name.startswith(".")
              and p.name not in KEEP_AT_ROOT | STRUCTURE_DIRS]

print(("PREVIEW (nothing will be moved)" if DRY_RUN else "RUNNING") + f"  |  folder: {ROOT}\n")
for src, dst in plan:
    print(f"  {src.name:42s} ->  {dst.relative_to(ROOT).as_posix()}")
if left_alone:
    print("\nLeft where they are:", ", ".join(left_alone))
if not any("performance_analytics" in s.name.lower() for s, _ in plan) and not list((ROOT / "data").glob("*performance_analytics*.csv")):
    print("\n⚠️  The original IPL_Auction_Player_Performance_Analytics.csv was not found in this folder.\n"
          "    Copy it into the data/ folder yourself before running src/train.py.")
if DRY_RUN:
    print("\nLooks right? Run again with:  python organise_project.py --run")
    sys.exit()

# ----------------------------------------------------------------------------- BACKUP + MOVE
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
backup = shutil.make_archive(str(ROOT.parent / f"{ROOT.name}_backup_{stamp}"), "zip", ROOT.parent, ROOT.name)
print("\n💾 Backup saved:", backup)

for f in FOLDERS:
    (ROOT / f).mkdir(parents=True, exist_ok=True)
(ROOT / "src" / "__init__.py").touch()

moved, skipped = 0, []
for src, dst in plan:
    if dst.exists():
        skipped.append(f"{src.name} (destination already exists)"); continue
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst)); moved += 1
    except PermissionError:
        skipped.append(f"{src.name} (file is open in another program, close it and run again)")
print(f"Moved {moved} items.")
for s in skipped:
    print("  ⚠️ skipped:", s)

# ----------------------------------------------------------------------------- SOURCE FILES
def install_template(template_name, dest_rel, old_dir):
    """Put the tested template in place; keep the previous version in an _old folder."""
    dest = ROOT / dest_rel
    if dest.exists():
        old = ROOT / old_dir / f"{dest.stem}_old{dest.suffix}"
        shutil.copy2(dest, old)
    shutil.copy2(TEMPLATES / template_name, dest)

if TEMPLATES.exists():
    for t in ["preprocessing.py", "train.py", "predict.py"]:
        install_template(t, f"src/{t}", "src/_old")
    if not (ROOT / "README.md").exists():
        shutil.copy2(TEMPLATES / "README.md", ROOT / "README.md")
    if not (ROOT / ".gitignore").exists():
        shutil.copy2(TEMPLATES / ".gitignore", ROOT / ".gitignore")
    print("✅ Wrote src/preprocessing.py, src/train.py, src/predict.py (old versions kept in src/_old/)")
else:
    print("⚠️ templates/ folder not found, so the src files were not written.")

# ----------------------------------------------------------------------------- PATCH app/app.py
app_file = ROOT / "app" / "app.py"
if app_file.exists():
    text = app_file.read_text(encoding="utf-8")
    if "parents[1]" not in text:                        # not patched before
        shutil.copy2(app_file, ROOT / "app" / "_old" / "app_old.py")
        header = ("import sys\nfrom pathlib import Path\n"
                  "ROOT = Path(__file__).resolve().parents[1]      # project folder\n"
                  "sys.path.insert(0, str(ROOT))\n\n")
        text = re.sub(r"from\s+features\s+import", "from src.preprocessing import", text)
        text = re.sub(r"^import\s+features\b", "from src import preprocessing as features", text, flags=re.M)
        text = re.sub(r"joblib\.load\(\s*([\"'])[^\"']*\1\s*\)", 'joblib.load(ROOT / "models" / "model.pkl")', text)
        app_file.write_text(header + text, encoding="utf-8")
        print("✅ Patched app/app.py (paths + imports). Original kept in app/_old/app_old.py")

print("\nNEXT:  python src/train.py     (re-saves models/model.pkl)   then   streamlit run app/app.py")
