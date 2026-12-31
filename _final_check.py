import py_compile
from pathlib import Path

yaml_text = """services:
  - type: web
    name: chromapatch-web-stable
    env: python
    plan: free
    buildCommand: pip install -r requirements.txt
    startCommand: python app.py
    envVars:
      - key: GROQ_API_KEY
        sync: false
      - key: MPLBACKEND
        value: Agg
"""
Path("render.yaml").write_text(yaml_text, encoding="utf-8")

files = [Path("app.py"), *sorted(Path("chromapatch").rglob("*.py"))]
for f in files:
    py_compile.compile(str(f), doraise=True)
print("SYNTAX OK:", len(files), "files")

leaks = [str(f) for f in files if "gsk_" in f.read_text(encoding="utf-8", errors="ignore")]
print("LEAK gsk_:", leaks)
print("PKL OK:", Path("runtime/models/HYBRID_20261219_153017.pkl").exists())