"""Keep writable orchestration state separate from the analyzer's bundled snapshot."""
from pathlib import Path
from rsi_analysis.paths_util import PROJECT_DIR as ANALYSIS_DIR, RESOURCES_DIR as ANALYSIS_RESOURCES

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_DIR.parent
RESOURCES_DIR = Path(__file__).resolve().parent / "resources"
METHODS_BASE = ANALYSIS_RESOURCES / "methods.json"
ANALYSIS_MAIN = ANALYSIS_DIR / "rsi_analysis" / "cli" / "main.py"
if (ANALYSIS_DIR / "pyproject.toml").is_file() and (ANALYSIS_DIR / "main.py").is_file():
    ANALYSIS_MAIN = ANALYSIS_DIR / "main.py"
