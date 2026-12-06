"""Centralized path constants for rsi_analysis package."""

from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PKG_DIR.parent
REPO_ROOT = PROJECT_DIR.parent
RESOURCES_DIR = PKG_DIR / "resources"
