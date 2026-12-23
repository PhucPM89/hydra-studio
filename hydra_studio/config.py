from __future__ import annotations

import json
import secrets
import shutil
import threading
from pathlib import Path
from typing import Any, Dict

# Production user data directory — strictly separated from d:\sram-plastic engine source code!
APP_DATA_DIR = (Path.home() / ".hydra_studio").resolve()
DEFAULT_WORKSPACE_DIR = (Path.home() / "HYDRA_Workspace").resolve()
CONFIG_PATH = APP_DATA_DIR / "config.json"
DB_PATH = APP_DATA_DIR / "history.db"
LEGACY_DB_PATH = Path(__file__).resolve().parent / "history.db"


class AppConfig:
    """Thread-safe persistent production settings (Auth token, Cloud provider, Engine prefs)."""

    def __init__(self, path: Path = CONFIG_PATH) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = self._load_or_init()

    def _defaults(self) -> Dict[str, Any]:
        return {
            "api_key": "hydra-" + secrets.token_urlsafe(24),
            "engine_profile": "v11",      # "v11" (2.19 bpw, 16.6 tok/s) | "v12" (3.25 bpw, PPL 14.57)
            "tail_thresh": 0.0,
            "default_provider": "local",  # "local" | "cloud"
            "cloud_base_url": "https://api.openai.com/v1",
            "cloud_api_key": "",
            "cloud_model": "gpt-4o-mini",
            "allow_remote_tools": False,  # Extra safety: disable shell/write tools over public tunnel unless enabled
        }

    def _load_or_init(self) -> Dict[str, Any]:
        base = self._defaults()
        if self.path.exists():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    base.update(saved)
            except Exception:
                pass
        self._save_unlocked(base)
        return base

    def _save_unlocked(self, data: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def snapshot(self, mask_secrets: bool = True) -> Dict[str, Any]:
        with self._lock:
            out = dict(self._data)
        if mask_secrets and out.get("cloud_api_key"):
            k = out["cloud_api_key"]
            out["cloud_api_key_masked"] = (k[:6] + "..." + k[-4:]) if len(k) > 12 else "****"
            out["has_cloud_key"] = True
            del out["cloud_api_key"]
        elif mask_secrets:
            out["cloud_api_key_masked"] = ""
            out["has_cloud_key"] = False
            out.pop("cloud_api_key", None)
        return out

    def update(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            for k, v in patch.items():
                if v is not None and k in self._defaults():
                    self._data[k] = v
            self._save_unlocked(self._data)
        return self.snapshot(mask_secrets=True)

    def rotate_api_key(self) -> str:
        with self._lock:
            self._data["api_key"] = "hydra-" + secrets.token_urlsafe(24)
            self._save_unlocked(self._data)
            return self._data["api_key"]


def migrate_legacy_db_if_needed() -> None:
    """One-time safe copy of legacy history.db from source dir into ~/.hydra_studio/history.db."""
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DB_PATH.exists() and LEGACY_DB_PATH.exists():
        try:
            shutil.copy2(LEGACY_DB_PATH, DB_PATH)
        except Exception:
            pass
