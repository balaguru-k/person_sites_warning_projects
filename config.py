"""
config.py — Configuration management with persistent JSON file.
"""

import os
import json

CONFIG_FILE = os.path.join(os.path.dirname(__file__), "config.json")

DEFAULTS = {
    "TWILIO_ACCOUNT_SID":       "",
    "TWILIO_AUTH_TOKEN":        "",
    "TWILIO_FROM_NUMBER":       "",        
    "DWELL_THRESHOLD_SECONDS":  60,
    "FACE_SIMILARITY_THRESHOLD": 0.55,
    "YOLO_CONFIDENCE":          0.5,
    "DB_PATH": os.path.join(os.path.dirname(__file__), "face_alerts.db"),
}


class Config:
    def __init__(self):
        self._data = dict(DEFAULTS)
        self._load()

    def _load(self):
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r") as f:
                    saved = json.load(f)
                    self._data.update(saved)
            except Exception:
                pass
        for key in DEFAULTS:# Loop through every key: TWILIO_ACCOUNT
            env_val = os.environ.get(key)# Check if that key exists as an environment variable
            if env_val is not None: # If it does exist
                self._data[key] = env_val# Use that value (highest priority)

    def update(self, **kwargs):
        # Fixed mapping — keys match what app.py passes
        mapping = {
            "twilio_account_sid":  "TWILIO_ACCOUNT_SID",
            "twilio_auth_token":   "TWILIO_AUTH_TOKEN",
            "twilio_from_number":  "TWILIO_FROM_NUMBER",
            "dwell_threshold":     "DWELL_THRESHOLD_SECONDS",
            "similarity_thresh":   "FACE_SIMILARITY_THRESHOLD",
            "yolo_conf":           "YOLO_CONFIDENCE",
        }
        for k, v in kwargs.items():
            cfg_key = mapping.get(k, k.upper())
            if cfg_key in self._data:
                self._data[cfg_key] = v

        with open(CONFIG_FILE, "w") as f:
            json.dump(self._data, f, indent=2)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        upper = name.upper()
        if upper in self._data:
            return self._data[upper]
        raise AttributeError(f"Config has no attribute: {name}")

    def get(self, key, default=None):
        return self._data.get(key, default)
