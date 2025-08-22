#!/usr/bin/env python3
"""
Simple and clean face database implementation.
"""

import json
import pickle
import logging
from pathlib import Path
from typing import Dict, Any
import numpy as np

from interfaces import FaceDatabase
from config import Config

logger = logging.getLogger(__name__)


class SimpleFaceDatabase(FaceDatabase):
    """Simple file-based face database implementation."""

    def __init__(self, config: Config):
        self.config = config
        self.data_dir = config.data_path
        self.face_db_path = self.data_dir / config.FACE_DB_FILE
        self.metadata_path = self.data_dir / config.METADATA_FILE
        
        self._faces: Dict[str, np.ndarray] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        
        self.data_dir.mkdir(exist_ok=True)
        self._load()

    def _load(self):
        """Load database from disk."""
        try:
            if self.face_db_path.exists():
                with open(self.face_db_path, "rb") as f:
                    self._faces = pickle.load(f)
                logger.info(f"Loaded {len(self._faces)} faces")

            if self.metadata_path.exists():
                with open(self.metadata_path, "r") as f:
                    self._metadata = json.load(f)
        except Exception as e:
            logger.error(f"Error loading database: {e}")
            self._faces = {}
            self._metadata = {}

    def _save(self):
        """Save database to disk."""
        try:
            with open(self.face_db_path, "wb") as f:
                pickle.dump(self._faces, f)
            with open(self.metadata_path, "w") as f:
                json.dump(self._metadata, f, indent=2)
            logger.info("Database saved")
        except Exception as e:
            logger.error(f"Error saving database: {e}")

    def add_face(self, name: str, embedding: np.ndarray, metadata: Dict[str, Any]) -> bool:
        try:
            self._faces[name] = embedding
            self._metadata[name] = metadata
            self._save()
            logger.info(f"Added face: {name}")
            return True
        except Exception as e:
            logger.error(f"Error adding face {name}: {e}")
            return False

    def get_face(self, name: str) -> np.ndarray | None:
        return self._faces.get(name)

    def remove_face(self, name: str) -> bool:
        if name not in self._faces:
            logger.warning(f"Face not found: {name}")
            return False
        try:
            del self._faces[name]
            self._metadata.pop(name, None)
            self._save()
            logger.info(f"Removed face: {name}")
            return True
        except Exception as e:
            logger.error(f"Error removing face {name}: {e}")
            return False

    def get_all_faces(self) -> Dict[str, np.ndarray]:
        return self._faces.copy()

    def is_empty(self) -> bool:
        return len(self._faces) == 0