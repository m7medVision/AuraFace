#!/usr/bin/env python3
"""
Configuration and constants for the face recognition system.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class Config:
    """System configuration with immutable settings."""
    
    # Directories
    DATA_DIR: str = "./face_data"
    MODEL_DIR: str = "./models"
    
    # Camera settings
    DEFAULT_CAMERA_ID: int = 2
    DEFAULT_RESOLUTION: Tuple[int, int] = (640, 480)
    DEFAULT_FPS: int = 30
    
    # Recognition settings
    DEFAULT_THRESHOLD: float = 0.6
    HIGH_CONFIDENCE: float = 0.8
    MEDIUM_CONFIDENCE: float = 0.7
    
    # Model settings
    AURAFACE_REPO: str = "fal/AuraFace-v1"
    DETECTION_SIZE: Tuple[int, int] = (640, 640)
    
    # File names
    FACE_DB_FILE: str = "face_database.pkl"
    METADATA_FILE: str = "metadata.json"
    
    # UI settings
    RECOGNITION_COOLDOWN: float = 1.0
    STABILIZATION_FRAMES: int = 10
    
    @property
    def data_path(self) -> Path:
        return Path(self.DATA_DIR)
    
    @property
    def model_path(self) -> Path:
        return Path(self.MODEL_DIR)