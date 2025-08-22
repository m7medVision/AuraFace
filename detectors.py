#!/usr/bin/env python3
"""
Face detection and embedding implementations using Strategy pattern.
"""

import cv2
import logging
import numpy as np
from typing import List, Optional
from pathlib import Path

try:
    from insightface.app import FaceAnalysis
    from huggingface_hub import snapshot_download
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False

from interfaces import FaceDetector, FaceEmbedder, Face, SimilarityCalculator
from config import Config

logger = logging.getLogger(__name__)


class AuraFaceDetector(FaceDetector, FaceEmbedder):
    """AuraFace implementation for detection and embedding."""
    
    def __init__(self, config: Config):
        self.config = config
        self.app = None
        self._setup_model()
    
    def _setup_model(self):
        """Setup AuraFace model with fallback."""
        if not INSIGHTFACE_AVAILABLE:
            logger.error("InsightFace not available")
            return
            
        try:
            model_path = self.config.model_path / "auraface"
            if not model_path.exists():
                logger.info("Downloading AuraFace model...")
                snapshot_download(
                    self.config.AURAFACE_REPO,
                    local_dir=str(model_path)
                )
            
            self.app = FaceAnalysis(
                name="auraface",
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                root=str(self.config.model_path)
            )
            self.app.prepare(ctx_id=0, det_size=self.config.DETECTION_SIZE)
            logger.info("AuraFace model ready")
            
        except Exception as e:
            logger.error(f"Failed to setup AuraFace: {e}")
            # Fallback to default
            try:
                self.app = FaceAnalysis(
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
                )
                self.app.prepare(ctx_id=0, det_size=self.config.DETECTION_SIZE)
                logger.info("Using default InsightFace model")
            except Exception as e2:
                logger.error(f"Failed to setup fallback model: {e2}")
    
    def detect(self, frame: np.ndarray) -> List[Face]:
        """Detect faces in frame."""
        if not self.app:
            return []
        
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = self.app.get(rgb_frame)
            
            result = []
            for face in faces:
                result.append(Face(
                    bbox=face.bbox,
                    confidence=float(face.det_score),
                    embedding=face.normed_embedding,
                    landmarks=getattr(face, 'kps', None)
                ))
            return result
            
        except Exception as e:
            logger.warning(f"Detection error: {e}")
            return []
    
    def extract_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract embedding from image."""
        faces = self.detect(image)
        return faces[0].embedding if faces else None


class OpenCVDetector(FaceDetector):
    """Simple OpenCV face detector fallback."""
    
    def __init__(self):
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    
    def detect(self, frame: np.ndarray) -> List[Face]:
        """Detect faces using OpenCV."""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detections = self.cascade.detectMultiScale(gray, 1.1, 4)
            
            faces = []
            for (x, y, w, h) in detections:
                faces.append(Face(
                    bbox=np.array([x, y, x + w, y + h]),
                    confidence=1.0
                ))
            return faces
            
        except Exception as e:
            logger.warning(f"OpenCV detection error: {e}")
            return []


class CosineSimilarityCalculator(SimilarityCalculator):
    """Cosine similarity implementation."""
    
    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity."""
        try:
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return float(np.dot(embedding1, embedding2) / (norm1 * norm2))
            
        except Exception as e:
            logger.error(f"Similarity calculation error: {e}")
            return 0.0