#!/usr/bin/env python3
"""
Core interfaces and data models for the face recognition system.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class Face:
    """Represents a detected face with its properties."""
    bbox: np.ndarray
    confidence: float
    embedding: Optional[np.ndarray] = None
    landmarks: Optional[np.ndarray] = None


@dataclass
class RecognitionResult:
    """Result of face recognition operation."""
    name: str
    similarity: float
    confidence_level: str


class FaceDetector(ABC):
    """Abstract interface for face detection."""
    
    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Face]:
        """Detect faces in the given frame."""
        pass


class FaceEmbedder(ABC):
    """Abstract interface for face embedding extraction."""
    
    @abstractmethod
    def extract_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract face embedding from image."""
        pass


class FaceDatabase(ABC):
    """Abstract interface for face database operations."""
    
    @abstractmethod
    def add_face(self, name: str, embedding: np.ndarray, metadata: Dict[str, Any]) -> bool:
        """Add a face to the database."""
        pass
    
    @abstractmethod
    def get_face(self, name: str) -> Optional[np.ndarray]:
        """Get face embedding by name."""
        pass
    
    @abstractmethod
    def remove_face(self, name: str) -> bool:
        """Remove a face from the database."""
        pass
    
    @abstractmethod
    def get_all_faces(self) -> Dict[str, np.ndarray]:
        """Get all face embeddings."""
        pass
    
    @abstractmethod
    def is_empty(self) -> bool:
        """Check if database is empty."""
        pass


class CameraCapture(ABC):
    """Abstract interface for camera operations."""
    
    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the camera."""
        pass
    
    @abstractmethod
    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture a single frame."""
        pass
    
    @abstractmethod
    def stop(self):
        """Stop the camera."""
        pass


class SimilarityCalculator(ABC):
    """Abstract interface for similarity calculation."""
    
    @abstractmethod
    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate similarity between two embeddings."""
        pass