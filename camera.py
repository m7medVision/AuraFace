#!/usr/bin/env python3
"""
Simple camera capture implementation.
"""

import cv2
import logging
import numpy as np
import time
from typing import Optional

from interfaces import CameraCapture
from config import Config

logger = logging.getLogger(__name__)


class SimpleCamera(CameraCapture):
    """Simple OpenCV camera implementation."""

    def __init__(self, config: Config, camera_id: Optional[int] = None):
        self.config = config
        self.camera_id = camera_id or config.DEFAULT_CAMERA_ID
        self.resolution = config.DEFAULT_RESOLUTION
        self.cap = None
        self.is_initialized = False

    def initialize(self) -> bool:
        """Initialize camera with optimized settings."""
        try:
            logger.info(f"Initializing camera {self.camera_id}")
            
            # Try different backends
            for backend in [cv2.CAP_DSHOW, cv2.CAP_V4L2, cv2.CAP_ANY]:
                try:
                    self.cap = cv2.VideoCapture(self.camera_id, backend)
                    if self.cap.isOpened():
                        break
                except Exception:
                    continue
            
            if not self.cap or not self.cap.isOpened():
                logger.error(f"Failed to open camera {self.camera_id}")
                return False
            
            # Apply settings
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
            self.cap.set(cv2.CAP_PROP_FPS, self.config.DEFAULT_FPS)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # Test capture
            ret, frame = self.cap.read()
            if not ret or frame is None:
                logger.error("Failed to capture test frame")
                self.cap.release()
                return False
            
            self.is_initialized = True
            logger.info(f"Camera initialized. Frame size: {frame.shape}")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing camera: {e}")
            if self.cap:
                self.cap.release()
            return False

    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture a single frame."""
        if not self.is_initialized or not self.cap or not self.cap.isOpened():
            return None
        
        try:
            ret, frame = self.cap.read()
            return frame if ret else None
        except Exception as e:
            logger.error(f"Error capturing frame: {e}")
            return None

    def stop(self):
        """Release camera resources."""
        self.is_initialized = False
        if self.cap:
            self.cap.release()
            logger.info("Camera released")