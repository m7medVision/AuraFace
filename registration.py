#!/usr/bin/env python3
"""
Clean and simple face registration system.
"""

import argparse
import cv2
import logging
import tempfile
import os
import time
import numpy as np
from pathlib import Path
from typing import Optional, List

from config import Config
from database import SimpleFaceDatabase
from camera import SimpleCamera
from detectors import AuraFaceDetector, OpenCVDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FaceRegistrationService:
    """Simple face registration service."""
    
    def __init__(self, config: Config):
        self.config = config
        self.database = SimpleFaceDatabase(config)
        self.camera = SimpleCamera(config)
        
        # Try AuraFace first, fallback to OpenCV
        self.detector = AuraFaceDetector(config)
        if not hasattr(self.detector, 'app') or self.detector.app is None:
            logger.warning("AuraFace not available, using OpenCV")
            self.detector = OpenCVDetector()
    
    def register_from_image(self, name: str, image_path: str) -> bool:
        """Register face from image file."""
        if not Path(image_path).exists():
            logger.error(f"Image not found: {image_path}")
            return False
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"Could not read image: {image_path}")
            return False
        
        # Get embedding
        embedding = None
        
        # Try AuraFace detector first
        if isinstance(self.detector, AuraFaceDetector) and hasattr(self.detector, 'extract_embedding'):
            embedding = self.detector.extract_embedding(image)
        else:
            # Fallback: detect faces and extract embedding if available
            faces = self.detector.detect(image)
            if faces and hasattr(faces[0], 'embedding') and faces[0].embedding is not None:
                embedding = faces[0].embedding
        
        if embedding is None:
            logger.error("No face detected or no embedding available - AuraFace required for embeddings")
            return False
        
        # Save to database
        metadata = {
            "image_path": image_path,
            "registration_method": "image",
            "embedding_shape": embedding.shape
        }
        
        return self.database.add_face(name, embedding, metadata)
    
    def register_from_camera(self, name: str) -> bool:
        """Register face from camera capture."""
        if not self.camera.initialize():
            logger.error("Failed to initialize camera")
            return False
        
        logger.info("Position your face and press 'c' to capture, 'q' to quit")
        
        try:
            while True:
                frame = self.camera.capture_frame()
                if frame is None:
                    continue
                
                # Detect faces for preview
                faces = self.detector.detect(frame)
                
                # Draw detection boxes
                display_frame = frame.copy()
                for face in faces:
                    x1, y1, x2, y2 = face.bbox.astype(int)
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Add info
                cv2.putText(display_frame, f"Registering: {name}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(display_frame, f"Faces: {len(faces)}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, "Press 'c' to capture, 'q' to quit", (10, 450),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                
                cv2.imshow("Face Registration", display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("Registration cancelled")
                    return False
                elif key == ord('c'):
                    if not faces:
                        logger.warning("No faces detected. Try again.")
                        continue
                    
                    # Save frame and register
                    return self._register_from_frame(name, frame)
            
        except KeyboardInterrupt:
            logger.info("Registration interrupted")
            return False
        finally:
            self.camera.stop()
            cv2.destroyAllWindows()
    
    def _register_from_frame(self, name: str, frame) -> bool:
        """Register face from captured frame."""
        try:
            # Save frame to temporary file
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
                temp_path = temp_file.name
                cv2.imwrite(temp_path, frame)
            
            # Register from temp file
            success = self.register_from_image(name, temp_path)
            
            # Cleanup
            os.unlink(temp_path)
            
            if success:
                # Save registration image
                self._save_registration_image(frame, name)
                logger.info(f"Successfully registered: {name}")
            
            return success
            
        except Exception as e:
            logger.error(f"Registration error: {e}")
            return False
    
    def _save_registration_image(self, frame, name: str):
        """Save registration image for record keeping."""
        try:
            reg_dir = self.config.data_path / "registration_images"
            reg_dir.mkdir(exist_ok=True)
            
            safe_name = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_')).strip()
            image_path = reg_dir / f"{safe_name}_registration.jpg"
            
            cv2.imwrite(str(image_path), frame)
            logger.info(f"Registration image saved: {image_path}")
            
        except Exception as e:
            logger.warning(f"Failed to save registration image: {e}")
    
    def list_faces(self):
        """List all registered faces."""
        faces = self.database.get_all_faces()
        if not faces:
            print("No faces registered")
            return
        
        print(f"Registered faces ({len(faces)}):")
        for name in faces.keys():
            print(f"  - {name}")
    
    def register_from_camera_auto(self, name: str, duration: int = 30, capture_interval: float = 1.0) -> bool:
        """Auto register face from camera for specified duration."""
        if not self.camera.initialize():
            logger.error("Failed to initialize camera")
            return False
        
        logger.info(f"Starting auto registration for {name} - Duration: {duration}s, Interval: {capture_interval}s")
        logger.info("Auto capture mode: Position your face in view and stay still")
        
        captured_frames = []
        start_time = time.time()
        last_capture = 0
        
        try:
            while True:
                current_time = time.time()
                elapsed_time = current_time - start_time
                
                # Check if duration is exceeded
                if elapsed_time >= duration:
                    logger.info(f"Auto registration completed - captured {len(captured_frames)} frames")
                    break
                
                frame = self.camera.capture_frame()
                if frame is None:
                    continue
                
                # Detect faces for preview
                faces = self.detector.detect(frame)
                
                # Draw detection boxes and info
                display_frame = frame.copy()
                for face in faces:
                    x1, y1, x2, y2 = face.bbox.astype(int)
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Add status info
                time_left = duration - elapsed_time
                cv2.putText(display_frame, f"Auto Registration: {name}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(display_frame, f"Time left: {time_left:.1f}s", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, f"Captured: {len(captured_frames)}", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, f"Faces: {len(faces)}", (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, "Press 'q' to quit early", (10, 450),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                
                cv2.imshow("Auto Face Registration", display_frame)
                
                # Auto capture at intervals
                if faces and (current_time - last_capture) >= capture_interval:
                    captured_frames.append(frame.copy())
                    last_capture = current_time
                    logger.info(f"Captured frame {len(captured_frames)} at {elapsed_time:.1f}s")
                
                # Check for early quit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("Auto registration cancelled by user")
                    return False
            
            # Process captured frames for training
            if not captured_frames:
                logger.error("No frames captured during auto registration")
                return False
            
            return self._train_from_multiple_frames(name, captured_frames)
            
        except KeyboardInterrupt:
            logger.info("Auto registration interrupted")
            return False
        finally:
            self.camera.stop()
            cv2.destroyAllWindows()
    
    def _train_from_multiple_frames(self, name: str, frames: List) -> bool:
        """Train model using multiple captured frames."""
        logger.info(f"Training from {len(frames)} captured frames...")
        
        embeddings = []
        saved_images = []
        
        try:
            for i, frame in enumerate(frames):
                # Extract embedding from frame
                if isinstance(self.detector, AuraFaceDetector) and hasattr(self.detector, 'extract_embedding'):
                    embedding = self.detector.extract_embedding(frame)
                else:
                    faces = self.detector.detect(frame)
                    if faces and hasattr(faces[0], 'embedding') and faces[0].embedding is not None:
                        embedding = faces[0].embedding
                    else:
                        embedding = None
                
                if embedding is not None:
                    embeddings.append(embedding)
                    
                    # Save frame as training image
                    reg_dir = self.config.data_path / "registration_images"
                    reg_dir.mkdir(exist_ok=True)
                    safe_name = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_')).strip()
                    image_path = reg_dir / f"{safe_name}_auto_{i+1:03d}.jpg"
                    cv2.imwrite(str(image_path), frame)
                    saved_images.append(str(image_path))
                    
                    logger.info(f"Processed frame {i+1}/{len(frames)}")
            
            if not embeddings:
                logger.error("No valid embeddings extracted from frames")
                return False
            
            # Calculate average embedding for better representation
            avg_embedding = np.mean(embeddings, axis=0)
            
            # Save to database with enhanced metadata
            metadata = {
                "registration_method": "auto",
                "num_training_frames": len(embeddings),
                "duration": len(frames),
                "embedding_shape": avg_embedding.shape,
                "training_images": saved_images
            }
            
            success = self.database.add_face(name, avg_embedding, metadata)
            
            if success:
                logger.info(f"Successfully trained {name} with {len(embeddings)} samples")
                logger.info(f"Training images saved: {len(saved_images)}")
            
            return success
            
        except Exception as e:
            logger.error(f"Training error: {e}")
            return False
    
    def remove_face(self, name: str) -> bool:
        """Remove a registered face."""
        return self.database.remove_face(name)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Face Registration System")
    parser.add_argument("--data-dir", default="./face_data", help="Data directory")
    parser.add_argument("--model-dir", default="./models", help="Model directory")
    parser.add_argument("--camera-id", type=int, default=2, help="Camera ID")
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Image registration
    img_parser = subparsers.add_parser("image", help="Register from image")
    img_parser.add_argument("--name", required=True, help="Person name")
    img_parser.add_argument("--path", required=True, help="Image path")
    
    # Camera registration
    cam_parser = subparsers.add_parser("camera", help="Register from camera")
    cam_parser.add_argument("--name", required=True, help="Person name")
    
    # Auto registration
    auto_parser = subparsers.add_parser("auto", help="Auto register from camera for 30s")
    auto_parser.add_argument("--name", required=True, help="Person name")
    auto_parser.add_argument("--duration", type=int, default=30, help="Duration in seconds (default: 30)")
    auto_parser.add_argument("--capture-interval", type=float, default=1.0, help="Capture interval in seconds (default: 1.0)")
    
    # List faces
    list_parser = subparsers.add_parser("list", help="List registered faces")
    
    # Remove face
    remove_parser = subparsers.add_parser("remove", help="Remove face")
    remove_parser.add_argument("--name", required=True, help="Person name")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Create config
    config = Config(
        DATA_DIR=args.data_dir,
        MODEL_DIR=args.model_dir,
        DEFAULT_CAMERA_ID=args.camera_id
    )
    
    # Create service
    service = FaceRegistrationService(config)
    
    if args.command == "image":
        success = service.register_from_image(args.name, args.path)
        if success:
            print(f"✓ Registered: {args.name}")
        else:
            print(f"✗ Failed to register: {args.name}")
    
    elif args.command == "camera":
        success = service.register_from_camera(args.name)
        if success:
            print(f"✓ Registered: {args.name}")
        else:
            print(f"✗ Failed to register: {args.name}")
    
    elif args.command == "auto":
        success = service.register_from_camera_auto(
            args.name, 
            args.duration, 
            args.capture_interval
        )
        if success:
            print(f"✓ Auto-registered: {args.name}")
        else:
            print(f"✗ Failed to auto-register: {args.name}")
    
    elif args.command == "list":
        service.list_faces()
    
    elif args.command == "remove":
        success = service.remove_face(args.name)
        if success:
            print(f"✓ Removed: {args.name}")
        else:
            print(f"✗ Not found: {args.name}")


if __name__ == "__main__":
    main()