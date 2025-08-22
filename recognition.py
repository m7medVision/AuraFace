#!/usr/bin/env python3

import argparse
import logging
import time
from pathlib import Path
from typing import Optional

import cv2

from camera import SimpleCamera
from config import Config
from database import SimpleFaceDatabase
from detectors import AuraFaceDetector, CosineSimilarityCalculator, OpenCVDetector
from interfaces import RecognitionResult

logging.basicConfig(level=logging.ERROR, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class FaceRecognitionService:
    """Clean face recognition service using dependency injection."""

    def __init__(self, config: Config):
        self.config = config
        self.database = SimpleFaceDatabase(config)
        self.camera = SimpleCamera(config)
        self.similarity_calculator = CosineSimilarityCalculator()

        # Try AuraFace first, fallback to OpenCV
        self.detector = AuraFaceDetector(config)
        if not hasattr(self.detector, "app") or self.detector.app is None:
            self.detector = OpenCVDetector()

    def recognize_from_image(
        self, image_path: str, threshold: float = None
    ) -> Optional[RecognitionResult]:
        """Recognize face from image file."""
        threshold = threshold or self.config.DEFAULT_THRESHOLD

        if not Path(image_path).exists():
            return None

        if self.database.is_empty():
            return None

        # Load and process image
        image = cv2.imread(image_path)
        if image is None:
            return None

        # Get embedding
        if hasattr(self.detector, "extract_embedding"):
            embedding = self.detector.extract_embedding(image)
        else:
            faces = self.detector.detect(image)
            embedding = (
                faces[0].embedding if faces and faces[0].embedding is not None else None
            )

        if embedding is None:
            return None

        return self._find_best_match(embedding, threshold)

    def recognize_from_camera(
        self, threshold: float = None, speed_mode: int = 0, headless: bool = False
    ) -> bool:
        """Start live recognition from camera."""
        threshold = threshold or self.config.DEFAULT_THRESHOLD

        if self.database.is_empty():
            return False

        if not self.camera.initialize():
            return False

        logger.info("Starting recognition. Press 'q' to quit")

        try:
            last_recognition = 0
            timeNow = time.time()
            isHighConfidenceRecognized = False
            facesR = []
            while True:
                if speed_mode == 1 and (
                    isHighConfidenceRecognized or ((time.time() - timeNow) >= 1)
                ):
                    break

                frame = self.camera.capture_frame()

                if frame is None:
                    continue

                current_time = time.time()

                faces = self.detector.detect(frame)

                for face in faces:
                    x1, y1, x2, y2 = face.bbox.astype(int)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    if (
                        current_time - last_recognition
                        >= self.config.RECOGNITION_COOLDOWN
                        and face.embedding is not None
                    ):
                        result = self._find_best_match(face.embedding, threshold)
                        if result:
                            facesR.append(result.name)

                            if result.confidence_level == "High":
                                isHighConfidenceRecognized = True
                            label = f"{result.name} ({result.similarity:.2f})"
                            color = (0, 255, 0)
                        else:
                            label = "Unknown"
                            color = (0, 0, 255)

                        cv2.putText(
                            frame,
                            label,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2,
                        )
                        last_recognition = current_time

                # Show frame only if not in headless mode
                if not headless:
                    cv2.imshow("Face Recognition", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                else:
                    # Small delay in headless mode to prevent excessive CPU usage
                    time.sleep(0.01)

            if speed_mode == 1 and isHighConfidenceRecognized:
                logger.info("High confidence recognition found, exiting.")
                return True

            if len(facesR) > 0:
                return True

            return False

        except KeyboardInterrupt:
            return True
        except Exception as e:
            logger.error(f"Recognition error: {e}")
            return False
        finally:
            self.camera.stop()
            if not headless:
                cv2.destroyAllWindows()

    def _find_best_match(
        self, embedding, threshold: float
    ) -> Optional[RecognitionResult]:
        """Find best matching face in database."""
        best_name = None
        best_similarity = 0.0

        for name, stored_embedding in self.database.get_all_faces().items():
            similarity = self.similarity_calculator.calculate_similarity(
                embedding, stored_embedding
            )

            if similarity > best_similarity:
                best_similarity = similarity
                best_name = name

        if best_name and best_similarity >= threshold:
            confidence_level = (
                "High"
                if best_similarity >= self.config.HIGH_CONFIDENCE
                else "Medium"
                if best_similarity >= self.config.MEDIUM_CONFIDENCE
                else "Low"
            )

            return RecognitionResult(
                name=best_name,
                similarity=best_similarity,
                confidence_level=confidence_level,
            )

        return None


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Face Recognition System")
    parser.add_argument("--data-dir", default="./face_data", help="Data directory")
    parser.add_argument("--model-dir", default="./models", help="Model directory")
    parser.add_argument("--camera-id", type=int, default=2, help="Camera ID")

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Image recognition
    img_parser = subparsers.add_parser("image", help="Recognize from image")
    img_parser.add_argument("--path", required=True, help="Image path")
    img_parser.add_argument("--threshold", type=float, default=0.6, help="Threshold")

    # Camera recognition
    cam_parser = subparsers.add_parser("camera", help="Live recognition")
    cam_parser.add_argument("--threshold", type=float, default=0.6, help="Threshold")
    cam_parser.add_argument(
        "--speed-mode", type=int, default=0, help="Speed mode (1 for fast exit)"
    )
    cam_parser.add_argument(
        "--headless", action="store_true", help="Run without displaying video window"
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    # Create config
    config = Config(
        DATA_DIR=args.data_dir,
        MODEL_DIR=args.model_dir,
        DEFAULT_CAMERA_ID=args.camera_id,
    )

    # Create service
    service = FaceRecognitionService(config)

    if args.command == "image":
        result = service.recognize_from_image(args.path, args.threshold)
        if result:
            print(f"✓ Recognized: {result.name}")
            print(f"  Similarity: {result.similarity:.3f}")
            print(f"  Confidence: {result.confidence_level}")
        else:
            print("✗ No match found")

    elif args.command == "camera":
        success = service.recognize_from_camera(args.threshold, args.speed_mode, args.headless)
        if success:
            print("✓ Recognition completed")
            exit(0)
        else:
            print("✗ Recognition failed")
            exit(1)


if __name__ == "__main__":
    main()
