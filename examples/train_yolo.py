"""
YOLO Model Training Example

This script demonstrates how to train a YOLO model on your application's UI.

Steps before running this script:
1. Collect 50-200 screenshots of your application
2. Annotate them using LabelImg or Roboflow
3. Organize dataset in YOLO format
4. Update models/yolo/dataset.yaml with your classes
"""

import logging
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    print("Ultralytics not installed. Install with: pip install ultralytics")
    exit(1)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_yolo_model(
    base_model: str = "yolov8n.pt",
    data_config: str = "models/yolo/dataset.yaml",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "cpu",
    project: str = "models/yolo/runs",
    name: str = "legacy_app_ui"
):
    """
    Train YOLO model on UI dataset.

    Args:
        base_model: Pretrained YOLO model to start from
        data_config: Path to dataset.yaml
        epochs: Number of training epochs
        imgsz: Image size
        batch: Batch size
        device: Device to train on ("cpu" or "cuda")
        project: Project directory for results
        name: Run name
    """
    logger.info("Starting YOLO training...")
    logger.info(f"Base model: {base_model}")
    logger.info(f"Dataset config: {data_config}")
    logger.info(f"Epochs: {epochs}")
    logger.info(f"Device: {device}")

    # Validate dataset config exists
    if not Path(data_config).exists():
        logger.error(f"Dataset config not found: {data_config}")
        logger.error("Please create dataset.yaml with your class definitions")
        return

    # Load pretrained model
    model = YOLO(base_model)

    # Train the model
    results = model.train(
        data=data_config,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        # Training hyperparameters
        patience=50,  # Early stopping patience
        save=True,    # Save checkpoints
        save_period=10,  # Save every N epochs
        # Data augmentation
        augment=True,
        hsv_h=0.015,  # Hue augmentation
        hsv_s=0.7,    # Saturation
        hsv_v=0.4,    # Value
        degrees=0.0,  # Rotation (0 for UI - usually no rotation)
        translate=0.1,  # Translation
        scale=0.5,    # Scale
        fliplr=0.0,   # Horizontal flip (0 for UI - no flip)
        flipud=0.0,   # Vertical flip (0 for UI - no flip)
        mosaic=1.0,   # Mosaic augmentation
        mixup=0.0,    # Mixup augmentation
        copy_paste=0.0,  # Copy-paste augmentation
    )

    logger.info("Training complete!")
    logger.info(f"Best model saved to: {project}/{name}/weights/best.pt")
    logger.info(f"Last model saved to: {project}/{name}/weights/last.pt")

    # Evaluate on validation set
    logger.info("Evaluating on validation set...")
    metrics = model.val()

    print("\n" + "=" * 60)
    print("Training Results")
    print("=" * 60)
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print("=" * 60)

    return model


def validate_model(model_path: str, data_config: str):
    """
    Validate a trained model.

    Args:
        model_path: Path to trained model
        data_config: Path to dataset.yaml
    """
    logger.info(f"Validating model: {model_path}")

    model = YOLO(model_path)
    metrics = model.val(data=data_config)

    print("\n" + "=" * 60)
    print("Validation Results")
    print("=" * 60)
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print("=" * 60)


def test_model_on_image(model_path: str, image_path: str):
    """
    Test model on a single image.

    Args:
        model_path: Path to trained model
        image_path: Path to test image
    """
    logger.info(f"Testing model on: {image_path}")

    model = YOLO(model_path)

    # Run prediction
    results = model.predict(
        source=image_path,
        save=True,  # Save annotated image
        conf=0.5,   # Confidence threshold
        iou=0.45    # IoU threshold
    )

    print("\n" + "=" * 60)
    print("Detection Results")
    print("=" * 60)

    if len(results) > 0:
        result = results[0]
        if result.boxes is not None:
            print(f"Detected {len(result.boxes)} objects:")
            for i, box in enumerate(result.boxes):
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = model.names[cls]
                print(f"  {i+1}. {class_name} ({conf:.2f})")

            print(f"\nAnnotated image saved to: {result.save_dir}")
    else:
        print("No detections")

    print("=" * 60)


def main():
    """
    Main training workflow.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Train YOLO model for UI automation")
    parser.add_argument(
        "--mode",
        choices=["train", "validate", "test"],
        default="train",
        help="Mode: train, validate, or test"
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Base model for training or path to trained model"
    )
    parser.add_argument(
        "--data",
        default="models/yolo/dataset.yaml",
        help="Path to dataset.yaml"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device to use (cpu or cuda)"
    )
    parser.add_argument(
        "--image",
        help="Image path for testing"
    )

    args = parser.parse_args()

    if args.mode == "train":
        train_yolo_model(
            base_model=args.model,
            data_config=args.data,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device
        )

    elif args.mode == "validate":
        validate_model(args.model, args.data)

    elif args.mode == "test":
        if not args.image:
            parser.error("--image required for test mode")
        test_model_on_image(args.model, args.image)


if __name__ == "__main__":
    main()
