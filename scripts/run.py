import argparse
import os
import torch
from ultralytics import YOLO

DEFAULT_TRAIN_DATA_YAML = "data/data.yaml"
DEFAULT_VAL_DATA_YAML = "val_data/data.yaml"
RESULTS_ROOT = "results"
VAL_RESULTS = "val_results"

def create_temp_yaml(model: YOLO, images_dir: str) -> str:
    os.makedirs("temp", exist_ok=True)
    temp_path = "temp/temp_val.yaml"

    names = model.names
    nc = len(names)

    names_block = "names:\n"
    for idx, name in names.items():
        names_block += f"  {idx}: {name}\n"

    content = f"""val: ../{images_dir}
train: dummy
nc: {nc}
{names_block}
"""
    with open(temp_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"[INFO] Created temporary validation yaml with {nc} classes: {temp_path}")
    return temp_path

def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train model")
    train.add_argument("--data", type=str, default=DEFAULT_TRAIN_DATA_YAML,
                       help=f"Path to train data.yaml (default: {DEFAULT_TRAIN_DATA_YAML})")
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--batch", type=int, default=16)
    train.add_argument("--model", type=str, default="yolo11n.pt",
                       help="Base model: yolo11n.pt, yolo11s.pt etc. Will be auto-downloaded if not present")

    val = subparsers.add_parser("val", help="Validate model")
    val.add_argument("--data", type=str, default=DEFAULT_VAL_DATA_YAML,
                    help=f"Path to validation data.yaml (default: {DEFAULT_VAL_DATA_YAML})")
    val.add_argument("--images", type=str, default=None,
                    help="Path to images folder (only if no --data yaml)")
    val.add_argument("--weights", type=str,
                    default=os.path.join(RESULTS_ROOT, "train/weights/best.pt"),
                    help="Path to .pt file. Required if not trained yet")

    val.add_argument("--conf", type=float, default=0.25)
    val.add_argument("--iou", type=float, default=0.6)

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    if args.command == "train":
        if not os.path.exists(args.data):
            print(f"[ERROR] data.yaml not found: {args.data}")
            exit(1)

        print(f"[INFO] Starting training using: {args.data}")
        print(f"[INFO] Epochs: {args.epochs}, batch: {args.batch}, model: {args.model}")

        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=args.epochs,
            batch=args.batch,
            project=RESULTS_ROOT,
            name="train",
            exist_ok=True,
            save=True,
            verbose=True,
        )
        print("[INFO] Training finished")

    elif args.command == "val":
        if not os.path.exists(args.weights):
            print(f"[ERROR] Weights not found: {args.weights}")
            print("    Options:")
            print("    1. First run 'train' to generate weights")
            print("    2. Mount your .pt file and pass: --weights /path/to/your/best.pt")
            exit(1)

        model = YOLO(args.weights)

        if os.path.exists(args.data):
            yaml_to_use = args.data
            print(f"[INFO] Using validation data.yaml: {yaml_to_use}")
        else:
            if not args.images:
                print("[ERROR] No validation data.yaml found and --images/--labels not provided")
                exit(1)
            if not os.path.exists(args.images):
                print(f"[ERROR] Images directory not found: {args.images}")
                exit(1)
            yaml_to_use = create_temp_yaml(model, args.images)
            print(f"[INFO] Created temporary yaml: {yaml_to_use}")

        print(f"[INFO] Running validation with weights: {args.weights}")
        metrics = model.val(
            data=yaml_to_use,
            conf=args.conf,
            iou=args.iou,
            project=VAL_RESULTS,
            name="val",
            exist_ok=True,
            save_json=True,
            plots=True,
        )

        print(f"[RESULT] mAP@0.5      = {metrics.box.map50:.4f}")
        print(f"[RESULT] mAP@0.5:0.95 = {metrics.box.map:.4f}")

if __name__ == "__main__":
    main()