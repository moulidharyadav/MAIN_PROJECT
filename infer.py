"""
CLI Inference & Explainability Script for Retinal Health Condition Prediction.
Usage:
    python infer.py --image data/samples/sample_001_diabetic_retinopathy_grade1.jpg
"""

import argparse
import json
from pathlib import Path
import cv2

from src.config import MODELS_DIR, REPORTS_DIR, DiseaseConfig
from src.inference.predictor import RetinalFundusPredictor
from src.data.sample_generator import RetinalFundusSimulator


def parse_args():
    parser = argparse.ArgumentParser(description="Infer and Explain Retinal Fundus Image")
    parser.add_argument("--image", type=str, default="", help="Path to retinal image")
    parser.add_argument("--checkpoint", type=str, default=str(MODELS_DIR / "best_model.pt"))
    parser.add_argument("--out-dir", type=str, default=str(REPORTS_DIR))
    parser.add_argument("--method", type=str, default="gradcam_plus_plus", choices=["gradcam", "gradcam_plus_plus"])
    parser.add_argument("--colormap", type=str, default="jet", choices=["jet", "turbo", "inferno", "viridis"])
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # If no image path provided, generate an example image
    if not args.image or not Path(args.image).exists():
        print("[Inference] No image provided or file not found. Generating a sample case...")
        sim = RetinalFundusSimulator(size=512)
        img, meta = sim.generate_sample("Diabetic Retinopathy (DR)", dr_grade=2)
        demo_path = out_dir / "demo_fundus_sample.jpg"
        cv2.imwrite(str(demo_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        image_path = demo_path
    else:
        image_path = Path(args.image)

    print(f"Running inference on: {image_path}")

    # Checkpoint check
    ckpt_path = Path(args.checkpoint) if Path(args.checkpoint).exists() else None
    predictor = RetinalFundusPredictor(checkpoint_path=ckpt_path)

    results = predictor.predict(
        image_input=image_path,
        cam_method=args.method,
        cam_colormap=args.colormap
    )

    # Save visualization artifacts
    stem = image_path.stem
    overlay_path = out_dir / f"{stem}_xai_overlay.jpg"
    preprocessed_path = out_dir / f"{stem}_preprocessed.jpg"

    cv2.imwrite(str(overlay_path), cv2.cvtColor(results["preprocessed_images"]["cam_overlay"], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(preprocessed_path), cv2.cvtColor(results["preprocessed_images"]["enhanced"], cv2.COLOR_RGB2BGR))

    # Print Clinical Summary
    print("\n" + "=" * 65)
    print("           AUTOMATED CLINICAL DIAGNOSTIC REPORT            ")
    print("=" * 65)
    rationale = results["clinical_rationale"]
    print(f"Primary Diagnosis    : {rationale['primary_diagnosis']}")
    print(f"Diagnostic Confidence: {rationale['confidence']*100:.1f}%")
    print(f"DR Severity Grade    : {rationale['dr_stage']}")
    print(f"Cup-to-Disc Ratio    : {rationale['estimated_cdr']:.2f}")
    print(f"Clinical Triage      : {rationale['triage_recommendation']}")
    print("-" * 65)
    print("Anatomical Attention & Localization:")
    for a in rationale["anatomical_localization"]:
        print(f" • {a}")
    print("-" * 65)
    print("Key Clinical Evidence:")
    for e in rationale["clinical_evidence"]:
        print(f" • {e}")
    print("-" * 65)
    print(f"Summary Rationale:\n{rationale['summary_rationale']}")
    print("=" * 65)
    print(f"Visual XAI overlay saved to: {overlay_path}")
    print(f"Preprocessed image saved to: {preprocessed_path}")

    # Save JSON report
    report_json_path = out_dir / f"{stem}_report.json"
    clean_results = {
        "image": str(image_path),
        "multi_task_predictions": results["multi_task_predictions"],
        "clinical_rationale": results["clinical_rationale"],
        "overlay_path": str(overlay_path)
    }
    with open(report_json_path, "w") as f:
        json.dump(clean_results, f, indent=2)
    print(f"Structured clinical report saved to: {report_json_path}\n")


if __name__ == "__main__":
    main()
