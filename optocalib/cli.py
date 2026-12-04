"""Command-line interface for OptoCalib."""
from __future__ import annotations
import argparse
import json
import cv2
from optocalib import calibrate_image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="optocalib", description="OptoCalib scientific image calibration CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate", help="Calibrate an input image")
    cal.add_argument("input", help="Path to input image")
    cal.add_argument("-o", "--output", default="calibrated.png", help="Output image path")
    args = parser.parse_args(argv)

    img = cv2.imread(args.input)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {args.input}")
    res = calibrate_image(img)
    cv2.imwrite(args.output, res["image"])
    summary = {k: v for k, v in res.items() if k != "image"}
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
