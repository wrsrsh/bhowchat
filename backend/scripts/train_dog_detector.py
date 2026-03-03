#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train dog-face detector with Ultralytics YOLO.')
    parser.add_argument('--data-yaml', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--project', required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--output-weights', required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_yaml = Path(args.data_yaml).resolve()
    config_path = Path(args.config).resolve()
    project = Path(args.project).resolve()
    output_weights = Path(args.output_weights).resolve()

    if not data_yaml.exists():
      raise SystemExit(f'data yaml not found: {data_yaml}')
    if not config_path.exists():
      raise SystemExit(f'config not found: {config_path}')

    with config_path.open('r', encoding='utf-8') as f:
      cfg = yaml.safe_load(f) or {}

    model_name = cfg.pop('model', 'yolov8n.pt')

    train_kwargs = dict(cfg)
    train_kwargs.update(
      {
        'data': str(data_yaml),
        'device': args.device,
        'project': str(project),
        'name': args.name,
        'exist_ok': True,
      }
    )

    model = YOLO(model_name)
    model.train(**train_kwargs)

    best_weights = project / args.name / 'weights' / 'best.pt'
    if not best_weights.exists():
      raise SystemExit(f'Training finished but best.pt not found at {best_weights}')

    output_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, output_weights)

    trained = YOLO(str(best_weights))
    trained.val(data=str(data_yaml), device=args.device)
    trained.export(format='onnx', simplify=True)

    print(f'Saved trained weights to: {output_weights}')


if __name__ == '__main__':
    main()
