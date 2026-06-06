# YOLOv11s PDF75 Experiment A: Selective SCConv at P5 + Head Fusion

This repository contains Experiment A for testing PDF75-style selective SCConv placement in YOLOv11s.

## Modification

Only two C3k2 layers are replaced with C3k2_SC:

1. P5 backbone C3k2
2. Final P5 head fusion C3k2

No CoordAtt and no SimAM are added in this experiment.

## YAML file

ultralytics/cfg/models/11/yolo11s-expA.yaml

## Experiment A placement

| Location | Module |
|---|---|
| P2 backbone | C3k2 |
| P3 backbone | C3k2 |
| P4 backbone | C3k2 |
| P5 backbone | C3k2_SC |
| P3 head fusion | C3k2 |
| P4 head fusion | C3k2 |
| P5 head fusion | C3k2_SC |

## Model build result

YOLO11s-expA summary:

- 215 layers
- 11,363,392 parameters
- 23.2 GFLOPs

## Training example

from ultralytics import YOLO

model = YOLO("ultralytics/cfg/models/11/yolo11s-expA.yaml").load("yolo11s.pt")

model.train(
    data="/content/drive/MyDrive/your_dataset/data.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    patience=50,
    optimizer="auto",
    seed=42,
    name="expA_pdf75_scconv_p5_head"
)
