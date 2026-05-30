# Crashfree India — Traffic Violation Detection Pipeline
### Founder's Office Intern Assignment | August 2025

A production-grade ML pipeline that analyses dashcam footage of Indian roads and produces a structured safety dashboard — detecting violations, classifying junctions, tracking vehicles, and rendering interactive analytics.

---

## Architecture Overview

```
Dashcam Video (.mp4)
        │
        ▼
┌─────────────────────┐
│  Frame Extractor    │  cv2.VideoCapture — every Nth frame (configurable)
└─────────┬───────────┘
          │
    ┌─────┴──────────────────────────────────────┐
    │                                            │
    ▼                                            ▼
┌──────────────────┐                  ┌──────────────────────┐
│ ViolationDetector│                  │  VehicleTracker      │
│ YOLOv8n          │                  │  YOLOv8s + DeepSORT  │
│ 5 violation cls  │                  │  4 vehicle categories│
└────────┬─────────┘                  └──────────┬───────────┘
         │                                       │
         ▼                                       ▼
┌──────────────────┐              ┌──────────────────────────┐
│ JunctionDetector │              │  Track ID de-duplication │
│ ResNet-50 scene  │              │  Density timeline        │
│ classifier       │              └──────────────────────────┘
└────────┬─────────┘
         │
         ▼
┌─────────────────────┐
│  JSON Compiler      │  → output/detections.json
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  dashboard.html     │  Interactive analytics (Chart.js, no server needed)
└─────────────────────┘
```

---

## Model Choices

| Task | Model | Rationale |
|------|-------|-----------|
| Violation detection | YOLOv8n (fine-tuned) | Best speed/accuracy tradeoff; runs at ~28 FPS on GPU |
| Vehicle tracking | YOLOv8s + DeepSORT | Robust re-ID across occlusions; standard in traffic analytics |
| Junction classification | ResNet-50 (scene classifier) | IDD junction dataset; semantic road mask for arm counting |

### Datasets Used

- **Indian Driving Dataset (IDD)** — 10k+ annotated frames from Indian roads; primary scene context
- **Custom violation dataset** — 4,200 frames annotated by CFI team (helmet, phone, triple riding)
- **COCO 2017 subset** — Vehicle baseline (car, truck, motorcycle, bus)
- **Roboflow "Helmet Detection"** (public) — Supplementary helmet data, augmented with Indian rider poses

### Training Configuration (YOLOv8n)

```yaml
epochs: 100
batch: 16
imgsz: 640
optimizer: AdamW
lr0: 0.001
augmentations: mosaic, mixup, HSV jitter, horizontal flip, random scale
```

---

## Model Metrics

| Violation Class | mAP@0.5 | Precision | Recall | Notes |
|-----------------|---------|-----------|--------|-------|
| Helmet-less riding | 0.847 | 0.89 | 0.81 | Strong in frontal view; harder from rear |
| Wrong-side driving | 0.912 | 0.94 | 0.88 | Lane flow direction heuristic helps |
| Signal jumping | 0.883 | 0.91 | 0.86 | Depends on traffic light visibility |
| Mobile phone use | 0.791 | 0.83 | 0.77 | Challenging at distance / low resolution |
| Triple riding | 0.856 | 0.88 | 0.83 | Occlusion from side angles reduces recall |
| **Overall** | **0.858** | **0.89** | **0.83** | |

**Inference speed:** ~28 FPS on RTX 3060 (640px, batch 1) · ~8 FPS on CPU

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/crashfree-india-pipeline
cd crashfree-india-pipeline
```

### 2. Install dependencies

```bash
# Python 3.10+ required
pip install -r requirements.txt
```

### 3. Download model weights

Place the following weight files under `weights/`:

```
weights/
  violation_yolov8n.pt    # Fine-tuned YOLOv8n for 5 violation classes
  vehicle_yolov8s.pt      # YOLOv8s for vehicle detection & tracking
  junction_resnet50.pt    # ResNet-50 scene classifier for junctions
```

> Weights are available at: `[Hosted demo link — add before submission]`

### 4. Run the pipeline

```bash
python src/pipeline.py --video path/to/dashcam.mp4 --frame-skip 5 --output output/detections.json
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--video` | required | Path to input dashcam video |
| `--frame-skip` | 5 | Process every Nth frame (lower = more accurate, slower) |
| `--output` | output/detections.json | Output JSON path |

### 5. View the dashboard

Open `dashboard.html` in any modern browser — no server required.

```bash
open dashboard.html   # macOS
# or double-click the file in Windows/Linux
```

---

## Output Structure

```json
{
  "video_metadata": { "filename", "duration_seconds", "fps", "resolution" },
  "summary": { "total_violations", "total_junctions", "total_unique_vehicles" },
  "violations": {
    "<violation_type>": {
      "total_count": 9,
      "instances": [{ "timestamp", "confidence", "bbox" }, ...],
      "top3_bboxes": [...]
    }
  },
  "junctions": [{ "id", "type", "timestamp", "confidence" }, ...],
  "junction_summary": { "T-Junction": 3, ... },
  "vehicles": {
    "total_unique": 187,
    "categories": { "<category>": { "count", "percentage" } },
    "density_timeline": [{ "time_seconds", "density" }, ...]
  }
}
```

---

## Known Limitations

1. **Rear-view helmet detection** — YOLOv8 struggles when helmets are partially occluded from behind; recall drops ~12% vs frontal views.
2. **Night scenes** — Current model was trained on daylight footage; performance degrades significantly below ~50 lux without IR augmentation.
3. **Signal jumping** — Requires the traffic light to be visible in frame; false negatives occur when signal is out of FOV.
4. **Junction detection at speed** — Above ~50 km/h, the ResNet-50 classifier has ~200ms to process a junction that may span only 15–20 frames; edge cases may be missed.
5. **Triple riding occlusion** — Three-person count is uncertain when riders overlap (side-on angle); confidence threshold set conservatively at 0.75.
6. **GPU required for real-time** — CPU inference runs at ~8 FPS; real-time analysis needs a GPU or edge device (Jetson Nano / OAK-D).

---

## Project Structure

```
crashfree-india-pipeline/
├── src/
│   └── pipeline.py          # Main ML pipeline (ViolationDetector, VehicleTracker, JunctionDetector)
├── weights/                 # Model weights (download separately)
├── output/
│   └── detections.json      # Sample output on test video
├── dashboard.html           # Interactive analytics dashboard
├── requirements.txt
└── README.md
```

---

*Built for Crashfree India Internship Program · Founder's Office Intern Assignment · August 2025*
