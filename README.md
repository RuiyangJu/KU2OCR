# KU²OCR: Efficient OCR for Historical Japanese Books
>[arXiv](https://arxiv.org/abs/2612.39435) |
>[Project](https://ruiyangju.github.io/KU2OCR)

<p align="left">
  <img src="images/logo.png" width="1024" alt="KU²OCR Logo">
</p>

## 👉 Examples
<p align="left">
  <img src="images/demo1.gif" width="640" alt="KU²OCR Demo-1">
</p>

<p align="left">
  <img src="images/demo2.gif" width="640" alt="KU²OCR Demo-2">
</p>

## 🛠️ Installation
Download the KU²OCR system from [here](https://1drv.ms/u/c/56c255dd1bb9ae9e/IQC5P0aL2h3eQKgA_pRkrFwAAT7OLGPq-9xoMOtNWocGkf0?e=FV6TYW).

Create a Conda environment and install the required dependencies:
```
conda create -n KU2OCR python=3.10
conda activate KU2OCR
pip install -r requirements.txt
```

## 🚀 Usage
Run OCR inference on an input image or a directory of images:
```
python predict.py \
  --source path/to/img \
  --output path/to/output \
  --device 0 \
  --batch-size 1
```

#### Arguments
```
--source: Path to an input image or a directory containing images.
--output: Directory for saving OCR results.
--device: Device used for inference (e.g., 0 for GPU 0).
--batch-size: Number of images processed per batch.
```

#### Visualization
Visualize the OCR results using the following command:

```
python visual.py \
  --input output/run \
  --output1 output/overlay \
  --output2 output/text_image
```

The visualization results are saved in two directories:
- `overlay/`: OCR results overlaid on the original images.
- `text_image/`: Recognized text rendered in black on a white background.

## 🌐 KU²OCR-Web
We provide a web version of KU²OCR. You can find source code [here](https://github.com/RuiyangJu/KU2OCR-Web).

<p align="left">
  <img src="images/web.png" width="640" alt="KU²OCR-Web">
</p>

## ⚙️ Model Training
<details>
<summary><b>Training and Validation Details</b></summary>

## Environment
```
git clone https://github.com/RuiyangJu/KU2-OCR.git
conda create -n KU2OCR python=3.10
conda activate KU2OCR
pip install -r requirements.txt
```

## 🧩 Character Detection
### Data Sources
We used the [CODH Kuzushiji Dataset](https://codh.rois.ac.jp/char-shape/), which provides page images and character-level bounding-box annotations for historical Japanese documents. 

For the annotation specifications, please refer to the [National Institute of Japanese Literature (NIJL)](https://www.nijl.ac.jp/pages/cijproject/info/dataset.html).

From the source collection of **6,151 document images**, our preprocessing produced a detection dataset comprising:

- **44 historical Japanese books**;
- **5,409 page images**;
- **1,086,287 character-level bounding-box annotations**.

All character bounding boxes were treated as a single detection class.

The processed dataset is as follows:

```
detection/
└── dataset_codh/
    ├── images/
    │   ├── <page_id>.jpg
    │   └── ...
    └── labels/
        ├── <page_id>.txt
        └── ...
```

### Book-disjoint Five-fold Cross-validation
All pages from the same book were assigned to the same fold, ensuring that no book appeared in both the training and validation sets within a fold.

| Fold | Train Books | Train Pages | Train BBoxes | Valid Books | Valid Pages | Valid BBoxes |
|:--|--:|--:|--:|--:|--:|--:|
| fold0 | 35 | 4,335 | 867,093 | 9 | 1,074 | 219,194 |
| fold1 | 35 | 4,328 | 866,065 | 9 | 1,081 | 220,222 |
| fold2 | 35 | 4,327 | 871,085 | 9 | 1,082 | 215,202 |
| fold3 | 35 | 4,337 | 871,052 | 9 | 1,072 | 215,235 |
| fold4 | 36 | 4,309 | 869,853 | 8 | 1,100 | 216,434 |

The generated files are stored under:

```
detection/dataset_codh/folds/
├── fold0/
│   ├── data.yaml
│   ├── train.txt
│   ├── val.txt
│   └── val_books.txt
├── fold1/
├── fold2/
├── fold3/
└── fold4/
```

### Experiments
We evaluated **YOLOv8-L, YOLOv9-C, YOLOv10-L, YOLO11-L, and YOLOv12-L** using the [Ultralytics](https://www.ultralytics.com/) implementation under the book-disjoint five-fold cross-validation protocol.

#### Five-fold Training
```
for model in yolov8l yolov9c yolov10l yolo11l yolov12l; do
  case "$model" in
    yolov8l)  version=v8 ;;
    yolov9c)  version=v9 ;;
    yolov10l) version=v10 ;;
    yolo11l)  version=11 ;;
    yolov12l) version=v12 ;;
  esac

  for fold in 0 1 2 3 4; do
    python detection/train.py \
      --model "detection/ultralytics/cfg/models/${version}/${model}.yaml" \
      --data "detection/dataset_codh/folds/fold${fold}/data.yaml" \
      --batch "$batch" \
      --name "${model}_fold${fold}"
  done
done
```

#### Five-fold Validation
```
for model in yolov8l yolov9c yolov10l yolo11l yolov12l; do
  for fold in 0 1 2 3 4; do
    python detection/valid.py \
      --model "detection/runs/detect/${model}_fold${fold}/weights/best.pt" \
      --data "detection/dataset_codh/folds/fold${fold}/data.yaml" \
      --name "${model}_fold${fold}_val"
  done
done
```

#### Five-fold Results
We selected **YOLO11-L** as the final detection architecture by considering both detection accuracy and inference latency.

| Model | Params (M) | FLOPs (G) | Latency@A5000 (ms) | Precision (%) | Recall (%) | AP<sub>50</sub> (%) | AP<sub>50–95</sub> (%) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| YOLOv8-L | 43.61 | 164.8 | 8.09 ± 0.04 | 98.26 ± 0.43 | **98.08 ± 0.61** | 98.72 ± 0.55 | 88.02 ± 1.59 |
| YOLOv9-C | 25.32 | 102.3 | 7.86 ± 0.04 | 98.26 ± 0.49 | 98.02 ± 0.61 | 98.70 ± 0.56 | 87.96 ± 1.53 |
| YOLOv10-L | 25.72 | 126.3 | 7.84 ± 0.02 | **98.40 ± 0.39** | 94.76 ± 1.32 | 97.08 ± 0.49 | 87.18 ± 1.59 |
| YOLO11-L | **25.28** | 86.6 | **7.50 ± 0.03** | 98.28 ± 0.43 | 97.96 ± 0.67 | **98.74 ± 0.48** | 88.26 ± 1.43 |
| YOLOv12-L | 26.39 | **82.1** | 10.53 ± 0.10 | 98.16 ± 0.46 | 97.98 ± 0.71 | 98.70 ± 0.60 | **88.34 ± 1.45** |

#### Epoch Selection
We selected **177 epochs** by maximizing the unweighted mean validation AP<sub>50–95</sub> across the five YOLO11-L training curves, considering epochs available in all five folds.

<p align="left">
  <img src="images/Epoch_AP50_95.png" width="640" alt="Mean validation AP50–95 across five YOLO11-L folds">
</p>

### Final Model Training
After architecture and epoch selection, we trained **YOLO11-L from scratch** on all **5,409 page images**, containing **1,086,287 character-level bounding boxes**, for **177 epochs**.
```
python end2end/detection/train_base.py \
  --data detection/dataset_codh/folds/fold0/data.yaml \
  --imgsz 1280 \
  --device 0 \
  --batch 16
```
  
## 🧩 Character Classification
### Data Sources
#### CODH Kuzushiji Dataset
The [Center for Open Data in the Humanities (CODH)](https://codh.rois.ac.jp/char-shape/) provides pre-cropped character images from historical Japanese books. 

The CODH character-crop dataset used in our classification experiments contains:

- **44 historical Japanese books**;
- **4,328 Unicode character classes**;
- **1,086,326 character images**.

#### HI Kuzushiji Dataset
The [Historiographical Institute, The University of Tokyo](https://lab.hi.u-tokyo.ac.jp/datasets/kuzushiji) provides cropped Kuzushiji character images from historical Japanese documents. 

- **5,896 Unicode character classes**;
- **325,261 character images**.

For the CODH-based model comparisons, HI served as an external, out-of-domain (OOD) evaluation dataset. Model training and per-epoch validation used the CODH training and validation splits.

For final model training, we combined all CODH and HI character images, yielding **1,411,587 images** across **6,781 unique character classes**. HI contributes **2,453 classes** outside the CODH vocabulary.

### Dataset Preparation
```
classification/
├── dataset_codh/
│   ├── characters/...
│   ├── classes.json
│   ├── book_splits.json
│   ├── metadata.csv
│   └── splits/
│       ├── fold0_train.csv
│       ├── fold0_valid.csv
│       ├── ...
│       ├── fold4_train.csv
│       └── fold4_valid.csv
└── dataset_hi/
    ├── images/...
    └── labels.csv
```

### Book-disjoint Five-fold Train/Validation
The CODH dataset was divided into five folds at the **book level**. All character images from the same book remained in one fold.

| Fold | Train Books | Train Classes | Train Characters | Valid Books | Valid Classes | Valid Characters |
|:--|--:|--:|--:|--:|--:|--:|
| fold0 | 35 | 4,060 | 867,132 | 9 | 2,654 | 219,194 |
| fold1 | 35 | 4,004 | 866,065 | 9 | 2,895 | 220,261 |
| fold2 | 35 | 4,083 | 871,124 | 9 | 2,796 | 215,202 |
| fold3 | 35 | 4,103 | 871,091 | 9 | 2,780 | 215,235 |
| fold4 | 36 | 4,201 | 869,892 | 8 | 2,526 | 216,434 |

#### METOM Teacher
The teacher is [SakanaAI/Metom](https://huggingface.co/SakanaAI/Metom), with **2,703 output classes** and a native input size of **128 × 128**.

Keep these files together:

```
classification/models/Metom/
├── config.json
├── preprocessor_config.json
├── configuration_metom.py
├── modeling_metom.py
└── model.safetensors
```

### Experiments
We compared **ResNet-18, MobileNetV3-Large, and EfficientNet-B0**, implemented in [Torchvision](https://docs.pytorch.org/vision/stable/models.html), using book-disjoint five-fold cross-validation on CODH.

Students use **64 × 64 RGB inputs**, white square padding, and ImageNet normalization. Training uses random affine augmentation. Torchvision ImageNet-pretrained initialization is enabled by default; `--no_pretrained` disables it.

#### Five-fold Training with Cross-Entropy
```
for model in resnet18 mobilenet_v3_large efficientnet_b0; do
  for fold in 0 1 2 3 4; do
    python classification/train_ce.py \
      --dataset_root classification/dataset_codh \
      --output_dir classification/outputs/ce_fivefold \
      --model "$model" \
      --fold "$fold" \
      --epochs 100 \
      --batch_size 128 \
      --image_size 64 \
      --device cuda
  done
done
```

#### Five-fold Training with Knowledge Distillation
We evaluated **KD, DKD, DIST, LSKD, and SKD** using METOM as the teacher. 

The student and teacher keep their respective preprocessing and input sizes, with shared geometric augmentation parameters during training.

```
for model in resnet18 mobilenet_v3_large efficientnet_b0; do
  for method in kd dkd dist lskd skd; do
    for fold in 0 1 2 3 4; do
      python classification/train_kd.py \
        --dataset_root classification/dataset_codh \
        --output_dir classification/outputs/kd_fivefold \
        --teacher_dir classification/models/Metom \
        --model "$model" \
        --method "$method" \
        --fold "$fold" \
        --epochs 100 \
        --batch_size 512 \
        --image_size 64 \
        --temperature 4 \
        --ce_weight 1 \
        --kd_weight 1 \
        --device cuda \
        --data_backend packed
    done
  done
done
```

#### OOD Evaluation
We evaluated the METOM teacher, CE baselines, and distilled students on **all 325,261 HI images**.

```
python classification/test_metom.py \
  --dataset_root classification/dataset_hi \
  --model_dir classification/models/Metom \
  --local_files_only \
  --output_dir classification/outputs/ce_ood_test/metom/full \
  --device cuda

for model in resnet18 mobilenet_v3_large efficientnet_b0; do
  python classification/test_ce.py \
    --dataset_root classification/dataset_hi \
    --checkpoint_root classification/outputs/ce_fivefold \
    --output_dir "classification/outputs/ce_ood_test/${model}/full" \
    --model "$model" \
    --device cuda
done

for model in resnet18 mobilenet_v3_large efficientnet_b0; do
  for method in kd dkd dist lskd skd; do
    python classification/test_kd.py \
      --dataset_root classification/dataset_hi \
      --checkpoint_root classification/outputs/kd_fivefold \
      --output_dir "classification/outputs/kd_ood_test/${model}/${method}/full" \
      --model "$model" \
      --method "$method" \
      --device cuda
  done
done
```

#### OOD Results: Cross-Entropy Baselines and Teacher
| Model | Classes | Input Size | Params (M) | FLOPs (M) | Top-1 (%) | Top-5 (%) |
|:--|--:|:--|--:|--:|--:|--:|
| EfficientNet-B0 | 4,328 | 64 × 64 | 9.55 | 75.01 | 42.48 ± 0.60 | 61.15 ± 0.70 |
| MobileNetV3-Large | 4,328 | 64 × 64 | 9.75 | 51.26 | 41.00 ± 0.39 | 58.99 ± 0.53 |
| ResNet-18 | 4,328 | 64 × 64 | 13.40 | 300.52 | 42.27 ± 0.37 | 60.76 ± 0.25 |
| METOM (ViT) | 2,703 | 128 × 128 | 5.64 | 665.93 | 42.77 | 62.95 |

Parameter counts depend on the model architecture and the number of output classes. FLOPs additionally depend on the input image size. The complexity figures above describe the experimental models with their listed output class counts; the final student model supports **6,781 classes**.

#### OOD Results: Distilled Students
All distilled students below use the **4,328-class CODH output vocabulary** and **64 × 64 inputs**.
| Student | Method | Top-1 (%) | Top-5 (%) |
|:--|:--|--:|--:|
| EfficientNet-B0 | KD | 47.52 ± 0.26 | 67.97 ± 0.40 |
| EfficientNet-B0 | DKD | 46.00 ± 0.34 | 66.98 ± 0.28 |
| EfficientNet-B0 | DIST | 44.83 ± 0.30 | 65.61 ± 0.28 |
| EfficientNet-B0 | LSKD | 45.50 ± 0.25 | 66.24 ± 0.29 |
| EfficientNet-B0 | SKD | 47.31 ± 0.50 | 67.73 ± 0.50 |
| MobileNetV3-Large | KD | 46.77 ± 0.45 | 67.29 ± 0.36 |
| MobileNetV3-Large | DKD | 45.71 ± 0.21 | 66.66 ± 0.26 |
| MobileNetV3-Large | DIST | 44.64 ± 0.09 | 65.35 ± 0.15 |
| MobileNetV3-Large | LSKD | 44.74 ± 0.42 | 65.18 ± 0.44 |
| MobileNetV3-Large | SKD | 46.58 ± 0.33 | 67.24 ± 0.25 |
| ResNet-18 | KD | 47.14 ± 0.37 | 67.23 ± 0.19 |
| ResNet-18 | DKD | 46.13 ± 0.21 | 66.70 ± 0.17 |
| ResNet-18 | DIST | 45.17 ± 0.23 | 65.71 ± 0.19 |
| ResNet-18 | LSKD | 45.01 ± 0.25 | 65.22 ± 0.25 |
| ResNet-18 | SKD | 47.01 ± 0.38 | 66.88 ± 0.28 |

### Epoch Selection
For the final **ResNet-18 + KD** configuration, we selected **97 epochs** by maximizing the unweighted mean **CODH validation Top-1 accuracy** across the five training curves, considering epochs available in all five folds.

<p align="left">
  <img src="images/Epoch_Top1.png" width="640" alt="ResNet-18 with KD: CODH validation Top-1 accuracy across five folds and their mean">
</p>

### Final Model Training
We trained the final **ResNet-18 student with KD** for **97 epochs** on all **1,411,587 CODH and HI character images**, using the frozen **METOM teacher**.

The combined dataset contains **6,781 classes**:

- **2,703 teacher-covered classes** receive cross-entropy supervision and, for samples with a covered ground-truth label, the KD objective.
- **4,078 classes outside the teacher vocabulary** receive cross-entropy supervision.

For KD-covered samples, the student's shared-class logits are aligned with the teacher's output ordering before computing the temperature-scaled KL-divergence loss. Cross-entropy is computed over all **6,781 student outputs** for all samples.

```
python end2end/classification/train_base.py \
  --dataset_root classification/dataset_codh \
  --ood_root classification/dataset_hi \
  --teacher_dir classification/models/Metom \
  --epochs 97 \
  --image_size 64 \
  --device cuda \
  --batch_size 512
```

## 🧩 Character Patch Extraction
### Character Cropping
We evaluate three character cropping methods: **Pillow** and **OpenCV** on CPU, and **RoIAlign** on GPU. 

All methods extract character patches resized to 64 × 64 pixels.

**Pillow:**
```
python crop/pil.py \
  --image_dir path/to/page_images \
  --labels_dir path/to/yolo_labels \
  --save_root crop/outputs/pil \
  --image_size 64
```

**OpenCV:**
```
python crop/opencv.py \
  --image_dir path/to/page_images \
  --labels_dir path/to/yolo_labels \
  --save_root crop/outputs/opencv \
  --image_size 64
```

**RoIAlign:**
```
python crop/roialign.py \
  --image_dir path/to/page_images \
  --labels_dir path/to/yolo_labels \
  --save_root crop/outputs/roi_align \
  --device 0 \
  --precision fp32 \
  --image_size 64 \
  --save_format both
```

### Cropping Evaluation
We compare the three cropping methods using identical ground-truth bounding boxes across five validation folds. 

The extracted 64 × 64 character patches are classified using the corresponding knowledge-distilled ResNet-18 models.

Latency is measured in milliseconds per page image on an Intel Core i5-11600K CPU or an NVIDIA RTX A5000 GPU, excluding classifier inference.

| Method | Device | Latency (ms/page) | Top-1 Accuracy (%) | Top-5 Accuracy (%) |
|:--|:--:|--:|--:|--:|
| Pillow | CPU | 22.34 ± 2.00 | 95.68 ± 0.73 | **99.42 ± 0.13** |
| **OpenCV** | CPU | **12.05 ± 0.99** | 95.64 ± 0.72 | 99.41 ± 0.13 |
| RoIAlign | GPU | 12.44 ± 1.78 | **95.69 ± 0.72** | **99.42 ± 0.13** |

## 🧩 Reading Order Prediction
We compare five reading-order prediction methods: **AdaCC** from [Multi-Stage-KCR](https://github.com/RuiyangJu/Multi-Stage-KCR), **Simple Rules**, **Adaptive Rules**, and **Deep-AR** from [Lamb et al.](https://arxiv.org/abs/2106.06786), and **our proposed method**.

All methods use character bounding boxes in the original page coordinate system.

### Input Data

Run all commands below from the repository root. 

Prepare the ordering dataset under `ordering/dataset_codh/`:
```
ordering/dataset_codh/
├── manifest.csv
├── annotations/
│   └── <page_id>.json
└── folds/
    ├── fold0/
    │   ├── train.txt
    │   └── val.txt
    ├── fold1/
    ├── fold2/
    ├── fold3/
    └── fold4/
```

### Five-fold Train
**Deep-AR** is the only method that requires training. We train one model per fold using the corresponding training partition.

```
for fold in 0 1 2 3 4; do
  python ordering/lamb/train.py \
    --train "ordering/dataset_codh/folds/fold${fold}/train.txt" \
    --no-val \
    --output "ordering/lamb/runs/deep_ar/fold${fold}"
done
```

### Five-fold Prediction
For each fold, we generate predictions on its held-out pages. 

Prediction files preserve character instance IDs, allowing repeated Unicode characters to be evaluated as distinct instances.

#### AdaCC
```
for fold in 0 1 2 3 4; do
  python ordering/ju/adacc.py \
    --input "ordering/dataset_codh/folds/fold${fold}/val.txt" \
    --output-dir "ordering/results/adacc/fold${fold}_texts" \
    --order-output "ordering/results/adacc/fold${fold}_predictions.jsonl"
done
```

#### Simple Rules and Adaptive Rules
```
for method in simple adaptive; do
  for fold in 0 1 2 3 4; do
    python ordering/lamb/run.py \
      --method "$method" \
      --input "ordering/dataset_codh/folds/fold${fold}/val.txt" \
      --reference-size 640 \
      --output "ordering/results/${method}/fold${fold}_predictions.jsonl"
  done
done
```

#### Deep-AR
Use the checkpoint trained on the corresponding fold's training partition.
```
for fold in 0 1 2 3 4; do
  python ordering/lamb/run.py \
    --method deep_ar \
    --input "ordering/dataset_codh/folds/fold${fold}/val.txt" \
    --checkpoint "ordering/lamb/runs/deep_ar/fold${fold}/best.pt" \
    --batch-size 1 \
    --output "ordering/results/deep_ar/fold${fold}_predictions.jsonl"
done
```

#### Proposed Method
```
for fold in 0 1 2 3 4; do
  python ordering/ours/ours.py \
    --input "ordering/dataset_codh/folds/fold${fold}/val.txt" \
    --output-dir "ordering/results/ours/fold${fold}_texts" \
    --order-output "ordering/results/ours/fold${fold}_predictions.jsonl"
done
```

### Five-fold Evaluation
Evaluate all five methods against the same held-out annotations:

```
for method in adacc simple adaptive deep_ar ours; do
  for fold in 0 1 2 3 4; do
    python ordering/evaluate.py \
      --input "ordering/dataset_codh/folds/fold${fold}/val.txt" \
      --predictions "ordering/results/${method}/fold${fold}_predictions.jsonl" \
      --output "ordering/results/${method}/fold${fold}_evaluation.json" \
      --require-order-cer
  done
done
```

## 🧩 Region Score Network
We train a ResNet50-based region-score network on CODH character annotations and adapt it to the NDL training set. 

The resulting character regions are aligned with the supplied text-line transcriptions to generate pseudo labels for downstream detection and classification fine-tuning.

### Train the Region-Score Network on CODH
```
python regionscore/train.py \
  --dataset detection/dataset_codh \
  --output regionscore/runs/resnet50_codh_50k \
  --device cuda:0
```

### Adapt the Region-Score Network to the NDL Training Set
```
python regionscore/retrain.py \
  --checkpoint regionscore/runs/resnet50_codh_50k/last.pt \
  --ndl-root path/to/dataset_ndl/train \
  --codh-dataset detection/dataset_codh \
  --box-decoder watershed \
  --output regionscore/runs/ndl_finetuned_watershed \
  --device cuda:0
```

This pipeline generates initial pseudo labels from the CODH checkpoint and fine-tunes the region-score network on selected NDL text lines with CODH replay.

Watershed character counts are inferred independently of transcription length.

Only lines with an exact count match that also pass the quality checks are exported for region-score fine-tuning.

### Generate Pseudo Labels with the Fine-Tuned Network
#### NDL Training Set
```
python regionscore/predict.py \
  --checkpoint regionscore/runs/ndl_finetuned_watershed/finetune/last.pt \
  --box-decoder watershed \
  --ndl-root path/to/dataset_ndl/train \
  --output regionscore/predictions/ndl_finetuned_watershed \
  --device cuda:0
```

### Detection Fine-Tuning
#### Prepare 640 × 640 Training Crops
```
python end2end/detection/prepare_fullpage_data.py \
  --predictions regionscore/predictions/ndl_finetuned_watershed \
  --output end2end/detection/dataset_ndl/ndl_finetuned_watershed_crop640 \
  --maximum-missing-ratio 0.0 \
  --crop-size 640 640 \
  --crop-stride 320 320
```

#### Compare CODH Replay Ratios
```
for ratio in 0.0 0.25 0.50 0.75; do
  python end2end/detection/finetune_pseudo.py \
    --model end2end/detection/yolo11l_final_177epochs/final_model.pt \
    --data end2end/detection/dataset_ndl/ndl_finetuned_watershed_crop640/data.yaml \
    --replay-root detection/dataset_codh \
    --replay-ratio "$ratio" \
    --output "end2end/detection/pseudo_finetune_replay${ratio/./}"
done
```

### Classification Fine-Tuning
```
for ratio in 0.0 0.25 0.50 0.75; do
  python end2end/classification/finetune_pseudo.py \
    --checkpoint end2end/classification/resnet18_kd_final_97epochs/last.pth \
    --predictions regionscore/predictions/ndl_finetuned_watershed \
    --images-root path/to/dataset_ndl/train/img \
    --dataset-root classification/dataset_codh \
    --ood-root classification/dataset_hi \
    --replay-ratio "$ratio" \
    --output-dir "end2end/classification/pseudo_finetune_replay${ratio/./}"
done
```

## 🔄 End-to-End OCR
Prepare the NDL test data locally and replace `path/to/dataset_ndl/test` with its location:

```
test/
├── img/<page_id>.<image_extension>
└── gt/<page_id>.txt
```

### Prediction
```
for ratio in 00 025 050 075; do
  python end2end/predict.py \
    --stage all \
    --source "path/to/dataset_ndl/test/img" \
    --detector "end2end/detection/pseudo_finetune_replay${ratio}/weights/best.pt" \
    --classifier "end2end/classification/pseudo_finetune_replay${ratio}/best.pth" \
    --output "end2end/outputs/batch_ndl_${ratio}" \
    --device 0 \
    --imgsz 1280 \
    --batch-size 16
done
```

Each run produces:
```
end2end/outputs/batch_ndl_<ratio>/
├── predictions.jsonl      # Character boxes and classification predictions
├── reading_order.jsonl    # Ordered character instances and page text
├── text/<page_id>.txt     # Recognized text in predicted reading order
├── labels/<page_id>.txt   # Retained character boxes in YOLO format
└── summary.json           # Run settings, counts, and timing
```

### Evaluation
Evaluate the recognized page texts against the corresponding GT transcriptions:
```
for ratio in 00 025 050 075; do
  python end2end/evaluate.py \
    --pred_dir "end2end/outputs/batch_ndl_${ratio}/text" \
    --gt_dir "path/to/dataset_ndl/test/gt" \
    --out_csv "end2end/outputs/batch_ndl_${ratio}/evaluation.csv"
done
```

</details>

## 🎓 Citation
If you find our paper useful in your research, please consider citing:
```
  @article{ju2026ku2ocr,
    title={{KU$^{2}$OCR}: Efficient OCR for Japanese Historical Books},
    author={Ju, Rui-Yang and Kameko, Hirotaka and Hashimoto, Kazuma and Yamashita, Kohei and Mori, Shinsuke},
    journal={arXiv preprint arXiv:2612.39435},
    year={2026}
  }
```

## 📄 License
<img src="./images/CC-BY-SA.png" alt="CC BY-SA 4.0 License" width="100" style="vertical-align: middle;">  

This work is licensed under a [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
