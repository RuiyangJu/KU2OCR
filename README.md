# KU²OCR: Efficient OCR for Japanese Historical Books
>[arXiv](https://arxiv.org/abs/)
>[Project](https://ruiyangju.github.io/KU2-OCR/)

<p align="left">
  <img src="images/logo.png" width="1024" alt="KU²OCR Logo">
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

## 🌐 KU²OCR-Web
We provide a web version of KU²OCR. You can find source code [here](https://github.com/RuiyangJu/KU2-OCR-Web).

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
We used the [CODH Kuzushiji Dataset](https://codh.rois.ac.jp/char-shape/), which provides page images and character-level bounding-box annotations for Japanese historical documents. 

For the annotation specifications, please refer to the [National Institute of Japanese Literature (NIJL)](https://www.nijl.ac.jp/pages/cijproject/info/dataset.html).

From the source collection of **6,151 document images**, our preprocessing produced a detection dataset comprising:

- **44 Japanese historical books**;
- **5,409 page images**;
- **1,086,287 character-level bounding-box annotations**.

All character bounding boxes were treated as a single detection class.

The processed dataset as follows:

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
    yolov12l) version=v12; batch=8 ;;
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
The [Center for Open Data in the Humanities (CODH)](https://codh.rois.ac.jp/char-shape/) provides pre-cropped character images from Japanese historical books. 

The CODH character-crop dataset used in our classification experiments contains:

- **44 Japanese historical books**;
- **4,328 Unicode character classes**;
- **1,086,326 character images**.

#### HI Kuzushiji Dataset
The [Historiographical Institute, The University of Tokyo](https://lab.hi.u-tokyo.ac.jp/datasets/kuzushiji) provides cropped Kuzushiji character images from Japanese historical documents. 

- **5,896 Unicode character classes**;
- **325,261 character images**.

For the CODH-based model comparisons, HI served as an external, out-of-domain (OOD) evaluation dataset. Model training and per-epoch validation used the CODH training and validation splits.

For final model training, we combined all CODH and HI character images, yielding **1,411,587 images** across **6,781 unique character classes**. HI contributes **2,453 classes** outside the CODH vocabulary.

The OOD results below describe the CODH-trained experimental models. The final model was trained using HI as part of the combined training data, without a held-out HI evaluation split.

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
        --dataset_root ./dataset \
        --model "$model" \
        --fold "$fold" \
        --epochs 100 \
        --batch_size 128
    done
  done
```

#### Five-fold Training with Knowledge Distillation
```
  for model in resnet18 mobilenet_v3_large efficientnet_b0; do
    for method in kd dkd dist lskd skd; do
      for fold in 0 1 2 3 4; do
        python classification/train_kd.py \
          --model "$model" \
          --method "$method" \
          --fold "$fold" \
          --device cuda \
          --data_backend packed
      done
    done
  done
```

#### OOD Validation
- We evaluated the Metom teacher, the cross-entropy baselines, and the distilled student models on the HI dataset.
  ```
    python classification/test_metom.py --device cuda
    
    for model in resnet18 mobilenet_v3_large efficientnet_b0; do
      python classification/test_ce.py \
        --model "$model"
    done
    
    for model in resnet18 mobilenet_v3_large efficientnet_b0; do
      for method in kd dkd dist lskd skd; do
        python classification/test_kd.py \
          --model "$model" \
          --method "$method"
      done
    done
  ```

#### OOD Results: Cross-Entropy Baselines and Teacher
| Model | Classes | Input Size | Params (M) | FLOPs (M) | Top-1 (%) | Top-5 (%) |
|:--|--:|:--|--:|--:|--:|--:|
| EfficientNet-B0 | 4,328 | 64 × 64 | 9.55 | 75.01 | 42.48 ± 0.60 | 61.15 ± 0.70 |
| MobileNetV3-Large | 4,328 | 64 × 64 | 9.75 | 51.26 | 41.00 ± 0.38 | 58.99 ± 0.53 |
| ResNet-18 | 4,328 | 64 × 64 | 13.40 | 300.52 | 42.27 ± 0.37 | 60.76 ± 0.25 |
| Metom (ViT) | 2,703 | 128 × 128 | 5.64 | 665.925 | 42.77 | 62.95 |

- Parameter counts depend on the model architecture and the number of output classes. FLOPs additionally depend on the input image size. The complexity figures above describe the experimental models with their listed output class counts; the final student model supports **6,781 classes**.

### Epoch Selection
- We selected a final training duration of **97 epochs** based on validation Top-1 accuracy across the five folds.

  <p align="left">
    <img src="images/Epoch_Top1.png" width="640" alt="Validation Top-1 accuracy across five folds by epoch">
  </p>

### Final Model Training
- We trained the final character classification model for **97 epochs** on all **1,411,587 Kuzushiji character images** from the [CODH Kuzushiji Dataset](https://codh.rois.ac.jp/char-shape/) and the [HI Kuzushiji Dataset](https://lab.hi.u-tokyo.ac.jp/datasets/kuzushiji), using **knowledge distillation (KD)** with **Metom** as the teacher and **ResNet-18** as the student.
- The combined dataset contains **6,781 character classes**, of which **2,703** are covered by the teacher model. For these shared classes, the corresponding student outputs were aligned with the teacher outputs according to the teacher's class ordering before computing the distillation loss. The remaining **4,078 classes**, which are outside the teacher's label space, were learned through direct supervision.
  ```
    python end2end/classification/train.py \
      --image_size 64 \
      --device cuda \
      --batch_size 512
  ```
  
## 🧩 Reading Order Prediction
#### Five-fold Train
```
  for fold in 0 1 2 3 4; do
      python lamb/train.py \
          --train "dataset/folds/fold${fold}/train.txt" \
          --no-val \
          --output "lamb/runs/deep_ar/fold${fold}"
  done
```

#### Five-fold Run
```
  cd ordering

  for fold in 0 1 2 3 4; do
      python ju/adacc.py \
          --input "dataset/folds/fold${fold}/val.txt" \
          --output-dir "results/adacc/fold${fold}_texts" \
          --order-output "results/adacc/fold${fold}_predictions.jsonl" 
  done

  for method in simple adaptive; do
      for fold in 0 1 2 3 4; do
          python lamb/run.py \
              --method "$method" \
              --input "dataset/folds/fold${fold}/val.txt" \
              --output "results/${method}/fold${fold}_predictions.jsonl"
      done
  done

  for fold in 0 1 2 3 4; do
      python lamb/run.py \
          --method deep_ar \
          --input "dataset/folds/fold${fold}/val.txt" \
          --checkpoint "lamb/runs/deep_ar/fold${fold}/best.pt" \
          --output "results/deep_ar/fold${fold}_predictions.jsonl"
  done

  for fold in 0 1 2 3 4; do
      python ours/ours.py \
          --input "dataset/folds/fold${fold}/val.txt" \
          --output-dir "results/ours/fold${fold}_texts" \
          --order-output "results/ours/fold${fold}_predictions.jsonl" 
  done
```

#### Five-fold Evaluation
```
  cd ordering

  for fold in 0 1 2 3 4; do
      python evaluate.py \
          --input "dataset/folds/fold${fold}/val.txt" \
          --predictions "results/adacc/fold${fold}_predictions.jsonl" \
          --output "results/adacc/fold${fold}_evaluation.json" 
  done

  for method in simple adaptive deep_ar; do
      for fold in 0 1 2 3 4; do
          python evaluate.py \
              --input "dataset/folds/fold${fold}/val.txt" \
              --predictions "results/${method}/fold${fold}_predictions.jsonl" \
              --output "results/${method}/fold${fold}_evaluation.json"
      done
  done

  for fold in 0 1 2 3 4; do
      python evaluate.py \
          --input "dataset/folds/fold${fold}/val.txt" \
          --predictions "results/ours/fold${fold}_predictions.jsonl" \
          --output "results/ours/fold${fold}_evaluation.json" 
  done
```

## Resgion Score Map
### Train CRAFT on CODH Dataset
```
  python end2end/regionscore/train.py --output end2end/runs/resnet50_codh_50k
```
### Retrain CRAFT on NDL Training Set
``` 
  python end2end/regionscore/retrain.py --box-decoder watershed
``` 
### Predict on NDL Test Set
```
  python regionscore/predict.py \
    --checkpoint regionscore/runs/ndl_finetuned_watershed/finetune/last.pt \
    --box-decoder watershed \
    --ndl-root /home/ju/data/dataset_ndl/test \
    --output regionscore/predictions/ndl_finetuned_watershed_test
```
### Detection
```
  python end2end/detection/prepare_fullpage_data.py \
    --predictions regionscore/predictions/ndl_finetuned_watershed \
    --output end2end/detection/dataset_ndl/ndl_finetuned_watershed \
    --maximum-missing-ratio 0.0 \
    --crop-size 640 640 \
    --crop-stride 320 320
```

```
  for ratio in 0.0 0.25 0.50 0.75; do
      python end2end/detection/finetune_pseudo.py \
          --replay-ratio "$ratio" \
          --output "end2end/detection/pseudo_finetune_replay${ratio/./}"
  done
```

### Classification
- Data is in `/home/ju/data/KU2_OCR/regionscore/predictions/ndl_finetuned_watershed`.
```
  for ratio in 0.0 0.25 0.50 0.75; do
      python end2end/classification/finetune_pseudo.py --replay-ratio "$ratio"
  done
```
#### Test
```
  for ratio in 00 025 050 075; do
      python end2end/predict.py \
          --source /home/ju/data/dataset_ndl/test/img \
          --output "end2end/outputs/batch_cls_${ratio}" \
          --classifier "/home/ju/data/KU2_OCR/end2end/classification/pseudo_finetune_replay${ratio}/final_model.pth" \
          --device 0 \
          --batch-size 16
  done
```

```
  for ratio in 00 025 050 075; do
      python end2end/evaluate.py \
          --input "end2end/outputs/batch_cls_${ratio}/reading_order.jsonl" \
          --gt-dir /home/ju/data/dataset_ndl/test/gt \
          --out-csv "end2end/outputs/batch_cls_${ratio}/evaluation.csv"
  done
```

## Evaluation
Evaluate the OCR predictions against ground-truth transcriptions:
  ```
    python end2end/evaluate.py \
      --pred_dir end2end/outputs/batch/text \
      --gt_dir path/to/gt \
      --out_csv end2end/outputs/batch/evaluation.csv
  ```

</details>

## 🎓 Citation
If you find our paper useful in your research, please consider citing:
```
```

## 📄 License
<img src="./images/CC-BY-SA.png" alt="CC BY-SA 4.0 License" width="100" style="vertical-align: middle;">  

This work is licensed under a [Creative Commons Attribution-ShareAlike 4.0 International License (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/).
