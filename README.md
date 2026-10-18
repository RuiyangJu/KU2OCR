```
for fold in 0 1 2 3 4; do
  for method in kd dkd dist lskd skd; do
    python classification/latency.py \
      --models "ResNet18-${method^^}=classification/outputs/kd_fivefold/resnet18_fold${fold}_${method}/best.pth" \
      --data classification/dataset_ood \
      --split test \
      --fold "$fold" \
      --device 0 \
      --precision fp16 \
      --batch 1 \
      --runs 1 \
      --warmup 20 \
      --output "classification/outputs/latency_ood/fold${fold}"
  done
done
```

# KU²OCR: Efficient OCR for Japanese Historical Books
  <p align="left">
    <img src="images/LOGO.png" width="1024" title="details">
  </p>

## End-to-end OCR
### Environment
  ```
    conda create -n KU2OCR python=3.10
    conda activate KU2OCR
    pip install -r requirements.txt
  ```

### Process a Single Image
  ```
    python end2end/predict.py \
      --source path/to/image.jpg \
      --output end2end/outputs/single \
      --device cpu
  ```

### Process Images in Batches (e.g. Batch Size = 1)
  ```
    python end2end/predict.py \
      --source end2end/dataset_ndl/img \
      --output end2end/outputs/batch \
      --device 0 \
      --batch-size 1 
    
    python end2end/evaluate.py \
      --input end2end/outputs/batch/reading_order.jsonl \
      --gt-dir end2end/dataset_ndl/gt \
      --out-csv end2end/outputs/batch/evaluation.csv
  ```

## ① Character Detection
### Final Model Training
- We trained the final detection model on all **5,409 page images** with **1,086,287 character-level bounding-box annotations** from the [CODH Kuzushiji Dataset](https://codh.rois.ac.jp/char-shape/), using **YOLO11-L** for **177 epochs**.
  ```
    python end2end/detection/train_base.py \
      --imgsz 1280 \
      --device 0 \
      --batch 16
  ```

<details>
<summary><b>Click to expand model and epoch selection details</b></summary>

### Data Source
- [人文学オープンデータ共同利用センター](https://codh.rois.ac.jp/char-shape/) (Center for Open Data in the Humanities, CODH) provides **character-level bounding-box annotations** for Japanese historical documents.
- For the dataset specifications, please refer to [国文学研究資料館](https://www.nijl.ac.jp/pages/cijproject/info/dataset.html) (National Institute of Japanese Literature, NIJL).
- From the original **6,151 document images**, we retained **5,409 page images** with character-level annotations. The processed dataset used in our experiments comprises:
  - 44 Japanese historical books;
  - 5,409 page images;
  - 1,086,287 bounding-box annotations.

### Five-fold Training/Validation Split
| Fold | Train Books | Train Pages | Train BBoxes | Valid Books | Valid Pages | Valid BBoxes |
|:--|--:|--:|--:|--:|--:|--:|
| fold0 | 35 | 4,335 | 867,093 | 9 | 1,074 | 219,194 |
| fold1 | 35 | 4,328 | 866,065 | 9 | 1,081 | 220,222 |
| fold2 | 35 | 4,327 | 871,085 | 9 | 1,082 | 215,202 |
| fold3 | 35 | 4,337 | 871,052 | 9 | 1,072 | 215,235 |
| fold4 | 36 | 4,309 | 869,853 | 8 | 1,100 | 216,434 |

### Experiments
We evaluated [YOLOv8](https://github.com/ultralytics/yolov8), [YOLOv9](https://github.com/WongKinYiu/yolov9), [YOLOv10](https://github.com/THU-MIG/yolov10), [YOLO11](https://github.com/ultralytics/yolo11), and [YOLOv12](https://github.com/sunsmarterjie/yolov12) using five-fold cross-validation.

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
        --model "ultralytics/cfg/models/${version}/${model}.yaml" \
        --data "dataset/folds/fold${fold}/data.yaml" \
        --name "${model}_fold${fold}"
    done
  done
```

#### Five-fold Validation
```
  for model in yolov8l yolov9c yolov10l yolo11l yolov12l; do
    for fold in 0 1 2 3 4; do
      python detection/valid.py \
        --model "runs/detect/${model}_fold${fold}/weights/best.pt" \
        --data "dataset/folds/fold${fold}/data.yaml" \
        --name "${model}_fold${fold}_val"
    done
  done
```

#### Five-fold Results
- We selected **YOLO11-L** as the final detection architecture by considering both detection accuracy and inference latency.

  | Model | Params (M) | FLOPs (G) | Latency (ms/image) | Precision (%) | Recall (%) | AP<sub>50</sub> (%) | AP<sub>50–95</sub> (%) |
  |:--|--:|--:|--:|--:|--:|--:|--:|
  | YOLOv8-L | 43.61 | 164.8 | 8.09 ± 0.04 | 98.26 ± 0.43 | **98.08 ± 0.61** | 98.72 ± 0.55 | 88.02 ± 1.59 |
  | YOLOv9-C | 25.32 | 102.3 | 7.86 ± 0.04 | 98.26 ± 0.49 | 98.02 ± 0.61 | 98.70 ± 0.56 | 87.96 ± 1.53 |
  | YOLOv10-L | 25.72 | 126.3 | 7.84 ± 0.02 | **98.40 ± 0.39** | 94.76 ± 1.32 | 97.08 ± 0.49 | 87.18 ± 1.59 |
  | YOLO11-L | **25.28** | 86.6 | **7.50 ± 0.03** | 98.28 ± 0.43 | 97.96 ± 0.67 | **98.74 ± 0.48** | 88.26 ± 1.43 |
  | YOLOv12-L | 26.39 | **82.1** | 10.53 ± 0.10 | 98.16 ± 0.46 | 97.98 ± 0.71 | 98.70 ± 0.60 | **88.34 ± 1.45** |

#### Epoch Selection
- The final training duration was set to **177 epochs**, corresponding to the peak mean validation AP<sub>50–95</sub> across the five folds for **YOLO11-L**.
  <p align="left">
    <img src="images/Epoch_AP50.png" width="640" title="details">
  </p>
  <p align="left">
     <img src="images/Epoch_AP50_95.png" width="640" title="details">
  </p>

</details>
  
## ② Character Classification
### Final Model Training
- We trained the final character classification model for **97 epochs** on all **1,411,587 Kuzushiji character patches** from the [CODH Kuzushiji Dataset](https://codh.rois.ac.jp/char-shape) and [HI Kuzushiji Dataset](https://lab.hi.u-tokyo.ac.jp/datasets/kuzushiji) using **Knowledge Distillation (KD)**, with **Metom** as the teacher and **ResNet-18** as the student. 
- Of the **6,781** character classes in the combined dataset, **2,703** are covered by the teacher model. For these overlapping classes, knowledge distillation was applied by aligning the corresponding student outputs with the teacher outputs according to the teacher's class ordering. The remaining **4,078** classes, which are not covered by the teacher, were learned through direct supervision.

```
  python end2end/classification/train.py \
    --image_size 64 \
    --device cuda \
    --batch_size 512
```

<details>
<summary><b>Click to expand model and epoch selection details</b></summary>
  
### Data Source

[CODH](https://codh.rois.ac.jp/char-shape) provides pre-cropped character images for the character classification task, the dataset contains:
* 44 Japanese historical books
* 4,328 Unicode character classes
* 1,086,326 character images

### Five-fold Train/Validation Split
The five-fold dataset (2.49 G) for classification is available for download [here](https://1drv.ms/u/c/56c255dd1bb9ae9e/IQB__0dbT0VXR6XPw-fCE6bOAfCpBXoocNv06t1Mi62IAD0?e=PglgUE).

| Fold | Train Books | Train Classes | Train Characters | Valid Books | Valid Classes | Valid Characters |
|:--|--:|--:|--:|--:|--:|--:|
| fold0 | 35 | 4,060 | 867,132 | 9 | 2,654 | 219,194 |
| fold1 | 35 | 4,004 | 866,065 | 9 | 2,895 | 220,261 |
| fold2 | 35 | 4,083 | 871,124 | 9 | 2,796 | 215,202 |
| fold3 | 35 | 4,103 | 871,091 | 9 | 2,780 | 215,235 |
| fold4 | 36 | 4,201 | 869,892 | 8 | 2,526 | 216,434 |

### Out-of-domain (OOD) Validation Set
The OOD Validation Set (1.98 G) for classification is available for download [here](https://1drv.ms/u/c/56c255dd1bb9ae9e/IQD-Njw8l-ZpQKPoUwGlAFNvAQNunvB8E-zG3zHQgq9Y6EM?e=JNZNFs).

| Classes | Characters |
|:--|:--|
| 5,896 | 325,261 |

### Experiments
We compared [ResNet](https://docs.pytorch.org/vision/0.27/models/resnet.html), [MobileNetV3](https://docs.pytorch.org/vision/0.27/models/mobilenetv3.html), and [EfficientNet](https://docs.pytorch.org/vision/0.27/models/efficientnet.html) across five-fold experiments.

#### Five-fold Train (Cross-Entropy)
```
  cd classification

  for model in resnet18 mobilenet_v3_large efficientnet_b0; do
      for fold in 0 1 2 3 4; do
          python train_ce.py \
              --dataset_root ./dataset \
              --model "$model" \
              --fold "$fold" \
              --epochs 100 \
              --batch_size 128 
      done
  done
```

#### Five-fold Results
Based on the mean validation Top-1 Accuracy and FLOPs across the five folds, **EfficientNet-B0** was selected as the final classification architecture.

| Model | Params (M) | FLOPs (M) | Train Top-1 | Train Top-5 | Valid Top-1 | Valid Top-5 |
|:--|--:|--:|--:|--:|--:|--:|
| EfficientNet-B0| 9.55 | 75.01 | 99.97 ± 0.01 | 100.00 ± 0.00 | 92.65 ± 1.19 | 97.78 ± 0.51 |
| MobileNetV3-Large| 9.75 | 51.26 | 99.99 ± 0.00 | 100.00 ± 0.00 | 92.22 ± 1.16 | 97.63 ± 0.49 |
| ResNet-18 | 13.40 | 300.52 | 100.00 ± 0.01 | 100.00 ± 0.00 | 92.74 ± 1.09 | 97.78 ± 0.51 |

### Knowledge Distillation
We trained **EfficientNet-B0** using three methods: [Cross-Entropy (CE)](https://docs.pytorch.org/docs/2.14/generated/torch.nn.CrossEntropyLoss.html), [Knowledge Distillation (KD)](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html), and [DIST](https://github.com/hunto/dist_kd). 
All methods were evaluated using five-fold training/validation splits, and their performance was compared on the **out-of-distribution (OOD) validation set**.

We used the [torchdistill](https://github.com/yoshitomo-matsubara/torchdistill) framework for model training and validation.

```
  cd classification

  git clone https://github.com/yoshitomo-matsubara/torchdistill.git
```

#### Five-fold Train (Knowledge Distillation)
```
  cd classification

  python build_packed_dataset.py \
      --dataset_root ./dataset \
      --output_dir ./dataset/packed_64 \
      --image_size 64 --workers 16 
  
  python build_packed_dataset.py \
      --dataset_root ./dataset \
      --output_dir ./dataset/packed_128_metom \
      --image_size 128 --stretch --resample bicubic \
      --workers 16 

  for method in kd dkd dist lskd skd; do
      for fold in 0 1 2 3 4; do
          python train_kd.py \
              --model efficientnet_b0 \
              --method "$method" \
              --fold "$fold" \
              --device cuda \
              --data_backend packed 
      done
  done
```

#### OOD Valid
```
  cd classification
  
  python test_metom.py --device cuda 
  
  for model in resnet18 mobilenet_v3_large efficientnet_b0; do
      python test_ce.py \
              --model "$model" 
  done
  
  for model in efficientnet_b0 mobilenet_v3_large resnet18; do
      for method in kd dkd dist lskd skd; do
          python test_kd.py \
              --model "$model" \
              --method "$method"
      done
  done
```

#### OOD Results

| Model | Classes | Input Size | Params (M) | FLOPs (M) | Top-1 | Top-5 |
|:--|--:|--:|--:|--:|--:|--:|
| EfficientNet-B0 | 4,328 | 64×64 | 9.55 | 75.01 | 42.48 ± 0.60 | 61.15 ± 0.70 |
| MobileNetV3-Large | 4,328 | 64×64  |9.75 | 51.26 | 41.00 ± 0.38 | 58.99 ± 0.53 |
| ResNet-18 | 4,328 | 64×64 | 13.40 | 300.52 | 42.27 ± 0.37 | 60.76 ± 0.25 |
| Metom (ViT) | 2,703	| 128×128 | 5.64 | 665.925 | 42.77 | 62.95 |
* Notably, Params and FLOPs vary with the number of classes and the input image size.

### Epoch Selection
The final training duration was set to **97** epochs, corresponding to the mean validation Top-1 Accuracy across the five folds.

  <p align="left">
    <img src="images/Epoch_Top1.png" width="1024" title="details">
  </p>
  
  <p align="left">
    <img src="images/Epoch_AP50_Top5.png" width="1024" title="details">
  </p>
  
</details>

## ③ Reading Order Prediction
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
