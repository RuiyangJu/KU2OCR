# KU²OCR: Efficient OCR for Japanese Historical Books
> KU²: Kyoto University × Kuzushiji

## ① Character Detection
<details>
<summary><b>Click to expand Character Detection details</b></summary>
  
### Dataset
[CODH](https://codh.rois.ac.jp/char-shape) provides character-level annotations for character detection. 
After removing unannotated negative samples from the original 6,151 document images, the dataset contains:
* 44 Japanese historical books
* 5,409 page images
* 1,086,287 bounding-box annotations

### Five-fold Train/Validation Split
The five-fold dataset (4.17 GB) for detection is available for download [here](https://1drv.ms/u/c/56c255dd1bb9ae9e/IQCVqRt_5RsIQ4-e-p1SJBHtAQWQFBVyyCxahkeDEsOhZSk?e=C7jnSM).

| Fold | Train Books | Train Pages | Train BBoxes | Valid Books | Valid Pages | Valid BBoxes |
|:--:|--:|--:|--:|--:|--:|--:|
| fold0 | 35 | 4,335 | 867,093 | 9 | 1,074 | 219,194 |
| fold1 | 35 | 4,328 | 866,065 | 9 | 1,081 | 220,222 |
| fold2 | 35 | 4,327 | 871,085 | 9 | 1,082 | 215,202 |
| fold3 | 35 | 4,337 | 871,052 | 9 | 1,072 | 215,235 |
| fold4 | 36 | 4,309 | 869,853 | 8 | 1,100 | 216,434 |


### Experiments
We compared [YOLOv8](https://github.com/ultralytics/yolov8), [YOLOv9](https://github.com/wongkinyiu/yolov9), [YOLOv10](https://github.com/THU-MIG/yolov10), [YOLO11](https://github.com/ultralytics/yolo11), and [YOLO12](https://github.com/sunsmarterjie/yolov12) across the five-fold experiments. 

#### Training
```
  cd detection

  python train.py --model ultralytics/cfg/models/v8/yolov8l.yaml --data dataset/folds/fold0/data.yaml --name yolov8l_fold0
  python train.py --model ultralytics/cfg/models/v8/yolov8l.yaml --data dataset/folds/fold1/data.yaml --name yolov8l_fold1
  python train.py --model ultralytics/cfg/models/v8/yolov8l.yaml --data dataset/folds/fold2/data.yaml --name yolov8l_fold2
  python train.py --model ultralytics/cfg/models/v8/yolov8l.yaml --data dataset/folds/fold3/data.yaml --name yolov8l_fold3
  python train.py --model ultralytics/cfg/models/v8/yolov8l.yaml --data dataset/folds/fold4/data.yaml --name yolov8l_fold4
```

#### Validation
```
  cd detection

  python valid.py --model runs/detect/yolov8l_fold0/weights/best.pt --data dataset/folds/fold0/data.yaml --name yolov8l_fold0_val
  python valid.py --model runs/detect/yolov8l_fold1/weights/best.pt --data dataset/folds/fold1/data.yaml --name yolov8l_fold1_val
  python valid.py --model runs/detect/yolov8l_fold2/weights/best.pt --data dataset/folds/fold2/data.yaml --name yolov8l_fold2_val
  python valid.py --model runs/detect/yolov8l_fold3/weights/best.pt --data dataset/folds/fold3/data.yaml --name yolov8l_fold3_val
  python valid.py --model runs/detect/yolov8l_fold4/weights/best.pt --data dataset/folds/fold4/data.yaml --name yolov8l_fold4_val
```

#### Batch Training / Validation
```
  cd detection

  bash train_fivefold.sh
```

### Results
Based on the results, **YOLO11-L** was selected for its favorable balance between accuracy and model complexity.
#### YOLOv8-L
| Fold | Params | FLOPs | Precision (%) | Recall (%) | mAP50 (%) | mAP50-95 (%) |
| :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| Fold 0 | 43.61M | 164.8G | 98.6 | 93.7 | 96.6 | 84.0 |
| Fold 1 | 43.61M | 164.8G | 98.5 | 95.8 | 97.8 | 87.6 |
| Fold 2 | 43.61M | 164.8G | 97.5 | 96.6 | 97.3 | 87.7 |
| Fold 3 | 43.61M | 164.8G | 98.6 | 94.6 | 97.1 | 87.1 |
| Fold 4 | 43.61M | 164.8G | 98.6 | 93.6 | 96.6 | 88.4 |
| Average | 43.61M | 164.8G | 98.36 | 94.86 | 97.08 | 86.96 |

#### YOLOv9-C
| Fold | Params | FLOPs | Precision (%) | Recall (%) | mAP50 (%) | mAP50-95 (%) |
| :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| Fold 0 | 25.32M | 102.3G | 98.6 | 93.7 | 96.6 | 84.1 |
| Fold 1 | 25.32M | 102.3G | 98.5 | 95.7 | 97.7 | 87.8 |
| Fold 2 | 25.32M | 102.3G | 97.5 | 96.6 | 97.2 | 87.3 |
| Fold 3 | 25.32M | 102.3G | 98.7 | 94.6 | 97.0 | 87.0 |
| Fold 4 | 25.32M | 102.3G | 98.6 | 93.5 | 96.6 | 88.3 |
| Average | 25.32M | 102.3G | 98.38 | 94.82 | 97.02 | 86.90 |

#### YOLOv10-L
| Fold | Params | FLOPs | Precision (%) | Recall (%) | mAP50 (%) | mAP50-95 (%) |
| :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| Fold 0 | 25.72M | 126.3G | 98.6 | 93.7 | 96.6 | 84.5 |
| Fold 1 | 25.72M | 126.3G | 98.6 | 95.5 | 97.7 | 87.7 |
| Fold 2 | 25.72M | 126.3G | 97.7 | 96.6 | 97.4 | 87.7 |
| Fold 3 | 25.72M | 126.3G | 98.6 | 94.6 | 97.1 | 87.3 |
| Fold 4 | 25.72M | 126.3G | 98.5 | 93.4 | 96.6 | 88.7 |
| Average | 25.72M | 126.3G | 98.40 | 94.76 | 97.08 | 87.18 |

#### YOLO11-L
| Fold | Params | FLOPs | Precision (%) | Recall (%) | mAP50 (%) | mAP50-95 (%) |
| :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| Fold 0 | 25.28M | 86.6G | 98.4 | 93.6 | 96.5 | 84.6 |
| Fold 1 | 25.28M | 86.6G | 98.5 | 95.5 | 97.7 | 87.9 |
| Fold 2 | 25.28M | 86.6G | 97.7 | 96.7 | 97.5 | 87.8 |
| Fold 3 | 25.28M | 86.6G | 98.7 | 94.6 | 97.1 | 87.2 |
| Fold 4 | 25.28M | 86.6G | 98.7 | 93.5 | 96.6 | 88.6 |
| Average | 25.28M | 86.6G | 98.40 | 94.78 | 97.08 | 87.22 |

#### YOLOv12-L
| Fold | Params | FLOPs | Precision (%) | Recall (%) | mAP50 (%) | mAP50-95 (%) |
| :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| Fold 0 | 26.39M | 82.1G | 98.5 | 93.7 | 96.6 | 84.7 |
| Fold 1 | 26.39M | 82.1G | 98.3 | 95.5 | 97.7 | 87.7 |
| Fold 2 | 26.39M | 82.1G | 97.4 | 96.4 | 97.1 | 87.8 |
| Fold 3 | 26.39M | 82.1G | 98.7 | 94.6 | 97.1 | 87.6 |
| Fold 4 | 26.39M | 82.1G | 98.5 | 93.5 | 96.6 | 88.7 |
| Average | 26.39M | 82.1G | 98.28 | 94.74 | 97.02 | 87.30 |

</details>

## ② Character Cropping
<details>
<summary><b>Click to expand Character Detection details</b></summary>

### Run
```
  cd cropping

  python run.py
```

</details>
  
## ③ Character Classification

### Dataset:
[CODH](https://codh.rois.ac.jp/char-shape) provides pre-cropped character images for the character classification task, the dataset contains:
* 44 Japanese historical books
* 4,328 Unicode character classes
* 1,086,326 character images

### Five-fold Train/Validation Split
The five-fold dataset for classification is available for download [here]().

| Fold | Train Books | Train Classes | Train Characters | Valid Books | Valid Classes | Valid Characters |
|:--:|--:|--:|--:|--:|--:|--:|
| fold0 | 35 | 4,060 | 867,132 | 9 | 2,654 | 219,194 |
| fold1 | 35 | 4,004 | 866,065 | 9 | 2,895 | 220,261 |
| fold2 | 35 | 4,083 | 871,124 | 9 | 2,796 | 215,202 |
| fold3 | 35 | 4,103 | 871,091 | 9 | 2,780 | 215,235 |
| fold4 | 36 | 4,201 | 869,892 | 8 | 2,526 | 216,434 |

### Experiments
We compared [ResNet](https://docs.pytorch.org/vision/0.27/models/resnet.html), [MobileNetV3](https://docs.pytorch.org/vision/0.27/models/mobilenetv3.html), and [EfficientNet](https://docs.pytorch.org/vision/0.27/models/efficientnet.html) using [Cross-Entropy (CE)](https://docs.pytorch.org/docs/2.14/generated/torch.nn.CrossEntropyLoss.html), [Knowledge Distillation (KD)](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html), and [DIST](https://github.com/hunto/dist_kd) across five-fold experiments.

#### Train (Cross-Entropy)
```
  cd classification

  python train_ce.py --dataset_root ./dataset --model resnet18 --fold 0 --epochs 100 --batch_size 128
  python train_ce.py --dataset_root ./dataset --model mobilenet_v3_large --fold 0 --epochs 100 --batch_size 128
  python train_ce.py --dataset_root ./dataset --model efficientnet_b0 --fold 0 --epochs 100 --batch_size 128
```

#### Batch Train
```
  cd classification

  bash train_ce_fivefold.sh
```
