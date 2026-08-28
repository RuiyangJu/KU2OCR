# LSTA KuOCR
## Kuzushiji Character Detection
### CODH Dataset
After removing unannotated negative samples from the original 6,151 document images, the dataset contains:
* 44 Japanese historical books
* 5,409 document images
* 1,086,287 bounding-box annotations

### Five-fold Train/Valid
| Fold  | Train | Train Books | Valid | Valid Books |
| :--: | :--: | :--: | :--: | :--: |
| fold0 | 4,335 | 35 | 1,074 | 9 |
| fold1 | 4,328 | 35 | 1,081 | 9 |
| fold2 | 4,327 | 35 | 1,082 | 9 |
| fold3 | 4,337 | 35 | 1,072 | 9 |
| fold4 | 4,309 | 36 | 1,100 | 8 |

### Train
```
  python3 train.py --model ultralytics/cfg/models/v8/yolov8l.yaml --data dataset/folds/fold0/data.yaml --name yolov8l_fold0
  python3 train.py --model ultralytics/cfg/models/v8/yolov8l.yaml --data dataset/folds/fold1/data.yaml --name yolov8l_fold1
  python3 train.py --model ultralytics/cfg/models/v8/yolov8l.yaml --data dataset/folds/fold2/data.yaml --name yolov8l_fold2
  python3 train.py --model ultralytics/cfg/models/v8/yolov8l.yaml --data dataset/folds/fold3/data.yaml --name yolov8l_fold3
  python3 train.py --model ultralytics/cfg/models/v8/yolov8l.yaml --data dataset/folds/fold4/data.yaml --name yolov8l_fold4
```

### Valid
```
  cd detection
  python3 valid.py --model runs/detect/yolov8l_fold0/weights/best.pt --data dataset/folds/fold0/data.yaml --name yolov8l_fold0_val
  python3 valid.py --model runs/detect/yolov8l_fold1/weights/best.pt --data dataset/folds/fold1/data.yaml --name yolov8l_fold1_val
  python3 valid.py --model runs/detect/yolov8l_fold2/weights/best.pt --data dataset/folds/fold2/data.yaml --name yolov8l_fold2_val
  python3 valid.py --model runs/detect/yolov8l_fold3/weights/best.pt --data dataset/folds/fold3/data.yaml --name yolov8l_fold3_val
  python3 valid.py --model runs/detect/yolov8l_fold4/weights/best.pt --data dataset/folds/fold4/data.yaml --name yolov8l_fold4_val
```

### Experimental Results
