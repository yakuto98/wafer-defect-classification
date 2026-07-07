\# 🔬 Wafer Map Defect Pattern Classification



> Multi-label CNN classifier for semiconductor wafer defect detection

> using the MixedWM38 dataset (38,015 wafer maps, 38 defect patterns)



📂 \*\*Repo:\*\* https://github.com/yakuto98/wafer-defect-classification



\---



\## Business Problem



In semiconductor fabrication, identifying defect patterns on wafer maps

is critical for diagnosing root causes of yield loss. A single wafer can

exhibit multiple defect types simultaneously (mixed defects) — making

this a \*\*multi-label classification\*\* problem, not a standard multi-class

one. Manual inspection by engineers is slow and inconsistent at scale.



This project builds a CNN-based system that automatically classifies all

defect patterns present on a wafer map in a single forward pass.



\---



\## Results



| Metric | Score |

|---|---|

| Mean F1 (all classes) | \*\*0.9839\*\* |

| Exact Match Accuracy | \*\*96.04%\*\* |

| Test Loss | 0.0192 |



\*\*Per-Class F1 on Test Set:\*\*



| Defect Pattern | F1 Score | Test Support |

|---|---|---|

| Center | 1.0000 | 2,587 |

| Donut | 1.0000 | 2,377 |

| Edge-Ring | 0.9927 | 2,404 |

| Loc | 0.9930 | 3,604 |

| Random | 0.9833 | 179 |

| Edge-Loc | 0.9849 | 2,605 |

| Scratch | 0.9764 | 3,713 |

| Near-Full | 0.9412 | 34 |



Near-Full achieves F1=0.94 with only 34 test samples — the model

generalizes well even on severely underrepresented classes.



\---



\## Dataset



<cite index="2-1">MixedWM38 contains 38,015 wafer map images, each stored as a 52×52

matrix. Pixel values encode 0 (no die), 1 (passing die), and 2

(failing die). The dataset covers 38 defect categories: 1 normal

class, 8 single-defect patterns, and 29 mixed-defect combinations.</cite>



This is a \*\*multi-label\*\* problem: each wafer is assigned an 8-bit

binary vector indicating which of the 8 primary defect types are

present (alone or in combination).



| Split | Samples |

|---|---|

| Train | 26,610 |

| Validation | 3,802 |

| Test | 7,603 |



\---



\## Model Architecture



```

Input (1 × 52 × 52)

&#x20;   ↓

Conv2d(1→32) + BN + ReLU × 2 + MaxPool + Dropout2d

&#x20;   ↓

Conv2d(32→64) + BN + ReLU × 2 + MaxPool + Dropout2d

&#x20;   ↓

Conv2d(64→128) + BN + ReLU + MaxPool + Dropout2d

&#x20;   ↓

Flatten → FC(4608→256) → ReLU → Dropout(0.5) → FC(256→8)

&#x20;   ↓

BCEWithLogitsLoss (sigmoid threshold=0.5 at inference)

```



\*\*Total parameters:\*\* 1,321,448



\---



\## Key Technical Decisions



\*\*Multi-label formulation.\*\*

Each wafer can have multiple defect types simultaneously. Using

`BCEWithLogitsLoss` with 8 independent sigmoid outputs (instead of

softmax) correctly models this — each output is an independent

binary classifier for one defect type.



\*\*Data augmentation.\*\*

Random horizontal/vertical flips and 90° rotations applied during

training. Wafer defect patterns are rotationally symmetric in real

fab settings, making these augmentations physically meaningful rather

than arbitrary.



\*\*Exact Match Accuracy as primary metric.\*\*

Standard accuracy would be misleading for multi-label problems.

Exact Match requires all 8 labels to be predicted correctly — a

stricter and more meaningful metric for fab use cases where partial

misclassification still leads to wrong root-cause diagnosis.



\*\*Class imbalance handling.\*\*

Near-Full (149 samples) and Random (866 samples) are severely

underrepresented. Rather than oversampling, the model handles this

implicitly via `BCEWithLogitsLoss` which treats each label

independently — Near-Full achieves F1=0.94 without special treatment.



\*\*Early stopping.\*\*

Training stopped at epoch 28 of 30 (patience=7), preventing

overfitting. Best model checkpoint saved at epoch 21 (val F1=0.9822).



\---



\## Training Details



| Hyperparameter | Value |

|---|---|

| Optimizer | Adam (lr=1e-3, weight\_decay=1e-4) |

| LR Scheduler | ReduceLROnPlateau (factor=0.5, patience=3) |

| Batch size | 64 |

| Epochs | 30 (early stop at 28) |

| Device | NVIDIA GeForce MX450 (CUDA) |

| Training time | \~36s/epoch (\~17 min total) |



\---



\## Tech Stack



Python · PyTorch · torchvision · scikit-learn · NumPy · Matplotlib



\---



\## Project Structure



```

wafer-defect-classification/

├── src/

│   ├── dataset.py      # PyTorch Dataset + DataLoader

│   ├── model.py        # WaferCNN architecture

│   ├── train.py        # Training loop + evaluation

│   └── evaluate.py

├── results/

│   ├── 01\_wafer\_samples.png

│   ├── 02\_defect\_patterns.png

│   ├── 03\_training\_history.png

│   ├── 04\_predictions.png

│   └── metrics\_summary.txt

└── requirements.txt

```



\---



\## Running Locally



```bash

git clone https://github.com/yakuto98/wafer-defect-classification.git

cd wafer-defect-classification

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

```



Download MixedWM38 dataset from:

https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets



Place `Wafer\_Map\_Datasets.npz` in `data/` then run training in the

Jupyter notebook.



\---



\## Dataset Source



MixedWM38 Dataset, Donghua University Institute of Intelligent

Manufacturing. Available at:

https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets

