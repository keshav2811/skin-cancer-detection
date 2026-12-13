# 🩺 Skin Cancer Detection Using Deep Learning

[![CI](https://github.com/keshav2811/skin-cancer-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/keshav2811/skin-cancer-detection/actions/workflows/ci.yml)

An AI-based skin lesion classification project using Convolutional Neural Networks (CNNs) and the HAM10000 dataset to classify dermatoscopic images into seven different skin lesion categories.

## 📌 Project Overview

Skin cancer is one of the most common forms of cancer worldwide. Early identification and classification of suspicious skin lesions can support timely medical evaluation.

This project explores the application of Deep Learning and Computer Vision to classify skin lesion images using a CNN-based approach.

The model is trained using the **HAM10000 (Human Against Machine with 10,000 training images) dataset**, which contains dermatoscopic images representing seven different categories of skin lesions.

**Important:** This is an academic research project and is not intended to replace professional medical diagnosis.

## 🎯 Objectives

- Develop a deep learning model for skin lesion image classification.
- Apply image preprocessing and data analysis techniques.
- Train a CNN model to recognize different skin lesion categories.
- Evaluate model performance using classification metrics.
- Explore the potential of AI-assisted skin cancer screening.

## 🔬 Dataset

**HAM10000 Dataset**

The project uses the HAM10000 dataset, containing 10,015 dermatoscopic image records.

Dataset classes:

| Label | Skin Lesion Category |
|---|---|
| AKIEC | Actinic Keratoses and Intraepithelial Carcinoma |
| BCC | Basal Cell Carcinoma |
| BKL | Benign Keratosis-like Lesions |
| DF | Dermatofibroma |
| MEL | Melanoma |
| NV | Melanocytic Nevi |
| VASC | Vascular Lesions |

Dataset source: [HAM10000 – Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T)

## ⚙️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow / Keras | Deep learning model development |
| CNN | Image classification |
| NumPy | Numerical computations |
| Pandas | Dataset handling |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Label encoding and evaluation |
| PIL | Image processing |
| Kaggle Notebook | Model development and GPU execution |

## 🧠 Model Architecture

The project implements a Convolutional Neural Network (CNN) using Keras.

The notebook includes the following deep learning components:

- Convolutional layers for feature extraction.
- Max Pooling layers for dimensionality reduction.
- Batch Normalization for training stability.
- Dropout for regularization.
- Flatten layer for feature transformation.
- Dense layers for classification.

**Image input size:** 65 × 65 pixels.

**Output:** Seven skin lesion categories.

## ⚠️ Methodology note: data leakage in the original notebook

`FINAL_YEAR_PROJECT.ipynb` balances the classes by **oversampling every class to 6,500 images with replacement, and only then** splitting 75/25 into train and test. Copies of the same photo therefore land on both sides of the split. The test set has 11,375 images, more than the 10,015 in the whole dataset.

Recreating the notebook's resample + split with its own class counts and random seeds shows that **about 93% of test images are exact copies of training images** (99–100% for akiec, bcc, bkl, df, mel and vasc). The reported 96–99% accuracy therefore measures memorisation, not the ability to classify new lesions. The results agree: `nv` is the only class with mostly unseen test images (about 55% copies), and it is also the only class with clearly lower recall (0.92).

HAM10000 has a second trap: many lesions were photographed more than once (`lesion_id`), so even a split without oversampling leaks unless it is done per lesion.

**`train_corrected.py`** fixes this:

1. splits by `lesion_id` (stratified, about 70/15/15), so no lesion appears in two splits,
2. oversamples **only the training split**, and adds flip/rotation/zoom augmentation,
3. picks the best epoch on validation and uses the test set once,
4. reports **balanced accuracy, macro-F1 and melanoma recall**, plus the majority baseline. About 67% of images are benign nevi, so a model that always answers "nv" already scores about 67% accuracy.

### Measured results (leak-free)

Measured on Kaggle (Tesla T4) with `python train_corrected.py --epochs 30` on HAM10000. The split is 7,145 train / 1,429 val / 1,441 test images, and no lesion appears in two splits. Two runs with the same seed differ slightly because GPU training is not bit-for-bit deterministic:

| Metric (held-out lesions) | Run 1 | Run 2 |
|---|---|---|
| Accuracy | 63.6% | 64.2% |
| **Balanced accuracy** | **60.5%** | **59.2%** |
| Macro F1 | 0.484 | 0.479 |
| **Melanoma recall** | **76.0%** | **68.5%** |
| Majority baseline (always "nv") | 67.6% | 67.6% |

Per-class report for run 2 (early stopping at epoch 21):

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| akiec | 0.224 | 0.500 | 0.309 | 34 |
| bcc | 0.712 | 0.416 | 0.525 | 89 |
| bkl | 0.432 | 0.548 | 0.483 | 168 |
| df | 0.106 | 0.556 | 0.179 | 9 |
| mel | 0.291 | 0.685 | 0.408 | 146 |
| nv | 0.966 | 0.676 | 0.795 | 974 |
| vasc | 0.571 | 0.762 | 0.653 | 21 |

**How to read this:** the original notebook reported 96–99% only because test images were copies of training images. On lesions the model has never seen, the same small CNN at 64×64 px reaches about **60% balanced accuracy over 7 classes**, where random guessing gives 14%. It catches **about 7 in 10 melanomas**. Plain accuracy sits just below the 67.6% "always nv" baseline because class balancing deliberately trades nevus accuracy for minority-class recall. For a screening tool that trade is the right one: a missed melanoma costs far more than a false alarm. The next steps that would help most are a pretrained backbone (EfficientNet or ResNet) at higher resolution and test-time augmentation.

## 📂 Repository Structure

```text
skin-cancer-detection/
│
├── FINAL_YEAR_PROJECT.ipynb      # original exploration (has the leakage described above)
│
├── train_corrected.py            # leak-free training + evaluation
│
├── tests/test_corrected.py       # split / leakage / end-to-end tests
│
├── requirements.txt
│
├── Final_Report_Skin_Cancer_.pdf
│
├── Skin_cancer_Research_Paper.pdf
│
└── README.md
```

## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/keshav2811/skin-cancer-detection.git
```

### 2. Navigate to the project directory

```bash
cd skin-cancer-detection
```

### 3. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn pillow scikit-learn tensorflow
```

### 4. Download the dataset

Download the HAM10000 dataset and its metadata file from the official dataset source.

Ensure the following files are available:

- HAM10000_metadata.csv
- HAM10000 image files

### 5. Configure the dataset path

The original notebook uses a Kaggle dataset path:

```python
skin_df = pd.read_csv(
    '/kaggle/input/skin-cancer-lesions-inzip/HAM10000_metadata.csv'
)
```

If running locally, update the path to your downloaded dataset location.

### 6. Run the notebook

Open the notebook:

```bash
jupyter notebook FINAL_YEAR_PROJECT.ipynb
```

Alternatively, upload it to Kaggle or Google Colab, configure the dataset and select a GPU runtime where available.

Execute the notebook cells sequentially.

### 7. Run the corrected pipeline

```bash
pip install -r requirements.txt
python train_corrected.py --data /kaggle/input/skin-cancer-lesions-inzip
```

On Kaggle, attach the HAM10000 dataset and run the same command in a notebook cell with `!` in front. The metrics are printed and saved to `results.json`, ready to copy into the table above.

### 8. Run the tests

```bash
pytest -v
```

The tests check that no lesion appears in two splits, that oversampling only touches training rows, and that the whole pipeline runs end to end on synthetic images. One test reproduces the original oversample-then-split method and confirms that it leaks, so the bug can't come back unnoticed. GitHub Actions runs them on every push.

## 📊 Evaluation Metrics

The model should be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

These metrics help assess classification performance across the seven lesion categories.

Actual performance values should be reported from the executed model rather than assumed.

## 📑 Project Documentation

Additional project documentation is available in this repository:

- **Final Project Report:** `Final_Report_Skin_Cancer_.pdf`
- **Research Paper:** `Skin_cancer_Research_Paper.pdf`
- **Implementation:** `FINAL_YEAR_PROJECT.ipynb`

## 🔮 Future Enhancements

- Experiment with transfer learning architectures such as ResNet50, EfficientNet and MobileNet.
- Develop a Streamlit-based interface for image uploads and predictions.
- Improve model interpretability using Grad-CAM.
- Evaluate performance on independent datasets.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. Predictions generated by the model must not be considered medical advice or a confirmed diagnosis. Always consult a qualified dermatologist for medical evaluation.

## 👨‍💻 Author

**Keshav Kumar**

M.Tech – Artificial Intelligence & Machine Learning

GitHub: [@keshav2811](https://github.com/keshav2811)

---

⭐ If you find this project interesting, consider giving the repository a star!

