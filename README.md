# Handwritten Digit Recognition ✍️🔢

A machine learning project that recognises handwritten digits (0–9) from images. I compare five models, including a neural network, and tune the best one. It also includes a script that reads **your own handwriting** from a photo or drawing.

The final model is a tuned **Support Vector Machine** with **98.1% accuracy** on 360 unseen test images (7 mistakes).

## Dataset

[UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), loaded with scikit-learn's `load_digits()`.

- 1,797 grayscale images, each 8×8 pixels (64 features), with pixel values from 0 to 16
- 10 classes (digits 0–9), roughly balanced with about 180 images each

![Sample digits](images/sample_digits.png)

## Approach

1. **Exploration:** viewed sample images and projected the 64 pixel values into 2D with **PCA** and **t-SNE** to check whether the digits form separate groups.
2. **Train/test split:** 80/20 split, stratified so every digit appears in the same proportion in both sets.
3. **Preprocessing:** `StandardScaler` inside a scikit-learn `Pipeline`, which prevents data leakage.
4. **Model comparison:** 5 models compared with 5-fold stratified cross-validation: Logistic Regression, KNN, Random Forest, SVM, and a neural network (MLP with 128 → 64 hidden units).
5. **Hyperparameter tuning:** `GridSearchCV` over the SVM's `C` and `gamma`.
6. **Evaluation:** accuracy, per-digit precision and recall, a confusion matrix and the misclassified images, all on the untouched test set.

## Results

### Visualising the data

![PCA and t-SNE](images/pca_tsne.png)

PCA, a linear method, shows heavy overlap between digits. t-SNE, which is non-linear, separates them into clear clusters. This suggests a non-linear model such as an RBF-kernel SVM should work well. PCA also shows that 40 principal components, out of 64, keep 95% of the variance.

### Model comparison (5-fold CV accuracy on the training set)

| Model | Accuracy (mean ± std) |
|---|---|
| SVM (RBF) | 0.981 ± 0.006 |
| K-Nearest Neighbors | 0.976 ± 0.010 |
| Neural Network (MLP) | 0.976 ± 0.013 |
| Random Forest | 0.973 ± 0.008 |
| Logistic Regression | 0.968 ± 0.007 |

![Model comparison](images/model_comparison.png)

### Tuned SVM on the test set

Best parameters: `C=5`, `gamma=0.005`

| Metric | Score |
|---|---|
| Accuracy | 0.981 |
| Macro F1 | 0.980 |
| Errors | 7 of 360 |

![Confusion matrix](images/confusion_matrix.png)

### Where the model goes wrong

![Misclassified digits](images/misclassified.png)

Most mistakes involve **8s**: the model scored 91% recall on 8s, its lowest. An 8 drawn with a thin or open loop looks like a 1 or a 4 at 8×8 resolution. The other errors (9→7, 4→7) involve similar shapes, which even people sometimes misread.

## Try it on your own handwriting

```bash
python predict.py my_digit.png
```

Draw a single digit in dark ink on a light background, for example in MS Paint or on paper as a photo. The script converts it to grayscale, crops it to the digit, resizes it to 8×8 and predicts the number.

## How to run

```bash
git clone https://github.com/vare-soham06/handwritten-digit-recognition.git
cd handwritten-digit-recognition
pip install -r requirements.txt
python train.py
```

Running `train.py` saves the plots to `images/`, the scores to `metrics.json` and `model_comparison.csv`, and the trained model to `model.joblib`, which `predict.py` uses.

## Tech stack

Python · scikit-learn · NumPy · pandas · Matplotlib · Pillow

## Future improvements

- Train a convolutional neural network (CNN) with PyTorch on the larger 28×28 MNIST dataset
- Add data augmentation (small rotations and shifts) to make the model more robust
- Build a web app where users draw a digit on a canvas and get a live prediction

## Author

**Soham Vare**, B.Sc. Data Science & AI, JSPM University
[LinkedIn](https://www.linkedin.com/in/soham-vare-868965329) · [GitHub](https://github.com/vare-soham06)
