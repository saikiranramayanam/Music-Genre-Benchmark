# 🎵 Music Genre Classification Benchmarking

## 📌 Project Overview

This project benchmarks multiple machine learning algorithms for music genre classification using the GTZAN Music Genre Features dataset.

The objective is to compare different classifiers, evaluate their performance, and serialize the best-performing model for future predictions.

---

## 📂 Dataset

Dataset: GTZAN Music Genre Features

File Used:

```
features_30_sec.csv
```

The dataset contains:

- 1000 music samples
- 10 music genres
- 58 numerical audio features
- Balanced classes

Genres:

- Blues
- Classical
- Country
- Disco
- Hip-hop
- Jazz
- Metal
- Pop
- Reggae
- Rock

---

## 🚀 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn
- Joblib

---

## 📁 Project Structure

```text
Music-Genre-Benchmark/

├── data/
│   └── features_30_sec.csv
│
├── notebooks/
│   └── eda.ipynb
│
├── output/
│   ├── benchmark_results.csv
│   ├── benchmark_comparison.png
│   ├── best_model.joblib
│   ├── scaler.joblib
│   ├── label_encoder.joblib
│   └── best_model_metrics.json
│
├── src/
│   ├── preprocess.py
│   └── train.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone <repository-url>
```

Move inside the project

```bash
cd Music-Genre-Benchmark
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Project

Run the notebook

```bash
jupyter notebook
```

or

Run the training script

```bash
python src/train.py
```

---

## 📊 Models Evaluated

- Logistic Regression
- Support Vector Machine
- Random Forest

Evaluation Metrics:

- Accuracy
- Precision
- Recall
- Macro F1 Score

---

## 🏆 Benchmark Results

| Model | Accuracy | Macro F1 |
|--------|---------:|---------:|
| Logistic Regression | 0.740 | 0.740 |
| Support Vector Machine | 0.735 | 0.734 |
| Random Forest | **0.780** | **0.778** |

---

## ✅ Best Model

Random Forest

Accuracy

```
78%
```

Macro F1 Score

```
0.778
```

Serialized using

```
Joblib
```

---

## 📈 Outputs

The project generates:

- benchmark_results.csv
- benchmark_comparison.png
- best_model.joblib
- scaler.joblib
- label_encoder.joblib
- best_model_metrics.json

---

## 📌 Future Improvements

- Hyperparameter tuning
- Cross-validation
- Feature selection
- Deep learning models
- Web deployment using Flask/FastAPI

---

## 👨‍💻 Author

Sai Kiran