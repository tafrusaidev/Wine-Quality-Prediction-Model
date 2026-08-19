# 🍷 Wine Quality Prediction Model

Predict whether a wine is **good** or **bad** based on its physicochemical properties, using a Random Forest classifier wrapped in an interactive Streamlit web app.

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
</p>

---

## 📖 Overview

This project explores the **Wine Quality dataset** and builds a machine learning model that classifies wine as **Good** or **Bad** based on 11 physicochemical features such as acidity, sugar content, sulphates, and alcohol level.

The trained model is served through a multi-page **Streamlit** app that lets you:

- 📊 Explore the dataset and quality distribution
- 🔮 Predict wine quality by adjusting feature sliders
- 📈 Visualize correlations, feature importance, and model performance
- 📋 Inspect detailed classification metrics

---

## ✨ Features

| Page | What it does |
|---|---|
| 🏠 **Home** | Dataset overview, sample preview, and quality distribution chart |
| 🔮 **Predict** | Interactive sliders for each feature to get a live quality prediction with confidence scores |
| 📊 **Visualizations** | Correlation heatmap, quality distribution, alcohol vs. quality, feature importance, and confusion matrix |
| 📈 **Model Info** | Accuracy, dataset stats, classification report, model parameters, and feature statistics |

---

## 🗂️ Dataset

The app uses `WineQT.csv`, a variant of the popular **Wine Quality dataset**, containing physicochemical measurements for red wine samples:

- Fixed acidity, volatile acidity, citric acid
- Residual sugar, chlorides
- Free & total sulfur dioxide
- Density, pH, sulphates, alcohol
- Target: `quality` (mapped to a binary **Good / Bad** label)

---

## 🧠 Model

- **Algorithm:** Random Forest Classifier (`n_estimators=100`)
- **Train/Test Split:** 80 / 20
- **Random State:** 42
- **Evaluation:** Accuracy score, confusion matrix, and full classification report (precision, recall, F1)

The model and data are cached with Streamlit's `@st.cache_resource` / `@st.cache_data` decorators for fast reloads.

---

## 🛠️ Tech Stack

- [Python](https://www.python.org/)
- [Streamlit](https://streamlit.io/) — web app framework
- [scikit-learn](https://scikit-learn.org/) — model training & evaluation
- [pandas](https://pandas.pydata.org/) / [NumPy](https://numpy.org/) — data handling
- [Matplotlib](https://matplotlib.org/) / [Seaborn](https://seaborn.pydata.org/) — visualizations

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/tafrusaidev/Wine-Quality-Prediction-Model.git
cd Wine-Quality-Prediction-Model

# (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the app

```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## 📁 Project Structure

```
Wine-Quality-Prediction-Model/
├── WineQT.csv                     # Dataset
├── Wine_Quality_Prediction.ipynb  # Exploratory analysis & model development
├── app.py                         # Streamlit application
├── requirements.txt               # Python dependencies
└── README.md
```

---

## 📓 Notebook

`Wine_Quality_Prediction.ipynb` contains the exploratory data analysis and model-building workflow behind the app — a good starting point if you want to understand the reasoning before diving into `app.py`.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the project
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the **MIT License**.

---

## 🙌 Acknowledgements

- Dataset inspired by the [UCI Wine Quality Dataset](https://archive.ics.uci.edu/dataset/186/wine+quality)

<p align="center">Made with ❤️ and 🍷 by <a href="https://github.com/tafrusaidev">tafrusaidev</a></p>
