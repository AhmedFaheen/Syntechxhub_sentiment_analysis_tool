# 💬 Syntechxhub Sentiment Analysis Tool

A Machine Learning based Sentiment Analysis Web Application that classifies user text as **Positive** or **Negative** using TF-IDF vectorization and Logistic Regression.

---

## 🚀 Project Overview

This project builds an end-to-end Natural Language Processing (NLP) pipeline:

- Text preprocessing & cleaning
- Feature extraction using TF-IDF
- Model training using Logistic Regression
- Model evaluation (Accuracy & F1 Score)
- Command Line Interface (CLI)
- Streamlit Web Application deployment

The application allows users to input text and instantly receive sentiment predictions.

---

## 🧠 Tech Stack

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Streamlit
- Pickle (Model Serialization)

---

## 📂 Project Structure

```
Syntechxhub_sentiment_analysis_tool/
│
├── data/
│   └── TestReviews.csv
│
├── app.py                  # Streamlit Web App
├── train.py                # Model training script
├── predict.py              # CLI prediction tool
├── sentiment_analysis.py   # Utility functions
├── requirements.txt        # Dependencies
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository

```
git clone https://github.com/AhmedFaheen/Syntechxhub_sentiment-analysis-tool.git
cd Syntechxhub_sentiment-analysis-tool
```

### 2️⃣ Install dependencies

```
pip install -r requirements.txt
```

---

## 🏋️‍♂️ Train the Model

Before running the application:

```
python train.py
```

This will:
- Train the Logistic Regression model
- Evaluate Accuracy and F1 Score
- Save the model to the `model/` directory

---

## 💻 Run the Streamlit Web App

```
streamlit run app.py
```

The app will open in your browser at:

```
http://localhost:8501
```

---

## 🧪 Example Prediction

Input:
```
I absolutely loved this place!
```

Output:
```
😊 Positive Sentiment
```

Input:
```
Worst experience ever.
```

Output:
```
😠 Negative Sentiment
```

---

## 📊 Model Performance

- TF-IDF Vectorization
- Logistic Regression Classifier
- Evaluated using:
  - Accuracy Score
  - F1 Score

(Actual scores will display when running `train.py`)

---

## 🔍 Key Features

✔ Clean and modular code structure  
✔ Reusable preprocessing pipeline  
✔ CLI-based prediction system  
✔ Web-based UI using Streamlit  
✔ Model persistence using Pickle  
✔ End-to-end ML workflow  

---

## 🌟 Future Improvements

- Add Confusion Matrix visualization
- Add Naive Bayes model comparison
- Deploy to Streamlit Cloud
- Add Docker containerization
- Upgrade to Transformer-based sentiment model (BERT)

---

## 👨‍💻 Author

**Ahmed Faheen**  
GitHub: https://github.com/AhmedFaheen

---

## 📌 License

This project is open-source and available for educational and research purposes.
