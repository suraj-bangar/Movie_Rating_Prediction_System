# 🎬 Movie Rating Prediction System

A complete end-to-end Machine Learning mini-project designed to predict the IMDb rating of a movie based on its characteristics (genre, duration, votes, director, language, year). 

---

## 📑 Table of Contents
1. [Abstract](#abstract)
2. [Problem Statement](#problem-statement)
3. [Methodology](#methodology)
4. [Tech Stack](#tech-stack)
5. [Setup & Execution](#setup--execution)
6. [Conclusion](#conclusion)

---

## 📖 Abstract
With thousands of movies released every year, understanding what drives audience satisfaction is critical for filmmakers and studios. This project explores the relationship between various movie features (such as genre, director, length, and popularity) and their final audience rating. We built a Machine Learning pipeline that uses a Linear Regression model to predict IMDb-style ratings, bundled into an interactive, visually rich Streamlit web application.

## 🎯 Problem Statement
To build a system capable of accurately predicting a movie's rating (on a scale of 1.0 to 10.0) based on multiple input features. The solution must gracefully handle categorical and numerical data, provide a user-friendly interface for manual inputs, and visualize the findings.

## ⚙️ Methodology

1. **Dataset Generation:** Since a localized dataset was needed, a synthetic dataset generator (`generate_data.py`) was developed to mock a real-world movie database. It generates 6000 records mimicking IMDb distributions (including natural skews in votes and durations).
2. **Data Preprocessing:** Input features are split into numerical and categorical types. `scikit-learn`'s `ColumnTransformer` is used to scale numerical features and one-hot encode categorical features like Genre and Language.
3. **Model Training:** A `LinearRegression` model is trained on the preprocessed data. The entire sequence (Preprocessing + Model) is packaged into a scikit-learn `Pipeline` to ensure that data transformation logic is perfectly saved and reused during predictions.
4. **Evaluation:** The model is evaluated using the R² (Coefficient of Determination) score and Mean Squared Error.
5. **Interactive UI:** A real-time web application is built using `Streamlit`. The UI dynamically loads categories from the dataset, validates user inputs, runs the prediction through the saved ML Pipeline, and provides visual insights using `Seaborn` and `Matplotlib`.

## 💻 Tech Stack
*   **Language:** Python 3
*   **Machine Learning:** Scikit-Learn (`LinearRegression`, `ColumnTransformer`, `Pipeline`)
*   **Data Manipulation:** Pandas, NumPy
*   **Web Framework:** Streamlit
*   **Data Visualization:** Matplotlib, Seaborn

## 🚀 Setup & Execution

Follow these simple steps to run the complete workflow on your local machine.

### 1. Install Dependencies
Make sure you have Python installed, then install the required libraries:
```bash
pip install -r requirements.txt
```

### 2. Generate the Dataset
Create the `movies.csv` file consisting of 6000 realistic movie records:
```bash
python generate_data.py
```

### 3. Train the Model
Preprocess the data, train the Linear Regression model, evaluate accuracy, and save the binary `.joblib` pipeline:
```bash
python train_model.py
```

### 4. Run the Streamlit UI
Launch the interactive web application in your browser:
```bash
streamlit run app.py
```

## 🏆 Conclusion
This mini-project successfully demonstrates an end-to-end data science lifecycle. By architecting a robust sklearn pipeline and wrapping the machine learning core with a modern Streamlit frontend, the system allows non-technical users to access predictive analytics and data insights efficiently.
