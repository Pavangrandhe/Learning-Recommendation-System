This project builds a simple end-to-end recommendation system that suggests learning items (courses, exercises, or resources) using student interaction data.

The system includes data preprocessing, model training, evaluation, and a Streamlit web application to test recommendations.

Project Features

Popular baseline (top items)

Collaborative Filtering

SASRec (Transformer based sequence model)

Precision@K / Recall@K evaluation

Streamlit web app for live recommendations

Project Structure
recsys/
├── data/
├── src/
├── models/
├── app/
└── README.md

How to Run
1. Install Requirements
pip install -r requirements.txt

2. Preprocess Data
python src/preprocessing.py

3. Train Models
python src/train_cf.py
python src/train_sasrec.py

4. Run Evaluation
python src/eval.py

5. Run Web App
streamlit run app/streamlit_app.py

Output Examples
CLI Example
SASRec Recommendations for user 50:
[50, 121, 100, 300, 269, 151, 181, 1, 258, 117]

Streamlit Example

Enter user ID

Choose model (Popular / CF / SASRec)

Get recommended items list
