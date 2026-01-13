\# NLP Risk Classification System



An explainable NLP-based risk classification system built with TensorFlow and FastAPI.



\## Features

\- Sentence-level risk detection

\- Risk levels: Low / Medium / High

\- Explainable outputs with probabilities

\- REST API for prediction



\## Tech Stack

\- Python

\- TensorFlow / Keras

\- scikit-learn

\- FastAPI

\- Joblib



\## API Example

POST `/predict`



```json

{

&nbsp; "text": "I will sue your company. This is fraud."

}



