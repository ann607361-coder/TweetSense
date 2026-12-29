TweetSense – COVID-19 Sentiment Analysis

TweetSense is a Natural Language Processing (NLP) project that analyzes the sentiment of tweets related to COVID-19. It uses deep learning and transformer-based models to classify text into three sentiment categories: Negative, Neutral, and Positive.

The project includes model training, evaluation, comparison, and an interactive web application built with Streamlit.

Project Objectives

- Analyze sentiment in COVID-19-related tweets.
- Apply text preprocessing techniques for NLP.
- Train and compare recurrent neural network models.
- Fine-tune a transformer-based model for sentiment classification.
- Evaluate model performance using standard classification metrics.
- Build an interactive application for sentiment prediction.

Models Used

The project implements three models:

Model| Description
Simple RNN| Recurrent neural network used as a baseline model.
LSTM| Long Short-Term Memory network for learning sequential text patterns.
DistilBERT| Transformer-based model fine-tuned for sentiment classification.

Dataset

The project uses the COVID-19 NLP Text Classification dataset.

The dataset contains tweets labeled with sentiment categories. The original five sentiment classes are simplified into three categories:

- Negative
- Neutral
- Positive

The main text and label columns are used for training and evaluation.

Project Structure
```text
TweetSense/
│
├── app.py
├── sentiment_analysis.ipynb
├── requirements.txt
├── README.md
│
├── data/
│
├── saved_models/
│   ├── lstm_model.keras
│   ├── rnn_model.keras
│   ├── keras_tokenizer.pkl
│   ├── label_encoder.pkl
│   └── sequence_config.json
│
└── screenshots/
```
Note: The DistilBERT model files are distributed separately through GitHub Releases because of their size.

Technologies and Libraries

- Python
- TensorFlow / Keras
- PyTorch
- Hugging Face Transformers
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Emoji
- Contractions

Installation

1. Clone the repository:
```bash
git clone https://github.com/ann607361-coder/TweetSense.git
```
2. Navigate to the project directory:

cd TweetSense

3. Install the required dependencies:
```bash
pip install -r requirements.txt
```
4. Download the DistilBERT model archive from the "GitHub Releases" (https://github.com/ann607361-coder/TweetSense/releases) page and extract its contents into:

saved_models/bert_sentiment_model/

Make sure the extracted folder contains the model configuration, model weights, and tokenizer files.

Running the Application

Start the Streamlit application:
```bash
streamlit run app.py
```
The application allows users to:

- Enter a tweet or any text.
- Select a sentiment analysis model.
- Generate a sentiment prediction.
- View the predicted sentiment.
- View prediction confidence and class probabilities.

Model Evaluation

The models are evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The Jupyter Notebook contains the model training and evaluation workflow, including the comparison of the implemented models.

Conclusion

TweetSense demonstrates the use of recurrent neural networks and transformer-based architectures for sentiment analysis. By comparing Simple RNN, LSTM, and DistilBERT, the project explores different approaches to understanding sentiment in textual data.

The project also provides an interactive Streamlit interface that allows users to test the trained models on new text inputs.

---

Project: TweetSense – COVID-19 Sentiment Analysis
Task: Natural Language Processing (NLP)
Application: Streamlit
