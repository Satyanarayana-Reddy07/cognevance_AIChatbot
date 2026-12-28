# AI Chatbot using NLP

A study assistant that answers basic AI and Machine Learning questions.

## Technologies
Python, NLTK, scikit-learn, Flask, Matplotlib

## Run
```
pip install -r requirements.txt
python train.py
python app.py
```
Open http://127.0.0.1:5000 in a browser.

## Workflow
1. Intents, example sentences and replies are stored in `data/intents.json`
2. `preprocess.py` lowercases, tokenizes and stems the text
3. TF-IDF features and Logistic Regression recognize the intent
4. The chatbot returns that intent's reply, or a fallback if confidence is below 0.20
5. Flask serves the chat page

## Outputs
- `models/chatbot.joblib`: trained model
- `outputs/accuracy.txt`: test results
- `outputs/confusion_matrix.png`: confusion matrix

## screenshot
<img width="1920" height="1014" alt="screenshot" src="https://github.com/user-attachments/assets/ae4f5cac-f539-4374-8d25-fdfcbedb4e3e" />

