# Project Report: AI Chatbot using NLP

## Objective
Answer common AI and Machine Learning questions through a web chat.

## Training data
Hand-written set of 19 intents with 190 example sentences. A separate set of 57 differently worded sentences is used only for testing.

## Method
Text is lowercased, tokenized and stemmed with NLTK. TF-IDF word and character n-grams are classified with Logistic Regression. Each intent has a fixed reply.

## Testing and improvement
A basic TF-IDF word model scored 86.0% on the test set. Adding stemming and word and character n-grams raised it to 89.5%.

## Limitations and future work
The bot only knows its listed topics, gives fixed replies and has no conversation memory. Similar topics, such as supervised and unsupervised learning, can be confused. More training sentences or sentence embeddings could help.

## Test results
```
Intents: 19, training sentences: 190, test sentences: 57
Basic (TF-IDF words) accuracy: 0.860
Improved (stemming + n-grams) accuracy: 0.895

Wrong predictions:
  'i want to learn about ml' expected ml, got roadmap
  'i want to know about dl' expected deep_learning, got help
  'which learning uses labeled examples' expected supervised, got unsupervised
  'which learning uses unlabeled data' expected unsupervised, got metrics
  'good training accuracy but poor test accuracy' expected overfitting, got metrics
  'how do i clean my dataset' expected preprocessing, got dataset
```
