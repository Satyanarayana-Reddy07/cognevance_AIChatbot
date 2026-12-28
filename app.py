"""Flask web interface."""
from flask import Flask, jsonify, render_template, request
from chatbot import reply

app = Flask(__name__)

@app.get("/")
def home():
    return render_template("index.html")

@app.post("/chat")
def chat():
    body = request.get_json(silent=True) or {}
    return jsonify(reply=reply(str(body.get("message", ""))[:500]))

if __name__ == "__main__":
    app.run()
