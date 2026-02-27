from flask import Flask, render_template, request
import pickle
import os

app = Flask(__name__)

# load saved model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    user_review = request.form["review"]

    # basic cleaning
    user_review = user_review.lower()

    # transform text
    transformed = vectorizer.transform([user_review])
    prediction = model.predict(transformed)

    if prediction[0] == 1:
        result = "Positive Review 😊"
    else:
        result = "Negative Review 😡"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)