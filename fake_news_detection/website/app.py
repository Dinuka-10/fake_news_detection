from flask import Flask, render_template, request
import pickle
import re

app = Flask(__name__)

model = pickle.load(open("model/model.pickle", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    label_class = ""

    if request.method == "POST":
        message = request.form["message"]

        message = message.lower()
        message = re.sub(r'[^\w\s]', '', message)

        data = vectorizer.transform([message])
        prediction = model.predict(data)

        if prediction[0] == 1:
            result = "🚫 This news is classified as FAKE"
            label_class = "fake"
        else:
            result = "✅ This news is classified as REAL"
            label_class = "real"

    return render_template(
        "index.html",
        result=result,
        label_class=label_class
    )

if __name__ == "__main__":
    app.run(debug=True)
