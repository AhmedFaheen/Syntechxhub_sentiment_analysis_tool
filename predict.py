from sentiment_analysis import clean_text, load_model

model, vectorizer = load_model()

print("Sentiment Analysis CLI")
print("Type 'exit' to quit\n")

while True:
    text = input("Enter text: ")

    if text.lower() == "exit":
        break

    text_clean = clean_text(text)
    vector = vectorizer.transform([text_clean])
    prediction = model.predict(vector)

    if prediction[0] == 1:
        print("Predicted Sentiment: Positive\n")
    else:
        print("Predicted Sentiment: Negative\n")
