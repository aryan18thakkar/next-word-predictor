import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model
model = load_model("lstm_model.h5")

# Load tokenizer
with open("tokenizer.pickle", "rb") as f:
    tokenizer = pickle.load(f)

# Load max sequence length
with open("max_len.pickle", "rb") as f:
    max_len = pickle.load(f)

st.set_page_config(page_title="Next Word Predictor", page_icon="✍️")

st.title("✍️ Next Word Predictor")
st.write("Enter a sentence and predict the next word.")

text = st.text_input("Input Text")

def predict_next_word(text):
    seq = tokenizer.texts_to_sequences([text])[0]

    padded = pad_sequences(
        [seq],
        maxlen=max_len - 1,
        padding="pre"
    )

    pred = model.predict(padded, verbose=0)

    predicted_index = np.argmax(pred)

    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word

    return "Not Found"

if st.button("Predict"):
    if text.strip():
        next_word = predict_next_word(text)
        st.success(f"Predicted Word: **{next_word}**")
    else:
        st.warning("Please enter some text.")