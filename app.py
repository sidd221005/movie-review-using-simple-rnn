
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
import streamlit as st

#load the dataset
max_features = 10000
word_index = imdb.get_word_index()
reverse_word_index = {value:key for (key,value) in word_index.items()}#reverse the word index to get the word from the index

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(500,)),
    tf.keras.layers.Embedding(input_dim=max_features, output_dim=128, mask_zero=True),
    tf.keras.layers.SimpleRNN(128),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.load_weights("rnn_model.h5")

#helper functions
#function to decode the review from the word indices
def decode_review(text):
    return ' '.join([reverse_word_index.get(i-3, '?') for i in text])#subtract 3 from the index to get the original word index and replace unknown words with '?'

#function to preprocess the user input review
def preprocess_review(review):
    words = tf.keras.preprocessing.text.text_to_word_sequence(review)
    indices = [1]  # IMDB start token
    for word in words:
        word_id = word_index.get(word)
        if word_id is None or word_id + 3 >= max_features:
            indices.append(2)  # IMDB out-of-vocabulary token
        else:
            indices.append(word_id + 3)
    #pad the sequence to a fixed length of 500
    padded_indices = sequence.pad_sequences([indices], maxlen=500)
    return padded_indices


def predict_review(review):
    #preprocess the review
    processed_review = preprocess_review(review)
    #make the prediction
    prediction = model.predict(processed_review)
    #return the prediction
    sentiment = "Positive" if prediction[0][0] > 0.5 else "Negative"
    return prediction[0][0], sentiment



#streamlit app
st.title("Movie Review Sentiment Analysis")
#text area for user input
st.write("Enter a movie review to classify it as positive or negative:")
#user input for the review
user_review = st.text_area("Movie Review", height=200)

if st.button("Predict Sentiment"):
    prediction, sentiment = predict_review(user_review)
    st.write(f"Prediction: {prediction:.2%}")
    st.write(f"Sentiment: {sentiment}")
else:
    st.write("Please enter a movie review and click the 'Predict Sentiment' button to see the result.")

