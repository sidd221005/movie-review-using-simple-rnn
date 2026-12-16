# Movie Review Sentiment Analysis with Simple RNN

Streamlit app that classifies a movie review as positive or negative using a
pre-trained SimpleRNN model.

## Run locally

Install the packages listed in `requirements.txt`, then run:

```powershell
python -m streamlit run app.py
```

The app loads `rnn_model.h5` from this repository and uses the IMDB word index
provided by TensorFlow/Keras. The first run may need an internet connection to
download the word index.

The model architecture is defined in `app.py` and its saved weights are loaded
separately. This avoids deserializing newer Keras model configuration fields
that older TensorFlow installations do not recognize.
