# 📧 Email & SMS Spam Classifier | NLP, Machine Learning & Streamlit

An end-to-end **Natural Language Processing (NLP) and Machine Learning** project that classifies text messages as **Spam** or **Not Spam (Ham)** using NLTK, TF-IDF Vectorization, and a Multinomial Naive Bayes classifier.

The trained model is integrated into an interactive **Streamlit web application**, allowing users to enter any email or SMS message and receive an instant classification.

---

## 📌 Project Overview

Spam messages are a common problem in digital communication. Fraudulent lottery notifications, phishing links, fake offers, and urgent account warnings can mislead users and expose them to potential scams.

This project aims to automatically identify spam messages using Natural Language Processing and Machine Learning techniques.

The system processes raw message text, removes unnecessary words and characters, converts the cleaned text into numerical features using TF-IDF, and uses a Multinomial Naive Bayes classifier to predict whether a message is spam or legitimate.

**Key Objective:** Build an end-to-end NLP classification pipeline that can distinguish spam messages from legitimate messages and make predictions through a user-friendly web interface.

## ✨ Key Features

- **Text Preprocessing:** Uses NLTK for lowercasing, tokenization, stopword removal, punctuation removal, and Porter Stemming.
- **Feature Engineering:** Extracts the number of characters, words, and sentences from each message.
- **Exploratory Data Analysis (EDA):** Visualizes message distributions using pie charts, histograms, pair plots, correlation heatmaps, and word clouds.
- **TF-IDF Vectorization:** Converts preprocessed text into numerical features.
- **Model Comparison:** Experiments with more than 10 Machine Learning classification algorithms.
- **Naive Bayes Classification:** Uses Multinomial Naive Bayes for spam detection.
- **Model Persistence:** Saves the trained model and TF-IDF vectorizer using Pickle.
- **Interactive Web Application:** Provides real-time spam classification using Streamlit.

---

## 📊 Dataset Information

**Dataset:** `email_spam_dataset.csv`

The original dataset contains 320 message records with two columns:

| Column | Description |
|---|---|
| `email_text` | Original email or SMS message |
| `label` | Message classification (`spam` or `ham`) |

### Original Class Distribution

- **169 Spam Messages**
- **151 Ham Messages (Not Spam)**

### Data Cleaning

Duplicate records were removed during data cleaning.

After removing duplicates, the dataset contained:

- **10 unique messages**
- **5 Spam Messages**
- **5 Ham Messages**

The cleaned dataset is saved as `spams.csv`, which contains the original message information along with engineered features:

| Feature | Description |
|---|---|
| `num_characters` | Total number of characters in a message |
| `num_words` | Total number of words in a message |
| `num_sentences` | Total number of sentences in a message |
| `transformed_text` | Preprocessed and stemmed message text |

---

## 🔄 NLP Text Preprocessing Pipeline

Text preprocessing is an important step in NLP because raw messages often contain unnecessary characters, punctuation, and words that do not contribute meaningfully to classification.

The following preprocessing operations are performed using NLTK:

1. **Lowercasing:** Converts all text into lowercase.
2. **Tokenization:** Splits the message into individual words.
3. **Special Character Removal:** Removes unnecessary characters and symbols.
4. **Alphanumeric Filtering:** Retains alphanumeric tokens.
5. **Stopword Removal:** Removes commonly occurring words that provide limited classification value.
6. **Punctuation Removal:** Eliminates punctuation marks.
7. **Stemming:** Applies Porter Stemmer to reduce words to their root forms.

### Example

**Original Message:**

```text
Congratulations! You have won a free lottery.
Click here to claim now.
```

**After Preprocessing:**

```text
congratul free lotteri click claim
```

The cleaned text is then passed to the TF-IDF vectorizer for numerical feature extraction.

---

## 📊 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the characteristics and distribution of spam and legitimate messages.

The project includes:

- Spam vs. Ham distribution using pie charts.
- Message character count distribution.
- Word count and sentence count analysis.
- Pair plots to explore relationships between engineered features.
- Correlation heatmaps.
- Word clouds for Spam and Ham messages to visualize frequently occurring terms.

These visualizations help explore differences in message structure and vocabulary between the two classes.

---

## 🧠 Machine Learning Model

### TF-IDF Feature Extraction

The project uses `TfidfVectorizer` to convert preprocessed text into numerical feature vectors.

**Configuration:**

```python
TfidfVectorizer(max_features=3000)
```

TF-IDF (Term Frequency–Inverse Document Frequency) assigns numerical importance to words based on their frequency within a message and across the document collection.

### Model Comparison

Multiple Machine Learning algorithms were explored and compared during model development.

The following classifiers were considered:

| No. | Algorithm |
|---:|---|
| 1 | Gaussian Naive Bayes |
| 2 | Multinomial Naive Bayes |
| 3 | Bernoulli Naive Bayes |
| 4 | Support Vector Classifier (SVC) |
| 5 | K-Nearest Neighbors (KNN) |
| 6 | Decision Tree |
| 7 | Logistic Regression |
| 8 | Random Forest |
| 9 | AdaBoost |
| 10 | Bagging Classifier |
| 11 | Extra Trees Classifier |
| 12 | Gradient Boosting Classifier |

### Selected Model: Multinomial Naive Bayes

The final prediction pipeline uses Multinomial Naive Bayes with TF-IDF features.

| Component | Configuration |
|---|---|
| Feature Extraction | TF-IDF |
| Vectorizer | `TfidfVectorizer` |
| Maximum Features | 3000 |
| Classifier | `MultinomialNB` |
| Train/Test Split | 80:20 |
| Random State | 2 |
| Saved Vectorizer | `vectorizer.pkl` |
| Saved Model | `model.pkl` |

---

## ⚠️ Dataset Limitations

An important limitation of this project is the small number of unique messages remaining after duplicate removal.

Although the original dataset contains 320 records, removing duplicates leaves only **10 unique messages (5 Spam and 5 Ham)**.

Consequently:

- Only 8 unique messages are available for training.
- Only 2 unique messages are available for testing.
- The trained TF-IDF vocabulary contains only 48 words.
- Evaluation results cannot provide a reliable estimate of real-world performance.
- The model may struggle to classify messages containing words or patterns not represented in the training data.

**Important:** This project is primarily intended as a learning exercise to demonstrate the complete NLP and Machine Learning workflow, rather than as a production-ready spam detection system.

### Planned Dataset Improvement

A major improvement would be to retrain the model using a larger and more diverse dataset, such as the [UCI SMS Spam Collection Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), which contains 5,572 labeled messages.

Using a larger dataset would provide more meaningful evaluation results and improve the model's ability to generalize to unseen messages.

---

## 🖥️ Streamlit Web Application

The trained spam classification model is deployed using Streamlit.

The application provides a simple interface where users can:

1. Enter or paste an email/SMS message.
2. Submit the message for classification.
3. View the predicted result.
4. Identify whether the message is classified as Spam or Not Spam.

The application uses the same fitted TF-IDF vectorizer and trained Naive Bayes model generated during training.

This ensures that incoming messages follow the same feature extraction process used during model development.

---

## 📁 Project Structure

```text
email-sms-spam-classifier/
│
├── apps.py                         # Streamlit web application
│
├── sms-spam-detection.ipynb        # Data cleaning, EDA, NLP and model training
│
├── email_spam_dataset.csv          # Original dataset
│
├── spams.csv                       # Cleaned dataset with engineered features
│
├── vectorizer.pkl                  # Fitted TF-IDF vectorizer
│
├── model.pkl                       # Trained Multinomial Naive Bayes model
│
├── check_text.txt                  # Sample messages for testing
│
├── requirements.txt                # Project dependencies
│
└── README.md                       # Project documentation
```

---

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/email-sms-spam-classifier.git

cd email-sms-spam-classifier
```

### 2. Create a Conda Environment

Python 3.13 is used for this project.

```bash
conda create -n spam python=3.13 -y

conda activate spam
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run apps.py
```

Open the local URL displayed in your terminal:

```text
http://localhost:8501
```

Enter a message and click the prediction button to check whether it is classified as spam.

---

## 📦 Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| NLTK | Natural Language Processing and Text Preprocessing |
| Scikit-learn | TF-IDF and Machine Learning Models |
| Multinomial Naive Bayes | Spam Classification |
| Pandas | Data Manipulation and Cleaning |
| NumPy | Numerical Computation |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Data Visualization |
| WordCloud | Text Visualization |
| Streamlit | Interactive Web Application |
| Pickle | Saving and Loading ML Objects |

**Compatibility Note:** The model and TF-IDF vectorizer were saved using scikit-learn 1.6.1. Using the same version is recommended when loading the saved `.pkl` files.

---

## 🧪 Example Predictions

Try the following messages in the Streamlit application.

### Example 1: Spam Message

**Input:**

```text
Congratulations! Your number has been selected
to win a lottery of $1,000,000!
```

**Expected Classification:**

```text
Spam
```

### Example 2: Legitimate Message

**Input:**

```text
Hey, are we still meeting for coffee tomorrow
at 3 PM?
```

**Expected Classification:**

```text
Not Spam
```

Additional sample messages are available in `check_text.txt`.

*Note: These are illustrative examples, not guaranteed predictions from the current model.*

---

## 🔮 Future Improvements

The following improvements could make this project more accurate, reliable, and production-ready:

- **Larger Dataset:** Train the model using a more diverse dataset, such as the UCI SMS Spam Collection.
- **Better Model Evaluation:** Include Precision, Recall, F1-score, Confusion Matrix, and ROC-AUC.
- **TF-IDF Optimization:** Experiment with different `max_features`, n-grams, and vectorizer parameters.
- **Hyperparameter Tuning:** Optimize classifier parameters to improve classification performance.
- **Prediction Confidence:** Display prediction probabilities in the Streamlit application.
- **Model Comparison:** Perform a more detailed comparison of different classification algorithms using a reliable test dataset.
- **Cloud Deployment:** Deploy the application using Streamlit Community Cloud.
- **Real-World Testing:** Evaluate the model using unseen email and SMS messages.

---

## 🎯 Key Learning Outcomes

Through this project, I gained practical experience in:

- Understanding and implementing Natural Language Processing workflows.
- Cleaning and preprocessing raw textual data using NLTK.
- Performing exploratory data analysis and feature engineering.
- Applying TF-IDF for text feature extraction.
- Building and comparing multiple Machine Learning classification algorithms.
- Implementing Multinomial Naive Bayes for text classification.
- Saving and loading trained ML models and vectorizers.
- Integrating NLP models into interactive Streamlit applications.
- Understanding the importance of dataset quality, duplicate removal, and model generalization.

---

## 👨‍💻 Author

**Your Name**

- GitHub: (https://github.com/GautamChy)
- LinkedIn:(https://www.linkedin.com/in/gautam-chaudhary-9a5757242/)

---

## ⭐ Support

If you found this project interesting or useful, please consider giving this repository a **star ⭐** on GitHub.

Your support and feedback are always appreciated!

---

*Built with Python, NLTK, Scikit-learn, and Streamlit.*
