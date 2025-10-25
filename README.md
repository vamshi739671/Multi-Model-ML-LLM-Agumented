# Multi-Model Customer Sentiment Analysis
A hybrid sentiment analysis system combining traditional ML (SVM) with LLM augmentation for improved customer feedback analysis.

## Technologies Used

*   Python
*   Pandas
*   Torch
*   Scikit-learn
*   Transformers 


# Overview

**This project implements a dual-model approach to sentiment analysis:**

Traditional ML using SVM with TF-IDF vectorization
LLM augmentation using BERTweet for advanced sentiment understanding
Combines both models' strengths for robust sentiment prediction
Requirements
Dataset

**The system expects a CSV file (twcs.csv) with the following columns:**

**text**: Customer statement text
response_tweet_id: Response ID
in_response_to_tweet_id: Original tweet ID
Features
Data Processing

Robust CSV loading with encoding handling
Text cleaning and normalization
Synthetic sentiment labeling for demonstration
Traditional ML Pipeline

TF-IDF vectorization (max 5000 features)
SVM classifier with linear kernel
Standard train/test split (80/20)
LLM Integration


## Project Structure

```
ML+LLM Agumaented sentiment/
├── data/
│   ├── twcs.csv       # Historical  data
│   └── sample.csv     # for sentiment analysis
├── Customer Statement Analysis ML + LLM Augmented Statement .py        # Main script for data loading, preprocessing, model training, and evaluation
├── README.md              # This file
└── LICENSE                # License information
```

Uses finiteautomata/bertweet-base-sentiment-analysis
Handles GPU/CPU detection
Graceful fallback to SVM if LLM unavailable
Combined Prediction Strategy

Prefers LLM predictions for strong sentiments
Falls back to SVM for neutral or uncertain cases
Provides combined accuracy metrics
Usage
# Install dependencies:
 dataset as twcs.csv in the project directory
Run the notebook

**License**

This project is licensed under the MIT License - see the `LICENSE` file for details.


**Notes:**
The synthetic sentiment labeling is for demonstration only
Consider using actual labeled data for production use
LLM requires sufficient RAM and optional GPU support
Model weights are downloaded on first run
