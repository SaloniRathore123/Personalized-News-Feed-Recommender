import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_data(path):
    try:
        df = pd.read_csv(path)
        required_cols = ['Post_ID', 'Platform', 'Hashtag', 'Content_Type', 'Likes']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing column identifier: {col}")
        return df
    except Exception as e:
        return None

def run_model_or_algorithm(df, history, diversity_weight):
    engagement_weight = 1.0 - diversity_weight
    if not history:
        df = df.copy()
        df['engagement_score'] = 0.0
        df['diversity_score'] = 1.0
        max_likes = df['Likes'].max() if df['Likes'].max() > 0 else 1
        df['utility'] = df['Likes'] / max_likes
        return df
    
    vectorizer = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b|#\w+')
    tfidf_matrix = vectorizer.fit_transform(df['Hashtag'].astype(str))
    
    user_profile_text = " ".join(history)
    user_vector = vectorizer.transform([user_profile_text])
    
    similarities = cosine_similarity(user_vector, tfidf_matrix).flatten()
    
    scored_posts = df.copy()
    scored_posts['engagement_score'] = similarities
    
    diversity_scores = []
    for _, row in scored_posts.iterrows():
        history_count = history.count(row['Hashtag'])
        div_score = 1.0 / (history_count + 1)
        diversity_scores.append(div_score)
        
    scored_posts['diversity_score'] = diversity_scores
    
    scored_posts['utility'] = (engagement_weight * scored_posts['engagement_score']) + \
                              (diversity_weight * scored_posts['diversity_score'])
    
    return scored_posts.sort_values(by='utility', ascending=False)

def generate_explanation(post, history, current_beta):
    if not history:
        return "✨ **AI Recommendation Step (Cold Start):** This post is pushed to your feed because you have no active interaction logs. It is serving top baseline trends based on global content popularity indices."
    
    history_count = history.count(post['Hashtag'])
    explanation = (
        f"**AI Agent Engineering Breakdown:**\n\n"
        f"**Evaluated Utility Score ($U$):** `{post['utility']:.4f}`\n"
        f"**Engagement Match Score:** `{post['engagement_score']:.4f}` *(Based on your preference profile link)*\n"
        f"**Diversity Index Penalty:** `{post['diversity_score']:.4f}` *(Calculated from tag discovery distribution limits)*\n\n"
        f"**Algorithmic Reason:** You have clicked on items tagged with **{post['Hashtag']}** "
        f"exactly `{history_count}` time(s) out of `{len(history)}` global interaction counts. "
        f"Under your slider weights (`{1.0 - current_beta:.2f}` Engagement vs `{current_beta:.2f}` Diversity), "
        f"this post yields an optimal math sequence priority ranking."
    )
    return explanation 