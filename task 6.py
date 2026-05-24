import pandas as pd
import numpy as np
import re
import string
import warnings
import os
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


REAL_HEADLINES = [
    "Scientists discover new species of deep-sea fish near Mariana Trench",
    "Government announces new budget plan to reduce healthcare costs",
    "Olympic committee confirms 2028 games will be held in Los Angeles",
    "Tech company reports 15% increase in quarterly earnings",
    "Climate summit reaches agreement on carbon emission reduction targets",
    "Researchers develop faster COVID-19 testing method",
    "Central bank raises interest rates by 0.25 percent",
    "New study links Mediterranean diet to lower heart disease risk",
    "Space agency successfully launches satellite for weather monitoring",
    "Electric vehicle sales surpass 10 million globally for the first time",
    "Scientists confirm ancient fossil is oldest known mammal ancestor",
    "World Health Organization updates guidelines on sugar intake",
    "International trade talks resume after six-month suspension",
    "University study reveals benefits of regular exercise on mental health",
    "New legislation aimed at reducing plastic waste passes parliament",
    "Astronomers detect water vapor in atmosphere of distant exoplanet",
    "Global literacy rate reaches record high according to UNESCO report",
    "Renewable energy now accounts for 30% of global electricity production",
    "Archaeological dig uncovers ancient Roman settlement in Britain",
    "Major airline announces expansion of international flight routes",
]

FAKE_HEADLINES = [
    "SHOCKING: Government secretly putting mind-control chips in vaccines!!!",
    "You won't believe what they found inside Area 51 — they're hiding aliens",
    "Doctors HATE him: local man cures cancer with lemon juice in 3 days",
    "BREAKING: Moon landing was filmed in a Hollywood studio, insider reveals",
    "Billionaires funding lizard people agenda exposed in leaked documents",
    "5G towers are definitely spreading the virus, scientists REFUSE to admit",
    "The deep state is stealing your money through this secret tax you don't know about",
    "MIRACLE CURE: Drinking bleach kills all diseases, suppressed by Big Pharma",
    "Famous celebrity revealed to be a robot programmed by globalists",
    "Earth is FLAT and NASA admits it in secret memo obtained exclusively",
    "Scientists paid millions to lie about climate change by oil companies",
    "Ancient pyramids built by time travelers, new evidence confirms",
    "Secret law allows government to read ALL your thoughts via WiFi",
    "Eating this common vegetable causes cancer — they're hiding the truth",
    "EXCLUSIVE: President signs secret deal to hand country over to China",
    "This banned technology can charge your phone with tap water instantly",
    "Microchips found inside popular brand of coffee beans spy on consumers",
    "Doctors confess vaccines contain autism-causing mercury on hidden camera",
    "Birds are not real — they are all surveillance drones says whistleblower",
    "Scientist who discovered cure for diabetes found dead in suspicious circumstances",
]


texts  = REAL_HEADLINES + FAKE_HEADLINES
labels = [0] * len(REAL_HEADLINES) + [1] * len(FAKE_HEADLINES)

df = pd.DataFrame({"text": texts, "label": labels})
df["label_name"] = df["label"].map({0: "REAL", 1: "FAKE"})
print(f"  Dataset created: {len(df)} samples  |  REAL={sum(df.label==0)}  FAKE={sum(df.label==1)}\n")


def preprocess(text: str) -> str:
    """Lowercase, remove punctuation/numbers/extra spaces."""
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(preprocess)
print("  Preprocessing done. Sample:")
print(df[["text", "clean_text"]].head(3).to_string(index=False))
print()



X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"],
    test_size=0.25, random_state=42, stratify=df["label"]
)
print(f"  Train: {len(X_train)} samples  |  Test: {len(X_test)} samples\n")



vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=5000,
    stop_words="english",
    sublinear_tf=True
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)
print(f"  TF-IDF matrix shape: {X_train_tfidf.shape}  (samples × features)\n")



models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
    "Naive Bayes":         MultinomialNB(alpha=0.1),
}

results = {}
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    preds = model.predict(X_test_tfidf)
    acc   = accuracy_score(y_test, preds)
    results[name] = {"model": model, "preds": preds, "accuracy": acc}
    print(f"  {name}  →  Accuracy: {acc:.2%}")
    print(classification_report(y_test, preds, target_names=["REAL", "FAKE"]))


fig = plt.figure(figsize=(16, 10), facecolor="#0d0d0d")
fig.suptitle("FAKE NEWS DETECTION — Model Evaluation Dashboard",
             fontsize=18, color="white", fontweight="bold", y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

palette = {"REAL": "#00e5a0", "FAKE": "#ff4c6a", "grid": "#1e1e1e",
           "accent": "#9b5de5", "text": "#cccccc", "bg": "#151515"}


ax1 = fig.add_subplot(gs[0, 0])
names = list(results.keys())
accs  = [results[n]["accuracy"] for n in names]
bars  = ax1.bar(names, accs, color=[palette["REAL"], palette["accent"]], width=0.4, zorder=3)
ax1.set_facecolor(palette["bg"])
ax1.set_ylim(0, 1.1)
ax1.set_title("Model Accuracy", color="white", fontsize=12)
ax1.set_ylabel("Accuracy", color=palette["text"])
ax1.tick_params(colors=palette["text"])
ax1.yaxis.grid(True, color=palette["grid"], zorder=0)
for bar, acc in zip(bars, accs):
    ax1.text(bar.get_x() + bar.get_width()/2, acc + 0.02,
             f"{acc:.1%}", ha="center", color="white", fontsize=11, fontweight="bold")


ax2 = fig.add_subplot(gs[0, 1])
counts = df["label_name"].value_counts()
ax2.pie(counts, labels=counts.index, autopct="%1.0f%%",
        colors=[palette["REAL"], palette["FAKE"]],
        textprops={"color": "white"}, startangle=90,
        wedgeprops={"edgecolor": "#0d0d0d", "linewidth": 2})
ax2.set_facecolor(palette["bg"])
ax2.set_title("Dataset Distribution", color="white", fontsize=12)


ax3 = fig.add_subplot(gs[0, 2])
lr_model = results["Logistic Regression"]["model"]
feature_names = vectorizer.get_feature_names_out()
top_n = 10
coefs = lr_model.coef_[0]
top_fake = np.argsort(coefs)[-top_n:]
top_real = np.argsort(coefs)[:top_n]

top_words  = list(feature_names[top_fake]) + list(feature_names[top_real])
top_scores = list(coefs[top_fake]) + list(coefs[top_real])
colors_bar = [palette["FAKE"]] * top_n + [palette["REAL"]] * top_n

ax3.barh(range(len(top_words)), top_scores,
         color=colors_bar, edgecolor="none")
ax3.set_yticks(range(len(top_words)))
ax3.set_yticklabels(top_words, fontsize=7, color=palette["text"])
ax3.set_facecolor(palette["bg"])
ax3.set_title("Top LR Features (FAKE↑  REAL↓)", color="white", fontsize=10)
ax3.axvline(0, color="white", linewidth=0.5)
ax3.tick_params(colors=palette["text"])
ax3.yaxis.grid(False)
ax3.xaxis.grid(True, color=palette["grid"])

for idx, (name, res) in enumerate(results.items()):
    ax = fig.add_subplot(gs[1, idx])
    cm = confusion_matrix(y_test, res["preds"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["REAL", "FAKE"])
    disp.plot(ax=ax, colorbar=False, cmap="RdPu")
    ax.set_facecolor(palette["bg"])
    ax.set_title(f"Confusion Matrix\n{name}", color="white", fontsize=10)
    ax.xaxis.label.set_color(palette["text"])
    ax.yaxis.label.set_color(palette["text"])
    ax.tick_params(colors=palette["text"])
    for text in ax.texts:
        text.set_color("white")

ax5 = fig.add_subplot(gs[1, 2])
ax5.axis("off")
ax5.set_facecolor(palette["bg"])
best_model = results["Logistic Regression"]["model"]
sample_texts = [
    "Scientists confirm new treatment reduces cancer risk",
    "SHOCKING: Government hiding cure for all diseases!!!",
    "Central bank adjusts interest rate by half percent",
    "5G towers are spreading the virus say experts",
]
sample_clean = [preprocess(t) for t in sample_texts]
sample_vec   = vectorizer.transform(sample_clean)
sample_preds = best_model.predict(sample_vec)
sample_proba = best_model.predict_proba(sample_vec)

table_data = [[t[:32]+"…", f"{'FAKE' if p==1 else 'REAL'}  {max(pr):.0%}"]
              for t, p, pr in zip(sample_texts, sample_preds, sample_proba)]
tbl = ax5.table(cellText=table_data, colLabels=["Headline (truncated)", "Prediction"],
                loc="center", cellLoc="left")
tbl.auto_set_font_size(False)
tbl.set_fontsize(7)
tbl.scale(1, 1.6)
for (r, c), cell in tbl.get_celld().items():
    cell.set_facecolor(palette["bg"] if r > 0 else palette["accent"])
    cell.set_text_props(color="white")
    cell.set_edgecolor("#333333")
ax5.set_title("Live Predictions", color="white", fontsize=11)

os.makedirs("/mnt/user-data/outputs", exist_ok=True)
plt.savefig("/mnt/user-data/outputs/fake_news_dashboard.png",
            dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print("\n  Dashboard saved → fake_news_dashboard.png")
plt.show()


def predict_news(headline: str) -> dict:
    """Predict whether a headline is REAL or FAKE."""
    clean   = preprocess(headline)
    vec     = vectorizer.transform([clean])
    label   = best_model.predict(vec)[0]
    proba   = best_model.predict_proba(vec)[0]
    return {
        "headline":   headline,
        "prediction": "FAKE " if label == 1 else "REAL ",
        "confidence": f"{max(proba):.1%}",
        "fake_prob":  f"{proba[1]:.1%}",
        "real_prob":  f"{proba[0]:.1%}",
    }

print("\n" + "═"*55)
print("    DEMO PREDICTIONS")
print("═"*55)
demo_headlines = [
    "NASA confirms water ice found near Mars south pole",
    "EXCLUSIVE: Vaccine contains secret tracking nanobots!!!",
    "Stock markets hit record high on strong jobs data",
    "Scientists HATE this one trick that cures all allergies",
]
for h in demo_headlines:
    r = predict_news(h)
    print(f"\n    {r['headline'][:60]}")
    print(f"     {r['prediction']}   (Confidence: {r['confidence']})"
          f"   [REAL: {r['real_prob']}  |  FAKE: {r['fake_prob']}]")