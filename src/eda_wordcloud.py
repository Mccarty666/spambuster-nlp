import json
import os
from collections import Counter
import matplotlib.pyplot as plt
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from wordcloud import WordCloud
from src.preprocessing import load_and_prepare_data

EXTRA_STOPWORDS = {
    "url", "dan", "di", "ke", "dari", "yang", "ini", "itu", "untuk", "dengan",
    "pada", "adalah", "nya", "ya", "yg", "di", "ada", "akan", "atau", "juga",
    "sudah", "saya", "kamu", "anda", "kami", "kita", "bisa", "tidak", "jangan"
}


def get_stopwords():
    factory = StopWordRemoverFactory()
    return set(factory.get_stop_words()).union(EXTRA_STOPWORDS)


def generate_wordcloud_and_stats(csv_path="data/combined_sms_spam_ham.csv", output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    df = load_and_prepare_data(csv_path)
    stopwords = get_stopwords()

    dataset_stats = {
        "total_samples": int(len(df)),
        "ham_count": int((df["label"] == 0).sum()),
        "spam_count": int((df["label"] == 1).sum()),
        "ham_pct": round(float((df["label"] == 0).mean() * 100), 2),
        "spam_pct": round(float((df["label"] == 1).mean() * 100), 2),
    }

    top_keywords = {}

    for label_val, name, colormap in [(1, "spam", "Reds"), (0, "ham", "Blues")]:
        subset = df[df["label"] == label_val]["clean_text"]
        words = [
            w for text in subset for w in text.split()
            if w not in stopwords and len(w) > 2 and not w.isdigit()
        ]
        freq = Counter(words)
        top_keywords[name] = [{"word": w, "count": int(c)} for w, c in freq.most_common(15)]

        wc = WordCloud(
            width=1000,
            height=500,
            background_color="white",
            colormap=colormap,
            max_words=100,
            collocations=False,
        ).generate_from_frequencies(freq)

        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.savefig(os.path.join(output_dir, f"wordcloud_{name}.png"), dpi=200)
        plt.close()

    with open(os.path.join(output_dir, "eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset_stats": dataset_stats, "top_keywords": top_keywords}, f, indent=2, ensure_ascii=False)

    print("EDA selesai:", json.dumps(dataset_stats, indent=2))


if __name__ == "__main__":
    generate_wordcloud_and_stats()