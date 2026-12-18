import json
import os
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = "outputs"


def load_json(filename):
    with open(os.path.join(OUTPUT_DIR, filename), "r", encoding="utf-8") as f:
        return json.load(f)


def plot_dataset_distribution(eda):
    stats = eda["dataset_stats"]
    labels = ["Ham (Normal)", "Spam"]
    counts = [stats["ham_count"], stats["spam_count"]]
    colors = ["#2563EB", "#DC2626"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    bars = ax1.bar(labels, counts, color=colors, width=0.5)
    ax1.set_title("Jumlah Sampel per Kategori", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Jumlah Pesan SMS")
    ax1.set_ylim(0, max(counts) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, count in zip(bars, counts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 12,
            f"{count}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax2.pie(
        counts,
        labels=labels,
        autopct="%1.2f%%",
        startangle=90,
        colors=colors,
        textprops={"fontsize": 11, "fontweight": "bold"},
    )
    ax2.set_title("Proporsi Kelas Dataset (N = 1.137)", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "chart_distribusi_dataset.png"), dpi=300)
    plt.close()


def plot_top_keywords(eda):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for ax, key, title, color in [
        (ax1, "spam", "10 Kata Kunci Teratas - SMS Spam", "#DC2626"),
        (ax2, "ham", "10 Kata Kunci Teratas - SMS Ham", "#2563EB"),
    ]:
        items = eda["top_keywords"][key][:10][::-1]
        words = [x["word"] for x in items]
        counts = [x["count"] for x in items]

        bars = ax.barh(words, counts, color=color, alpha=0.85)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Frekuensi Kemunculan")
        ax.set_xlim(0, max(counts) * 1.18)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_width() + (max(counts) * 0.02),
                bar.get_y() + bar.get_height() / 2,
                str(count),
                va="center",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "chart_top_keywords.png"), dpi=300)
    plt.close()


def plot_model_comparison(baselines, indobert):
    all_models = baselines + [indobert]
    model_names = [
        m["model"]
        .replace(" (TF-IDF)", "\n(TF-IDF)")
        .replace("Support Vector Machine (SVM)", "SVM\n(TF-IDF)")
        .replace("Logistic Regression", "Logistic\nRegression")
        .replace("IndoBERT (Fine-Tuned)", "IndoBERT\n(Fine-Tuned)")
        for m in all_models
    ]

    metrics = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors = ["#1D4ED8", "#059669", "#D97706", "#7C3AED"]

    x = np.arange(len(model_names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        values = [m[metric] for m in all_models]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, values, width, label=label, color=color)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.12,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )

    ax.set_title("Perbandingan Performa Model pada Data Uji (228 Sampel)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Skor (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=10)
    ax.set_ylim(94, 102.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", ncol=4)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "chart_perbandingan_model.png"), dpi=300)
    plt.close()


def plot_confusion_matrix(indobert):
    cm = np.array(indobert["confusion_matrix"])
    labels = [["TN", "FP"], ["FN", "TP"]]
    classes = ["Ham (0)", "Spam (1)"]

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes, fontsize=11)
    ax.set_yticklabels(classes, fontsize=11)
    ax.set_xlabel("Label Prediksi", fontsize=11, fontweight="bold")
    ax.set_ylabel("Label Aktual", fontsize=11, fontweight="bold")
    ax.set_title("Confusion Matrix - IndoBERT (Fine-Tuned)", fontsize=12, fontweight="bold")

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(
                j,
                i,
                f"{labels[i][j]}\n{cm[i, j]}",
                ha="center",
                va="center",
                color=color,
                fontsize=14,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "chart_confusion_matrix_indobert.png"), dpi=300)
    plt.close()


def main():
    eda = load_json("eda_summary.json")
    baselines = load_json("baseline_metrics.json")
    indobert = load_json("indobert_metrics.json")

    plot_dataset_distribution(eda)
    plot_top_keywords(eda)
    plot_model_comparison(baselines, indobert)
    plot_confusion_matrix(indobert)
    print("Semua grafik berhasil disimpan di folder outputs/.")


if __name__ == "__main__":
    main()