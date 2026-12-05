import os
import re
import pandas as pd

SLANG_DICT = {
    "dgn": "dengan",
    "yg": "yang",
    "tdk": "tidak",
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "brp": "berapa",
    "utk": "untuk",
    "bgt": "banget",
    "bisa": "bisa",
    "bs": "bisa",
    "sdh": "sudah",
    "udh": "sudah",
    "blm": "belum",
    "dlm": "dalam",
    "dr": "dari",
    "kpd": "kepada",
    "hub": "hubungi",
    "rek": "rekening",
    "no": "nomor",
    "pin": "pin",
    "jt": "juta",
    "rb": "ribu",
    "plsa": "pulsa",
    "pls": "pulsa",
    "info": "informasi",
    "selamat": "selamat",
    "slmt": "selamat",
    "dpt": "dapat",
    "hadiah": "hadiah",
    "hdh": "hadiah",
    "trf": "transfer",
    "tf": "transfer",
    "wa": "whatsapp",
    "tgl": "tanggal",
    "skrg": "sekarang",
    "aja": "saja",
    "kl": "kalau",
    "klo": "kalau",
    "sy": "saya",
    "aku": "saya",
    "km": "kamu",
    "tp": "tapi",
    "krn": "karena",
    "jd": "jadi",
    "sm": "sama",
    "lg": "lagi",
    "jg": "juga",
    "mks": "terima kasih",
    "makasih": "terima kasih",
    "thx": "terima kasih",
    "tq": "terima kasih",
    "ok": "oke",
    "oke": "oke",
    "bkn": "bukan",
    "org": "orang",
    "byk": "banyak",
    "cm": "cuma",
    "cuman": "cuma",
    "gmn": "bagaimana",
    "knp": "kenapa",
    "dmn": "dimana",
    "bsk": "besok",
}


def load_slang_dictionary(lexicon_path="data/colloquial-indonesian-lexicon.csv"):
    slang_map = dict(SLANG_DICT)
    if os.path.exists(lexicon_path):
        df_lex = pd.read_csv(lexicon_path)
        if "slang" in df_lex.columns and "formal" in df_lex.columns:
            for s, f in zip(df_lex["slang"], df_lex["formal"]):
                if pd.notna(s) and pd.notna(f):
                    slang_map[str(s).strip().lower()] = str(f).strip().lower()
    return slang_map


ACTIVE_SLANG_MAP = load_slang_dictionary()


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " url ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [ACTIVE_SLANG_MAP.get(tok, tok) for tok in text.split()]
    return " ".join(tokens)


def load_and_prepare_data(csv_path="data/dataset_sms_spam_v1.csv"):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    text_candidates = ["teks", "text", "pesan", "sms", "message"]
    label_candidates = ["label", "kategori", "class", "target"]

    text_col = next((c for c in text_candidates if c in df.columns), df.columns[0])
    label_col = next((c for c in label_candidates if c in df.columns), df.columns[1])

    df = df[[text_col, label_col]].dropna().copy()
    df.columns = ["raw_text", "raw_label"]

    def normalize_label(val):
        s = str(val).strip().lower()
        if s in ["0", "ham", "normal"]:
            return 0
        return 1

    df["label"] = df["raw_label"].apply(normalize_label)
    df["clean_text"] = df["raw_text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    return df[["raw_text", "clean_text", "label"]]