from __future__ import annotations

import hashlib
import html
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# Каталог моделей приложения: загрузка бандлов разрешена только отсюда.
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass
class TrainingArtifacts:
    dataset_size: int
    threshold: int
    selected_model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    class_distribution: dict[int, int]
    class_distribution_named: dict[str, int]
    confusion_matrix: np.ndarray
    classification_report_text: str
    top_features: pd.DataFrame
    test_size: float
    train_size: int
    holdout_size: int


class HybridClassifier:
    """Гибридный бинарный классификатор текста.

    Правило выбора модели:
    - если размер датасета < threshold -> MultinomialNB
    - иначе -> LogisticRegression
    """

    def __init__(self, threshold: int = 20_000) -> None:
        self.threshold = int(threshold)
        self.vectorizer: TfidfVectorizer | None = None
        self.model: MultinomialNB | LogisticRegression | None = None
        self.model_name: str | None = None
        self.version = "3.1"
        self.label_mapping: dict[str, int] = {}
        self.inverse_label_mapping: dict[int, str] = {}

    @staticmethod
    def preprocess_text(text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = html.unescape(text)
        # ФИО маскируется ДО приведения к нижнему регистру, т.к. шаблоны опираются на заглавные буквы.
        # 1) полная форма: «Иванов Иван Иванович» (три слова с заглавной буквы подряд)
        text = re.sub(r"\b[А-ЯЁ][а-яё]+\s[А-ЯЁ][а-яё]+\s[А-ЯЁ][а-яё]+\b", " [FIO] ", text)
        # 2) фамилия и инициалы: «Иванов И.И.», «Иванов И. И.»
        text = re.sub(r"\b[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?\s+[А-ЯЁ]\.\s?[А-ЯЁ]\.", " [FIO] ", text)
        # 3) инициалы и фамилия: «И.И. Иванов», «И. И. Иванов»
        text = re.sub(r"(?<![А-Яа-яЁё])[А-ЯЁ]\.\s?[А-ЯЁ]\.\s?[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?\b", " [FIO] ", text)
        text = text.lower()
        text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", " [EMAIL] ", text)
        text = re.sub(r"(\+7|8)?[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}", " [PHONE] ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _normalize_labels(self, series: pd.Series) -> pd.Series:
        if pd.api.types.is_numeric_dtype(series):
            normalized = pd.to_numeric(series, errors="coerce")
            return normalized.astype("Int64")

        lowered = series.astype(str).str.strip().str.lower()

        common_map = {
            "ham": 0,
            "not spam": 0,
            "normal": 0,
            "обычное": 0,
            "обычный": 0,
            "не спам": 0,
            "spam": 1,
            "спам": 1,
        }

        mapped = lowered.map(common_map)
        if mapped.notna().all():
            self.label_mapping = {"ham": 0, "spam": 1}
            self.inverse_label_mapping = {0: "ham", 1: "spam"}
            return mapped.astype("Int64")

        unique_values = list(dict.fromkeys(lowered.tolist()))
        if len(unique_values) != 2:
            raise ValueError(
                "Поддерживается только бинарная классификация. В столбце label должно быть ровно 2 уникальных класса."
            )

        self.label_mapping = {unique_values[0]: 0, unique_values[1]: 1}
        self.inverse_label_mapping = {0: unique_values[0], 1: unique_values[1]}
        return lowered.map(self.label_mapping).astype("Int64")

    def load_dataset(self, filepath: str | Path) -> pd.DataFrame:
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Файл не найден: {path}")

        suffix = path.suffix.lower()
        sep = "\t" if suffix in {".tsv", ".txt"} else ","
        read_attempts: list[pd.DataFrame] = []

        encodings = ["utf-8-sig", "utf-8", "cp1251", "latin1"]
        for encoding in encodings:
            try:
                read_attempts.append(pd.read_csv(path, sep=sep, encoding=encoding))
                break
            except Exception:
                pass

        for encoding in encodings:
            try:
                read_attempts.append(pd.read_csv(path, sep=sep, header=None, names=["label", "text"], encoding=encoding))
                break
            except Exception:
                pass

        if not read_attempts:
            raise ValueError("Не удалось прочитать файл. Поддерживаются CSV/TSV-файлы.")

        selected_df = None
        for candidate in read_attempts:
            columns_lower = [str(c).strip().lower() for c in candidate.columns]
            if "label" in columns_lower and "text" in columns_lower:
                label_col = candidate.columns[columns_lower.index("label")]
                text_col = candidate.columns[columns_lower.index("text")]
                selected_df = candidate[[label_col, text_col]].rename(columns={label_col: "label", text_col: "text"})
                break
            if candidate.shape[1] >= 2:
                selected_df = candidate.iloc[:, :2].copy()
                selected_df.columns = ["label", "text"]
                break

        if selected_df is None:
            raise ValueError("Файл должен содержать минимум два столбца: label и text.")

        selected_df["text"] = selected_df["text"].fillna("").astype(str).map(self.preprocess_text)
        selected_df["label"] = self._normalize_labels(selected_df["label"])
        selected_df = selected_df.dropna(subset=["label"]).copy()
        selected_df["label"] = selected_df["label"].astype(int)
        selected_df = selected_df[selected_df["text"] != ""].reset_index(drop=True)

        if selected_df.empty:
            raise ValueError("После очистки в датасете не осталось валидных записей.")

        class_count = selected_df["label"].nunique()
        if class_count != 2:
            raise ValueError("Для обучения требуется ровно 2 класса в столбце label.")

        if not self.inverse_label_mapping:
            self.inverse_label_mapping = {0: "Class 0", 1: "Class 1"}

        return selected_df

    def _create_vectorizer(self) -> TfidfVectorizer:
        return TfidfVectorizer(
            max_features=5000,
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.97,
            sublinear_tf=True,
        )

    def fit(self, df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> TrainingArtifacts:
        if not {"label", "text"}.issubset(df.columns):
            raise ValueError("Для обучения нужны столбцы label и text.")

        if len(df) < 10:
            raise ValueError("Для стабильного обучения нужно минимум 10 записей.")

        if df["label"].value_counts().min() < 2:
            raise ValueError("В каждом классе должно быть минимум 2 записи.")

        stratify_target = df["label"] if df["label"].nunique() == 2 else None
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_target,
        )

        self.vectorizer = self._create_vectorizer()
        x_train = self.vectorizer.fit_transform(train_df["text"])
        x_test = self.vectorizer.transform(test_df["text"])
        y_train = train_df["label"].to_numpy()
        y_test = test_df["label"].to_numpy()

        if len(df) < self.threshold:
            self.model = MultinomialNB(alpha=0.1)
            self.model_name = "Multinomial Naive Bayes"
        else:
            self.model = LogisticRegression(
                solver="liblinear",
                C=0.7,
                max_iter=1000,
                random_state=random_state,
            )
            self.model_name = "Logistic Regression"

        self.model.fit(x_train, y_train)
        y_pred = self.model.predict(x_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1_score, _ = precision_recall_fscore_support(
            y_test,
            y_pred,
            average="macro",
            zero_division=0,
        )
        cm = confusion_matrix(y_test, y_pred)

        target_names = [
            self.inverse_label_mapping.get(0, "Class 0"),
            self.inverse_label_mapping.get(1, "Class 1"),
        ]
        report_text = classification_report(y_test, y_pred, target_names=target_names, zero_division=0)

        numeric_distribution = df["label"].value_counts().sort_index().to_dict()
        named_distribution = {
            self.inverse_label_mapping.get(int(label), str(label)): int(count)
            for label, count in numeric_distribution.items()
        }

        return TrainingArtifacts(
            dataset_size=len(df),
            threshold=self.threshold,
            selected_model_name=self.model_name,
            accuracy=float(accuracy),
            precision=float(precision),
            recall=float(recall),
            f1_score=float(f1_score),
            class_distribution=numeric_distribution,
            class_distribution_named=named_distribution,
            confusion_matrix=cm,
            classification_report_text=report_text,
            top_features=self.get_top_features(top_n=20),
            test_size=test_size,
            train_size=len(train_df),
            holdout_size=len(test_df),
        )

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        self._ensure_ready()
        prepared = [self.preprocess_text(text) for text in texts]
        x_new = self.vectorizer.transform(prepared)
        return self.model.predict(x_new)

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        self._ensure_ready()
        prepared = [self.preprocess_text(text) for text in texts]
        x_new = self.vectorizer.transform(prepared)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(x_new)
        predictions = self.model.predict(x_new)
        probs = np.zeros((len(predictions), 2))
        for idx, pred in enumerate(predictions):
            probs[idx, pred] = 1.0
        return probs

    def predict_label_name(self, text: str) -> tuple[str, float]:
        pred = int(self.predict([text])[0])
        proba = float(np.max(self.predict_proba([text])[0]))
        return self.inverse_label_mapping.get(pred, str(pred)), proba

    def predict_detailed(self, text: str) -> dict:
        """Прогноз с оценкой «знакомости» текста модели.

        coverage – доля слов письма, присутствующих в словаре обученной модели.
        Если письмо написано на языке, которого не было в обучающей выборке
        (например, русскоязычное при англоязычном датасете), coverage близок к 0,
        и решение модели нельзя считать надёжным.
        """
        self._ensure_ready()
        label, confidence = self.predict_label_name(text)
        prepared = self.preprocess_text(text)
        tokens = re.findall(r"(?u)\b\w\w+\b", prepared)
        vocab = self.vectorizer.vocabulary_
        known = sum(1 for t in tokens if t in vocab)
        coverage = known / len(tokens) if tokens else 0.0
        return {"label": label, "confidence": confidence, "coverage": coverage, "tokens": len(tokens)}

    def get_top_features(self, top_n: int = 20) -> pd.DataFrame:
        self._ensure_ready()
        feature_names = self.vectorizer.get_feature_names_out()

        if hasattr(self.model, "coef_"):
            weights = np.abs(self.model.coef_[0])
            top_idx = np.argsort(weights)[-top_n:][::-1]
            return pd.DataFrame(
                {
                    "rank": range(1, len(top_idx) + 1),
                    "feature": feature_names[top_idx],
                    "importance": weights[top_idx],
                }
            )

        spam_log_probs = self.model.feature_log_prob_[1]
        ham_log_probs = self.model.feature_log_prob_[0]
        importance_scores = spam_log_probs - ham_log_probs
        top_idx = np.argsort(importance_scores)[-top_n:][::-1]
        return pd.DataFrame(
            {
                "rank": range(1, len(top_idx) + 1),
                "feature": feature_names[top_idx],
                "importance": importance_scores[top_idx],
            }
        )

    def save_bundle(self, filepath: str | Path) -> None:
        self._ensure_ready()
        payload = {
            "threshold": self.threshold,
            "vectorizer": self.vectorizer,
            "model": self.model,
            "model_name": self.model_name,
            "version": self.version,
            "inverse_label_mapping": self.inverse_label_mapping,
            "label_mapping": self.label_mapping,
        }
        data = pickle.dumps(payload)
        path = Path(filepath)
        path.write_bytes(data)
        # контрольная сумма SHA-256 сохраняется рядом с бандлом модели
        path.with_suffix(".sha256").write_text(
            hashlib.sha256(data).hexdigest(), encoding="ascii")

    @classmethod
    def load_bundle(cls, filepath: str | Path) -> "HybridClassifier":
        path = Path(filepath).resolve()
        if MODELS_DIR.resolve() not in path.parents:
            raise PermissionError("Недопустимый каталог модели.")
        data = path.read_bytes()
        expected = path.with_suffix(".sha256").read_text(encoding="ascii").strip()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Файл модели изменён.")
        payload = pickle.loads(data)  # только после проверки целостности
        instance = cls(threshold=payload["threshold"])
        instance.vectorizer = payload["vectorizer"]
        instance.model = payload["model"]
        instance.model_name = payload["model_name"]
        instance.version = payload["version"]
        instance.inverse_label_mapping = payload.get("inverse_label_mapping", {0: "Class 0", 1: "Class 1"})
        instance.label_mapping = payload.get("label_mapping", {})
        return instance

    def _ensure_ready(self) -> None:
        if self.vectorizer is None or self.model is None:
            raise RuntimeError("Модель ещё не обучена. Сначала выполните обучение или загрузите bundle.")
