from __future__ import annotations

import email
from email.header import decode_header, make_header
import imaplib
import queue
import random
import threading
from pathlib import Path
from tkinter import filedialog, messagebox
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

import matplotlib
try:
    matplotlib.use("TkAgg")
except ImportError:
    matplotlib.use("Agg")
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from core import HybridClassifier, TrainingArtifacts
from core.classifier import MODELS_DIR

APP_TITLE = "Hybrid ML Studio"
BASE_DIR = Path(__file__).resolve().parent
SAMPLE_FILE = BASE_DIR / "sample_data" / "demo_small.tsv"
LARGE_SAMPLE_FILE = BASE_DIR / "sample_data" / "demo_large.tsv"
MODEL_BUNDLE = BASE_DIR / "trained_model.pkl"
MODELS_DIR.mkdir(exist_ok=True)


# Параметры защиты почтового адаптера от ложных срабатываний
MAIL_SPAM_THRESHOLD = 0.50   # 0.50 = решение модели без дополнительного порога
MAIL_MIN_COVERAGE = 0.35     # минимальная доля слов письма, известных модели


def _extract_body(msg) -> str:
    """Текст письма: text/plain, а если его нет (HTML-рассылки) – text/html без тегов."""
    import html as _html, re as _re
    plain, html_part = "", ""
    parts = msg.walk() if msg.is_multipart() else [msg]
    for part in parts:
        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html") or part.get_filename():
            continue
        payload = part.get_payload(decode=True)
        if not payload:
            continue
        charset = part.get_content_charset() or "utf-8"
        try:
            text = payload.decode(charset, errors="ignore")
        except LookupError:
            text = payload.decode("utf-8", errors="ignore")
        if ctype == "text/plain" and not plain:
            plain = text
        elif ctype == "text/html" and not html_part:
            html_part = text
    if plain.strip():
        return plain
    text = _re.sub(r"(?is)<(script|style).*?</\1>", " ", html_part)
    text = _re.sub(r"(?s)<[^>]+>", " ", text)
    return _re.sub(r"\s+", " ", _html.unescape(text)).strip()


class HybridStudioApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1680x980")
        self.minsize(1380, 860)
        self.configure(bg="#09111f")
        self.resizable(True, True)
        self._try_set_icon()

        self.classifier = HybridClassifier()
        self.dataset: pd.DataFrame | None = None
        self.artifacts: TrainingArtifacts | None = None
        self.current_file: Path | None = None
        self.training_queue: queue.Queue = queue.Queue()
        self.nav_buttons: dict[str, tk.Button] = {}
        self.pages: dict[str, tk.Frame] = {}
        self.busy_buttons: list[tk.Button] = []
        self.is_training = False
        self.is_loading = False
        self.is_mail_checking = False

        self._init_state_vars()
        self._configure_style()
        self._build_shell()
        self._build_pages()
        self.show_page("dashboard")
        self._set_status("Выберите файл или демо-набор данных.")
        self._schedule_queue_polling()

    # ---------- State ----------
    def _init_state_vars(self) -> None:
        self.dataset_size_var = tk.StringVar(value="—")
        self.threshold_var = tk.StringVar(value="20 000")
        self.model_var = tk.StringVar(value="Не обучена")
        self.accuracy_var = tk.StringVar(value="—")
        self.precision_var = tk.StringVar(value="—")
        self.recall_var = tk.StringVar(value="—")
        self.f1_var = tk.StringVar(value="—")
        self.train_holdout_var = tk.StringVar(value="—")
        self.distribution_var = tk.StringVar(value="—")
        self.current_file_var = tk.StringVar(value="Файл не выбран")
        self.threshold_entry_var = tk.StringVar(value="20000")
        self.test_size_var = tk.StringVar(value="0.20")
        self.prediction_result_var = tk.StringVar(value="Прогноз ещё не выполнялся")
        self.header_badge_var = tk.StringVar(value="МОДЕЛЬ · ожидание")
        self.header_context_var = tk.StringVar(value="Выберите раздел и загрузите данные.")
        self.status_label_var = tk.StringVar(value="")
        self.status_file_var = tk.StringVar(value="Файл: —")
        self.status_model_var = tk.StringVar(value="Модель: —")
        self.status_runtime_var = tk.StringVar(value="Состояние: idle")
        self.imap_host_var = tk.StringVar(value="imap.yandex.ru")
        self.imap_user_var = tk.StringVar(value="")
        self.imap_password_var = tk.StringVar(value="")
        self.imap_spam_folder_var = tk.StringVar(value="Spam")
        self.mail_status_var = tk.StringVar(value="Проверка почты ещё не выполнялась")

    # ---------- UI skeleton ----------
    def _try_set_icon(self) -> None:
        icon_path = BASE_DIR / "assets" / "app_icon.png"
        if icon_path.exists():
            try:
                icon = tk.PhotoImage(file=str(icon_path))
                self.iconphoto(True, icon)
                self._icon_ref = icon
            except Exception:
                pass

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Treeview",
            background="#0e182b",
            foreground="#e8eefb",
            fieldbackground="#0e182b",
            rowheight=30,
            borderwidth=0,
            relief="flat",
            font=("Segoe UI", 10),
        )
        style.configure(
            "Treeview.Heading",
            background="#16253f",
            foreground="#f8fbff",
            relief="flat",
            padding=9,
            font=("Segoe UI Semibold", 10),
        )
        style.map(
            "Treeview",
            background=[("selected", "#244884")],
            foreground=[("selected", "#ffffff")],
        )
        style.configure(
            "TScrollbar",
            background="#16253f",
            troughcolor="#08101d",
            bordercolor="#08101d",
            arrowcolor="#dce8fb",
        )

    def _build_shell(self) -> None:
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.shell_pane = tk.PanedWindow(
            self,
            orient=tk.HORIZONTAL,
            sashwidth=10,
            sashrelief="flat",
            opaqueresize=True,
            showhandle=True,
            handlepad=2,
            handlesize=8,
            bg="#09111f",
            bd=0,
        )
        self.shell_pane.grid(row=0, column=0, sticky="nsew")

        self.sidebar = tk.Frame(self.shell_pane, bg="#0a1630", width=320)
        self.sidebar.pack_propagate(False)
        self.workspace = tk.Frame(self.shell_pane, bg="#09111f")

        self.shell_pane.add(self.sidebar, minsize=270)
        self.shell_pane.add(self.workspace, minsize=980)

        self.workspace.grid_rowconfigure(1, weight=1)
        self.workspace.grid_columnconfigure(0, weight=1)

        self._build_sidebar()
        self._build_header()
        self._build_status_bar()

        self.page_container = tk.Frame(self.workspace, bg="#09111f")
        self.page_container.grid(row=1, column=0, sticky="nsew", padx=(22, 24), pady=(0, 18))
        self.page_container.grid_rowconfigure(0, weight=1)
        self.page_container.grid_columnconfigure(0, weight=1)

    def _build_sidebar(self) -> None:
        brand = tk.Frame(self.sidebar, bg="#0a1630")
        brand.pack(fill="x", padx=20, pady=(22, 14))

        tk.Label(brand, text="Hybrid ML Studio", bg="#0a1630", fg="#f8fbff", font=("Segoe UI Semibold", 19)).pack(anchor="w")
        tk.Label(
            brand,
            text="Классификация текстовых обращений",
            bg="#0a1630",
            fg="#8ea8d7",
            justify="left",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(7, 0))

        pillar = tk.Frame(self.sidebar, bg="#102246", highlightthickness=1, highlightbackground="#1f3b72")
        pillar.pack(fill="x", padx=18, pady=(0, 16))
        tk.Label(pillar, text="Гибридная модель", bg="#102246", fg="#ffffff", font=("Segoe UI Semibold", 11)).pack(anchor="w", padx=14, pady=(14, 5))
        tk.Label(
            pillar,
            text="Автоматический выбор между MultinomialNB и Logistic Regression по размеру датасета.",
            bg="#102246",
            fg="#cfdbf5",
            font=("Segoe UI", 10),
            wraplength=255,
            justify="left",
        ).pack(anchor="w", padx=14, pady=(0, 14))

        nav_items = [
            ("dashboard", "Обзор"),
            ("data", "Данные и обучение"),
            ("evaluation", "Метрики"),
            ("prediction", "Предсказание"),
            ("mail", "Почта"),
            ("architecture", "Архитектура"),
        ]
        nav = tk.Frame(self.sidebar, bg="#0a1630")
        nav.pack(fill="x", padx=14, pady=(0, 12))

        for key, label in nav_items:
            btn = tk.Button(
                nav,
                text=label,
                command=lambda page=key: self.show_page(page),
                relief="flat",
                bd=0,
                bg="#0a1630",
                fg="#d8e4fb",
                activebackground="#2b56d8",
                activeforeground="#ffffff",
                font=("Segoe UI Semibold", 11),
                anchor="w",
                padx=18,
                pady=14,
                cursor="hand2",
            )
            btn.pack(fill="x", pady=4)
            self._add_hover(btn, "#122244", "#0a1630")
            self.nav_buttons[key] = btn

        logic = tk.Frame(self.sidebar, bg="#111f3c", highlightthickness=1, highlightbackground="#243e71", cursor="hand2")
        logic.pack(fill="x", padx=18, pady=(10, 12))
        logic_title = tk.Label(logic, text="Логика выбора модели", bg="#111f3c", fg="#ffffff", font=("Segoe UI Semibold", 11), cursor="hand2")
        logic_title.pack(anchor="w", padx=14, pady=(14, 6))
        logic_rules = tk.Label(
            logic,
            text="• dataset < threshold  →  MultinomialNB\n• dataset ≥ threshold  →  Logistic Regression",
            justify="left",
            bg="#111f3c",
            fg="#c9d7f3",
            font=("Segoe UI", 10),
            cursor="hand2",
        )
        logic_rules.pack(anchor="w", padx=14, pady=(0, 8))
        logic_badge = tk.Label(
            logic,
            textvariable=self.header_badge_var,
            bg="#193262",
            fg="#f8fbff",
            font=("Segoe UI Semibold", 9),
            padx=10,
            pady=5,
            cursor="hand2",
        )
        logic_badge.pack(anchor="w", padx=14, pady=(0, 14))
        for widget in (logic, logic_title, logic_rules, logic_badge):
            widget.bind("<Button-1>", lambda _e: self._open_logic_reference())

        runtime = tk.Frame(self.sidebar, bg="#0f1b33", highlightthickness=1, highlightbackground="#1c3158")
        runtime.pack(fill="both", expand=True, padx=18, pady=(6, 18))
        tk.Label(runtime, text="Операционный статус", bg="#0f1b33", fg="#ffffff", font=("Segoe UI Semibold", 11)).pack(anchor="w", padx=14, pady=(14, 6))
        tk.Label(runtime, textvariable=self.status_label_var, bg="#0f1b33", fg="#7dd3fc", justify="left", wraplength=250, font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(0, 10))
        ttk.Separator(runtime, orient="horizontal").pack(fill="x", padx=14, pady=(4, 10))
        for text in (
            "Текущий файл и выбранная модель отображаются в строке состояния.",
            "После обучения доступны метрики, прогноз и экспорт модели.",
        ):
            tk.Label(runtime, text=text, bg="#0f1b33", fg="#c8d7f4", justify="left", wraplength=250, font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=4)

    def _build_header(self) -> None:
        header = tk.Frame(self.workspace, bg="#09111f")
        header.grid(row=0, column=0, sticky="ew", padx=(22, 24), pady=(18, 14))
        header.grid_columnconfigure(0, weight=1)

        left = tk.Frame(header, bg="#09111f")
        left.grid(row=0, column=0, sticky="w")
        tk.Label(left, text="Панель управления гибридной моделью", bg="#09111f", fg="#f8fbff", font=("Segoe UI Semibold", 25)).pack(anchor="w")
        tk.Label(left, textvariable=self.header_context_var, bg="#09111f", fg="#8ea8d7", font=("Segoe UI", 11)).pack(anchor="w", pady=(6, 0))

        right = tk.Frame(header, bg="#09111f")
        right.grid(row=0, column=1, sticky="e")
        tk.Label(right, textvariable=self.header_badge_var, bg="#132b58", fg="#eef5ff", font=("Segoe UI Semibold", 10), padx=12, pady=8).grid(row=0, column=0)

    def _open_logic_reference(self) -> None:
        self.show_page("architecture")
        self.header_context_var.set("Порог выбора модели отображён на странице архитектуры.")
        self._set_status("Открыта страница с логикой выбора модели.")

    def _build_status_bar(self) -> None:
        bar = tk.Frame(self.workspace, bg="#07101d", height=34)
        bar.grid(row=2, column=0, sticky="ew")
        bar.grid_columnconfigure(2, weight=1)
        tk.Label(bar, textvariable=self.status_file_var, bg="#07101d", fg="#93a9cb", font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w", padx=(18, 14), pady=7)
        tk.Label(bar, textvariable=self.status_model_var, bg="#07101d", fg="#93a9cb", font=("Segoe UI", 9)).grid(row=0, column=1, sticky="w", padx=(0, 14), pady=7)
        tk.Label(bar, textvariable=self.status_runtime_var, bg="#07101d", fg="#7dd3fc", font=("Segoe UI Semibold", 9)).grid(row=0, column=2, sticky="e", padx=(0, 18), pady=7)

    def _build_pages(self) -> None:
        self._build_dashboard_page()
        self._build_data_page()
        self._build_evaluation_page()
        self._build_prediction_page()
        self._build_mail_page()
        self._build_architecture_page()

    def _make_page(self, key: str) -> tk.Frame:
        page = tk.Frame(self.page_container, bg="#09111f")
        page.grid(row=0, column=0, sticky="nsew")
        self.pages[key] = page
        return page

    def show_page(self, key: str) -> None:
        for page_key, frame in self.pages.items():
            if page_key == key:
                frame.tkraise()
        for btn_key, btn in self.nav_buttons.items():
            if btn_key == key:
                btn.configure(bg="#2b56d8", fg="#ffffff")
            else:
                btn.configure(bg="#0a1630", fg="#d8e4fb")

    def _make_paned(self, parent: tk.Widget, orient: str) -> tk.PanedWindow:
        pane = tk.PanedWindow(
            parent,
            orient=orient,
            sashwidth=9,
            opaqueresize=True,
            sashrelief="flat",
            showhandle=True,
            handlesize=8,
            handlepad=2,
            bg="#09111f",
            bd=0,
        )
        return pane

    def _card(self, parent: tk.Widget, title: str, subtitle: str | None = None, accent: str = "#2563eb") -> tk.Frame:
        frame = tk.Frame(parent, bg="#0f1a2f", highlightthickness=1, highlightbackground="#1d2d4a")
        top = tk.Frame(frame, bg=accent, height=3)
        top.pack(fill="x")
        head = tk.Frame(frame, bg="#0f1a2f")
        head.pack(fill="x", padx=16, pady=(14, 0))
        if title:
            tk.Label(head, text=title, bg="#0f1a2f", fg="#f8fbff", font=("Segoe UI Semibold", 12)).pack(anchor="w")
        if subtitle:
            tk.Label(head, text=subtitle, bg="#0f1a2f", fg="#8fa6c9", font=("Segoe UI", 10), wraplength=680, justify="left").pack(anchor="w", pady=(6, 10))
        return frame

    def _stat_card(self, parent: tk.Widget, title: str, variable: tk.StringVar, accent: str = "#2563eb") -> tk.Frame:
        frame = tk.Frame(parent, bg="#101d35", highlightthickness=1, highlightbackground="#223658")
        tk.Frame(frame, bg=accent, height=3).pack(fill="x")
        tk.Label(frame, text=title, bg="#101d35", fg="#95add4", font=("Segoe UI", 10)).pack(anchor="w", padx=16, pady=(14, 6))
        tk.Label(frame, textvariable=variable, bg="#101d35", fg="#ffffff", font=("Segoe UI Semibold", 20)).pack(anchor="w", padx=16, pady=(0, 16))
        return frame

    def _add_hover(self, button: tk.Button, hover_color: str, normal_color: str) -> None:
        button.bind("<Enter>", lambda _e: button.configure(bg=hover_color) if str(button.cget("bg")) != "#2b56d8" else None)
        button.bind("<Leave>", lambda _e: button.configure(bg=normal_color) if str(button.cget("bg")) != "#2b56d8" else None)

    def _accent_button(self, parent: tk.Widget, text: str, command) -> tk.Button:
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            relief="flat",
            bd=0,
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            padx=16,
            pady=10,
            cursor="hand2",
            font=("Segoe UI Semibold", 10),
        )
        self._add_hover(btn, "#1d4ed8", "#2563eb")
        return btn

    def _secondary_button(self, parent: tk.Widget, text: str, command) -> tk.Button:
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            relief="flat",
            bd=0,
            bg="#18294a",
            fg="#e2ebfb",
            activebackground="#23406e",
            activeforeground="#ffffff",
            padx=16,
            pady=10,
            cursor="hand2",
            font=("Segoe UI", 10),
        )
        self._add_hover(btn, "#23406e", "#18294a")
        return btn

    def _ghost_button(self, parent: tk.Widget, text: str, command) -> tk.Button:
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            relief="flat",
            bd=0,
            bg="#13213d",
            fg="#dce7fb",
            activebackground="#1d345e",
            activeforeground="#ffffff",
            padx=14,
            pady=10,
            cursor="hand2",
            font=("Segoe UI", 10),
            anchor="w",
        )
        self._add_hover(btn, "#1d345e", "#13213d")
        return btn

    def _register_busy_button(self, button: tk.Button) -> tk.Button:
        self.busy_buttons.append(button)
        return button

    def _set_text_widget(self, parent: tk.Widget, *, wrap: str = "word", height: int = 10, font=("Segoe UI", 10)) -> tuple[tk.Frame, tk.Text]:
        wrap_frame = tk.Frame(parent, bg="#0f1a2f")
        wrap_frame.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        wrap_frame.grid_rowconfigure(0, weight=1)
        wrap_frame.grid_columnconfigure(0, weight=1)
        text = tk.Text(
            wrap_frame,
            bg="#0a1324",
            fg="#e8eefb",
            insertbackground="#ffffff",
            relief="flat",
            wrap=wrap,
            height=height,
            font=font,
            padx=10,
            pady=10,
        )
        yscroll = ttk.Scrollbar(wrap_frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=yscroll.set)
        text.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        if wrap == "none":
            xscroll = ttk.Scrollbar(wrap_frame, orient="horizontal", command=text.xview)
            text.configure(xscrollcommand=xscroll.set)
            xscroll.grid(row=1, column=0, sticky="ew")
        return wrap_frame, text

    # ---------- Dashboard ----------
    def _build_dashboard_page(self) -> None:
        page = self._make_page("dashboard")
        page.grid_rowconfigure(2, weight=1)
        page.grid_columnconfigure(0, weight=1)

        hero = self._card(
            page,
            "Сводка",
            "Сводные показатели текущего состояния.",
            accent="#2b56d8",
        )
        hero.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        hero_inner = tk.Frame(hero, bg="#0f1a2f")
        hero_inner.pack(fill="x", padx=16, pady=(0, 16))
        for idx, message in enumerate(
            [
                "• Загрузите файл или демо-набор на вкладке «Данные и обучение».",
                "• После обучения на вкладке «Метрики» доступны отчёт и матрица ошибок.",
                "• На вкладке «Предсказание» доступен одиночный и пакетный прогноз.",
            ]
        ):
            tk.Label(hero_inner, text=message, bg="#0f1a2f", fg="#dce7fb", font=("Segoe UI", 10), justify="left").grid(row=0, column=idx, sticky="w", padx=(0, 20))

        stats_grid = tk.Frame(page, bg="#09111f")
        stats_grid.grid(row=1, column=0, sticky="ew", pady=(0, 14))
        for col in range(4):
            stats_grid.grid_columnconfigure(col, weight=1)
        self._stat_card(stats_grid, "Размер датасета", self.dataset_size_var, accent="#2563eb").grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self._stat_card(stats_grid, "Порог переключения", self.threshold_var, accent="#4f46e5").grid(row=0, column=1, sticky="ew", padx=6)
        self._stat_card(stats_grid, "Выбранная модель", self.model_var, accent="#0891b2").grid(row=0, column=2, sticky="ew", padx=6)
        self._stat_card(stats_grid, "Accuracy", self.accuracy_var, accent="#0ea5a3").grid(row=0, column=3, sticky="ew", padx=(6, 0))

        analytics = tk.Frame(page, bg="#09111f")
        analytics.grid(row=2, column=0, sticky="nsew")
        analytics.grid_rowconfigure(0, weight=1)
        analytics.grid_columnconfigure(0, weight=1)

        pane = self._make_paned(analytics, tk.HORIZONTAL)
        pane.grid(row=0, column=0, sticky="nsew")

        left = tk.Frame(pane, bg="#09111f")
        right = tk.Frame(pane, bg="#09111f")
        pane.add(left, minsize=540)
        pane.add(right, minsize=420)

        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)

        ops = self._card(left, "Операционный сценарий", "Последовательность работы с данными и моделью.", accent="#3b82f6")
        ops.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        ops_body = tk.Frame(ops, bg="#0f1a2f")
        ops_body.pack(fill="x", padx=16, pady=(0, 16))
        steps = [
            "01 — Загрузите CSV/TSV с колонками label и text.",
            "02 — Настройте threshold и долю тестовой выборки.",
            "03 — Запустите обучение и проверьте выбранный алгоритм.",
            "04 — Проанализируйте report, confusion matrix и top-features.",
            "05 — Выполните одиночный или пакетный прогноз и экспортируйте модель.",
        ]
        for item in steps:
            tk.Label(ops_body, text=item, bg="#0f1a2f", fg="#e5eefc", font=("Segoe UI", 10), justify="left").pack(anchor="w", pady=4)

        metrics = self._card(left, "Ключевые показатели обучения", "После обучения здесь появятся сводные метрики holdout-оценки.", accent="#0ea5a3")
        metrics.grid(row=1, column=0, sticky="nsew")
        metric_grid = tk.Frame(metrics, bg="#0f1a2f")
        metric_grid.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        for col in range(2):
            metric_grid.grid_columnconfigure(col, weight=1)
        info_pairs = [
            ("Precision", self.precision_var),
            ("Recall", self.recall_var),
            ("F1-score", self.f1_var),
            ("Train / holdout", self.train_holdout_var),
            ("Распределение классов", self.distribution_var),
        ]
        for idx, (title, var) in enumerate(info_pairs):
            card = tk.Frame(metric_grid, bg="#0a1324", highlightthickness=1, highlightbackground="#1c3158")
            row, col = divmod(idx, 2)
            colspan = 2 if idx == 4 else 1
            card.grid(row=row, column=col, columnspan=colspan, sticky="nsew", padx=6, pady=6)
            tk.Label(card, text=title, bg="#0a1324", fg="#90a8d3", font=("Segoe UI", 10)).pack(anchor="w", padx=14, pady=(12, 4))
            tk.Label(card, textvariable=var, bg="#0a1324", fg="#ffffff", font=("Segoe UI Semibold", 14), wraplength=420, justify="left").pack(anchor="w", padx=14, pady=(0, 12))

        readiness = self._card(right, "Функции", "Доступные действия после загрузки данных и обучения.", accent="#8b5cf6")
        readiness.pack(fill="x", pady=(0, 12))
        readiness_body = tk.Frame(readiness, bg="#0f1a2f")
        readiness_body.pack(fill="x", padx=16, pady=(0, 16))
        for bullet in (
            "• загрузка CSV/TSV с колонками label и text",
            "• настройка порога переключения и test size",
            "• просмотр метрик, важных признаков и прогнозов",
            "• экспорт обученной модели в файл",
        ):
            tk.Label(readiness_body, text=bullet, bg="#0f1a2f", fg="#dde8fb", font=("Segoe UI", 10), justify="left", wraplength=430).pack(anchor="w", pady=4)

        philosophy = self._card(right, "Структура", "Краткое описание разделов приложения.", accent="#f59e0b")
        philosophy.pack(fill="both", expand=True)
        philosophy_body = tk.Frame(philosophy, bg="#0f1a2f")
        philosophy_body.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        text = (
            "Основные разделы приложения: обзор, данные и обучение, метрики, предсказание и архитектура.\n\n"
            "Раздел «Данные и обучение» используется для загрузки набора данных, настройки порога и запуска обучения.\n\n"
            "Разделы «Метрики» и «Предсказание» предназначены для анализа результатов и практического применения модели."
        )
        tk.Label(philosophy_body, text=text, bg="#0f1a2f", fg="#dbe7fb", font=("Segoe UI", 10), justify="left", wraplength=430).pack(anchor="w", fill="both", expand=True)

    # ---------- Data & training ----------
    def _build_data_page(self) -> None:
        page = self._make_page("data")
        page.grid_rowconfigure(1, weight=1)
        page.grid_columnconfigure(0, weight=1)

        controls = self._card(
            page,
            "Данные, параметры и обучение",
            "Загрузка файла, настройка параметров и запуск обучения.",
            accent="#2563eb",
        )
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 14))

        actions = tk.Frame(controls, bg="#0f1a2f")
        actions.pack(fill="x", padx=16, pady=(0, 16))
        for col in range(10):
            actions.grid_columnconfigure(col, weight=0)
        actions.grid_columnconfigure(9, weight=1)

        tk.Label(actions, textvariable=self.current_file_var, bg="#0f1a2f", fg="#e5eefc", font=("Segoe UI", 10)).grid(row=0, column=0, columnspan=10, sticky="w", pady=(0, 12))
        self._register_busy_button(self._accent_button(actions, "Открыть файл", self.select_dataset)).grid(row=1, column=0, padx=(0, 10), sticky="w")
        self._register_busy_button(self._secondary_button(actions, "Открыть демо", self.load_demo_dataset)).grid(row=1, column=1, padx=(0, 10), sticky="w")
        self._register_busy_button(self._secondary_button(actions, "Большое демо", self.load_large_demo_dataset)).grid(row=1, column=2, padx=(0, 10), sticky="w")
        self._register_busy_button(self._secondary_button(actions, "Экспорт модели", self.export_model_bundle)).grid(row=1, column=3, padx=(0, 14), sticky="w")

        tk.Label(actions, text="Порог", bg="#0f1a2f", fg="#b9c9e6", font=("Segoe UI", 10)).grid(row=1, column=4, sticky="e")
        threshold_entry = tk.Entry(actions, textvariable=self.threshold_entry_var, width=10, bg="#0a1324", fg="#ffffff", insertbackground="#ffffff", relief="flat", font=("Segoe UI", 10))
        threshold_entry.grid(row=1, column=5, padx=(8, 12), sticky="w", ipady=6)

        tk.Label(actions, text="Test size", bg="#0f1a2f", fg="#b9c9e6", font=("Segoe UI", 10)).grid(row=1, column=6, sticky="e")
        test_entry = tk.Entry(actions, textvariable=self.test_size_var, width=8, bg="#0a1324", fg="#ffffff", insertbackground="#ffffff", relief="flat", font=("Segoe UI", 10))
        test_entry.grid(row=1, column=7, padx=(8, 12), sticky="w", ipady=6)

        self.train_button = self._register_busy_button(self._accent_button(actions, "Обучить модель", self.start_training))
        self.train_button.grid(row=1, column=8, sticky="e")

        workspace = tk.Frame(page, bg="#09111f")
        workspace.grid(row=1, column=0, sticky="nsew")
        workspace.grid_rowconfigure(0, weight=1)
        workspace.grid_columnconfigure(0, weight=1)

        pane = self._make_paned(workspace, tk.HORIZONTAL)
        pane.grid(row=0, column=0, sticky="nsew")

        preview_card = self._card(pane, "Предпросмотр датасета", "Первые строки подготовленного датасета.", accent="#0ea5a3")
        info_card = self._card(pane, "Журнал операций", "Служебные сообщения о загрузке данных и обучении.", accent="#8b5cf6")
        pane.add(preview_card, minsize=640)
        pane.add(info_card, minsize=360)

        preview_wrap = tk.Frame(preview_card, bg="#0f1a2f")
        preview_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        preview_wrap.grid_rowconfigure(0, weight=1)
        preview_wrap.grid_columnconfigure(0, weight=1)

        self.preview_tree = ttk.Treeview(preview_wrap, columns=("label", "text"), show="headings")
        self.preview_tree.heading("label", text="label")
        self.preview_tree.heading("text", text="text")
        self.preview_tree.column("label", width=120, anchor="center", stretch=True)
        self.preview_tree.column("text", width=980, anchor="w", stretch=True)
        preview_scroll = ttk.Scrollbar(preview_wrap, orient="vertical", command=self.preview_tree.yview)
        preview_xscroll = ttk.Scrollbar(preview_wrap, orient="horizontal", command=self.preview_tree.xview)
        self.preview_tree.configure(yscrollcommand=preview_scroll.set, xscrollcommand=preview_xscroll.set)
        self.preview_tree.grid(row=0, column=0, sticky="nsew")
        preview_scroll.grid(row=0, column=1, sticky="ns")
        preview_xscroll.grid(row=1, column=0, sticky="ew")

        _, self.training_log = self._set_text_widget(info_card, wrap="word", height=20, font=("Consolas", 10))
        self.training_log.insert("end", "[system] Приложение инициализировано.\n")
        self.training_log.configure(state="disabled")

    # ---------- Evaluation ----------
    def _build_evaluation_page(self) -> None:
        page = self._make_page("evaluation")
        page.grid_rowconfigure(0, weight=1)
        page.grid_columnconfigure(0, weight=1)

        pane = self._make_paned(page, tk.HORIZONTAL)
        pane.grid(row=0, column=0, sticky="nsew")

        left_zone = tk.Frame(pane, bg="#09111f")
        right_zone = tk.Frame(pane, bg="#09111f")
        pane.add(left_zone, minsize=700)
        pane.add(right_zone, minsize=360)

        left_zone.grid_rowconfigure(0, weight=1)
        left_zone.grid_columnconfigure(0, weight=1)
        vertical = self._make_paned(left_zone, tk.VERTICAL)
        vertical.grid(row=0, column=0, sticky="nsew")

        report_card = self._card(vertical, "Classification report", "Текстовый отчёт по качеству модели на контрольной выборке.", accent="#2563eb")
        matrix_card = self._card(vertical, "Confusion matrix", "Матрица ошибок для контрольной выборки.", accent="#0ea5a3")
        vertical.add(report_card, minsize=240)
        vertical.add(matrix_card, minsize=260)

        _, self.report_text = self._set_text_widget(report_card, wrap="none", height=12, font=("Consolas", 10))
        self.report_text.insert("end", "Здесь появится classification report после обучения модели.")
        self.report_text.configure(state="disabled")

        matrix_wrap = tk.Frame(matrix_card, bg="#0f1a2f")
        matrix_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        fig = Figure(figsize=(5.4, 3.8), dpi=100, facecolor="#ffffff")
        self.cm_ax = fig.add_subplot(111)
        self.cm_canvas = FigureCanvasTkAgg(fig, master=matrix_wrap)
        self.cm_canvas.get_tk_widget().pack(fill="both", expand=True)

        features_card = self._card(right_zone, "Топ признаков", "Наиболее значимые признаки текущей модели.", accent="#8b5cf6")
        features_card.pack(fill="both", expand=True)

        top_wrap = tk.Frame(features_card, bg="#0f1a2f")
        top_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        top_wrap.grid_rowconfigure(0, weight=1)
        top_wrap.grid_columnconfigure(0, weight=1)
        self.features_tree = ttk.Treeview(top_wrap, columns=("rank", "feature", "importance"), show="headings")
        for col, label, width in (("rank", "#", 60), ("feature", "Признак", 240), ("importance", "Важность", 120)):
            self.features_tree.heading(col, text=label)
            self.features_tree.column(col, width=width, anchor="center" if col != "feature" else "w", stretch=True)
        feature_scroll = ttk.Scrollbar(top_wrap, orient="vertical", command=self.features_tree.yview)
        self.features_tree.configure(yscrollcommand=feature_scroll.set)
        self.features_tree.grid(row=0, column=0, sticky="nsew")
        feature_scroll.grid(row=0, column=1, sticky="ns")

        btn_frame = tk.Frame(features_card, bg="#0f1a2f")
        btn_frame.pack(fill="x", padx=16, pady=(0, 12))
        self._secondary_button(
            btn_frame,
            "Извлечь вероятности P(c) и P(x_i|c)",
            self.extract_nb_probabilities,
        ).pack(side="left")

        self._draw_placeholder_confusion_matrix()

    # ---------- Prediction ----------
    def _build_prediction_page(self) -> None:
        page = self._make_page("prediction")
        page.grid_rowconfigure(0, weight=1)
        page.grid_columnconfigure(0, weight=1)

        pane = self._make_paned(page, tk.HORIZONTAL)
        pane.grid(row=0, column=0, sticky="nsew")

        left = tk.Frame(pane, bg="#09111f")
        right = tk.Frame(pane, bg="#09111f")
        pane.add(left, minsize=700)
        pane.add(right, minsize=380)

        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)
        left_vertical = self._make_paned(left, tk.VERTICAL)
        left_vertical.grid(row=0, column=0, sticky="nsew")

        input_card = self._card(left_vertical, "Одиночное предсказание", "Введите текст для получения прогноза.", accent="#2563eb")
        result_card = self._card(left_vertical, "Результат и пакетный режим", "Результат прогноза и запуск пакетной обработки.", accent="#0ea5a3")
        left_vertical.add(input_card, minsize=300)
        left_vertical.add(result_card, minsize=170)

        _, self.input_text = self._set_text_widget(input_card, wrap="word", height=12, font=("Segoe UI", 11))
        self.input_text.insert("1.0", "Введите здесь новое сообщение для классификации…")

        result_body = tk.Frame(result_card, bg="#0f1a2f")
        result_body.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        action_row = tk.Frame(result_body, bg="#0f1a2f")
        action_row.pack(fill="x", pady=(0, 12))
        self._accent_button(action_row, "Получить прогноз", self.predict_single_text).pack(side="left")
        self._secondary_button(action_row, "Очистить", lambda: self.input_text.delete("1.0", "end")).pack(side="left", padx=10)
        self._secondary_button(action_row, "Пакетный прогноз из файла", self.batch_predict_from_file).pack(side="left")

        tk.Label(result_body, textvariable=self.prediction_result_var, bg="#0f1a2f", fg="#ffffff", font=("Segoe UI Semibold", 15), justify="left", wraplength=740).pack(anchor="w", pady=(2, 8))
        tk.Label(
            result_body,
            text="Для пакетного прогноза можно выбрать CSV или TSV-файл. Результаты сохраняются в новый CSV-файл вместе с confidence score.",
            bg="#0f1a2f",
            fg="#98afd1",
            font=("Segoe UI", 10),
            wraplength=760,
            justify="left",
        ).pack(anchor="w")

        prob_card = self._card(right, "Вероятности классов", "Распределение вероятностей для текущего прогноза.", accent="#8b5cf6")
        prob_card.pack(fill="both", expand=True)
        prob_wrap = tk.Frame(prob_card, bg="#0f1a2f")
        prob_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        prob_fig = Figure(figsize=(5.0, 3.8), dpi=100, facecolor="#ffffff")
        self.prob_ax = prob_fig.add_subplot(111)
        self.prob_canvas = FigureCanvasTkAgg(prob_fig, master=prob_wrap)
        self.prob_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._draw_placeholder_probabilities()

    # ---------- Mail ----------
    def _build_mail_page(self) -> None:
        page = self._make_page("mail")
        page.grid_rowconfigure(1, weight=1)
        page.grid_columnconfigure(0, weight=1)

        controls = self._card(
            page,
            "Подключение к почте",
            "Проверка входящих писем реальной модели через протокол IMAP, без изменения кода почтового сервера.",
            accent="#2563eb",
        )
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 14))

        form = tk.Frame(controls, bg="#0f1a2f")
        form.pack(fill="x", padx=16, pady=(0, 16))
        for col in range(8):
            form.grid_columnconfigure(col, weight=0)
        form.grid_columnconfigure(7, weight=1)

        def _field(row, col, label, var, width=22, show=None):
            tk.Label(form, text=label, bg="#0f1a2f", fg="#b9c9e6", font=("Segoe UI", 10)).grid(row=row, column=col, sticky="e", padx=(0, 6))
            entry = tk.Entry(form, textvariable=var, width=width, show=show, bg="#0a1324", fg="#ffffff", insertbackground="#ffffff", relief="flat", font=("Segoe UI", 10))
            entry.grid(row=row, column=col + 1, padx=(0, 16), sticky="w", ipady=6)
            return entry

        _field(0, 0, "IMAP-сервер", self.imap_host_var, width=20)
        _field(0, 2, "Почта", self.imap_user_var, width=26)
        _field(0, 4, "Пароль приложения", self.imap_password_var, width=20, show="*")
        _field(0, 6, "Папка спама", self.imap_spam_folder_var, width=12)

        action_row = tk.Frame(controls, bg="#0f1a2f")
        action_row.pack(fill="x", padx=16, pady=(0, 16))
        self.mail_check_button = self._register_busy_button(
            self._accent_button(action_row, "Проверить почту", self.check_mail)
        )
        self.mail_check_button.pack(side="left")
        tk.Label(action_row, textvariable=self.mail_status_var, bg="#0f1a2f", fg="#8fa6c9", font=("Segoe UI", 10)).pack(side="left", padx=(16, 0))

        workspace = tk.Frame(page, bg="#09111f")
        workspace.grid(row=1, column=0, sticky="nsew")
        workspace.grid_rowconfigure(0, weight=1)
        workspace.grid_columnconfigure(0, weight=1)

        pane = self._make_paned(workspace, tk.HORIZONTAL)
        pane.grid(row=0, column=0, sticky="nsew")

        results_card = self._card(pane, "Результаты проверки", "Классификация писем текущей обученной моделью и маршрут доставки.", accent="#0ea5a3")
        log_card = self._card(pane, "Журнал подключения", "Служебные сообщения о подключении к почтовому серверу.", accent="#8b5cf6")
        pane.add(results_card, minsize=680)
        pane.add(log_card, minsize=340)

        results_wrap = tk.Frame(results_card, bg="#0f1a2f")
        results_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        results_wrap.grid_rowconfigure(0, weight=1)
        results_wrap.grid_columnconfigure(0, weight=1)

        self.mail_tree = ttk.Treeview(results_wrap, columns=("subject", "category", "confidence", "folder"), show="headings")
        for col, label, width in (("subject", "Тема письма", 420), ("category", "Категория", 100), ("confidence", "Уверенность", 110), ("folder", "Маршрут", 140)):
            self.mail_tree.heading(col, text=label)
            self.mail_tree.column(col, width=width, anchor="w" if col == "subject" else "center", stretch=True)
        mail_scroll = ttk.Scrollbar(results_wrap, orient="vertical", command=self.mail_tree.yview)
        self.mail_tree.configure(yscrollcommand=mail_scroll.set)
        self.mail_tree.grid(row=0, column=0, sticky="nsew")
        mail_scroll.grid(row=0, column=1, sticky="ns")

        _, self.mail_log = self._set_text_widget(log_card, wrap="word", height=20, font=("Consolas", 10))
        self.mail_log.insert("end", "[system] Страница почты готова к подключению.\n")
        self.mail_log.configure(state="disabled")

    def _mail_log_line(self, message: str) -> None:
        self.mail_log.configure(state="normal")
        self.mail_log.insert("end", message + "\n")
        self.mail_log.see("end")
        self.mail_log.configure(state="disabled")

    def check_mail(self) -> None:
        if self.artifacts is None:
            messagebox.showwarning("Модель не обучена", "Сначала обучите модель на вкладке «Данные и обучение» — почта будет классифицироваться этой моделью.")
            return
        if self.is_mail_checking:
            return

        host = self.imap_host_var.get().strip()
        user = self.imap_user_var.get().strip()
        password = self.imap_password_var.get()
        spam_folder = self.imap_spam_folder_var.get().strip() or "Spam"

        if not host or not user or not password:
            messagebox.showerror("Не заполнены поля", "Укажите IMAP-сервер, адрес почты и пароль приложения.")
            return

        self.is_mail_checking = True
        self.header_badge_var.set("ПОЧТА · проверка")
        self.header_context_var.set(f"Подключение к {host}…")
        self.mail_status_var.set("Подключение и проверка писем…")
        self._set_status(f"Проверка почты {user}.")
        self._set_busy_state(True, mode="mail")
        self._mail_log_line(f"[imap] Подключение к {host} под учётной записью {user}")

        worker = threading.Thread(
            target=self._mail_check_worker,
            args=(self.classifier, host, user, password, spam_folder),
            daemon=True,
        )
        worker.start()

    def _mail_check_worker(self, classifier: HybridClassifier, host: str, user: str, password: str, spam_folder: str) -> None:
        """Проверка входящих писем и перенос спама.

        Порядок действий гарантирует отсутствие потери писем:
        1) до обработки проверяется существование папки спама — если её нет,
           ни одно письмо не перемещается;
        2) письма адресуются по UID, который не меняется при удалении других писем;
        3) если сервер поддерживает команду MOVE (RFC 6851), перенос выполняется
           одной атомарной операцией;
        4) иначе выполняется COPY, и только при ответе сервера OK письму
           устанавливается признак \\Deleted; при ошибке копирования письмо
           остаётся во «Входящих»;
        5) удаляются (UID EXPUNGE) только успешно скопированные письма.
        Ошибка обработки одного письма не прерывает обработку остальных.
        """
        try:
            results = []
            log = []
            with imaplib.IMAP4_SSL(host) as server:
                server.login(user, password)
                caps = {c.upper() for c in server.capabilities}
                status, _ = server.status(f'"{spam_folder}"', "(MESSAGES)")
                if status != "OK":
                    raise RuntimeError(f"Папка «{spam_folder}» не найдена на сервере. Письма не перемещались.")
                server.select("INBOX")
                status, data = server.uid("SEARCH", None, "UNSEEN")
                if status != "OK":
                    raise RuntimeError("Сервер не вернул список непрочитанных писем.")
                uids = data[0].split()
                to_expunge = []

                for uid in uids:
                    uid_s = uid.decode()
                    try:
                        status, msg_data = server.uid("FETCH", uid_s, "(RFC822)")
                        if status != "OK" or not msg_data or msg_data[0] is None:
                            log.append(f"[warn] UID {uid_s}: не удалось получить письмо, пропущено")
                            continue
                        msg = email.message_from_bytes(msg_data[0][1])
                        subject = str(make_header(decode_header(msg.get("Subject", "") or "")))
                        body = _extract_body(msg)
                        info = classifier.predict_detailed(f"{subject} {body}")
                        label, confidence = info["label"], info["confidence"]
                        low_coverage = info["coverage"] < MAIL_MIN_COVERAGE
                        folder = "Inbox (на проверку)" if low_coverage else "Inbox"

                        if label == "spam" and not low_coverage:
                            if "MOVE" in caps:
                                st, _ = server.uid("MOVE", uid_s, f'"{spam_folder}"')
                                if st == "OK":
                                    folder = spam_folder
                                else:
                                    log.append(f"[error] UID {uid_s}: перенос не выполнен, письмо оставлено во «Входящих»")
                            else:
                                st, _ = server.uid("COPY", uid_s, f'"{spam_folder}"')
                                if st != "OK":
                                    log.append(f"[error] UID {uid_s}: копирование не выполнено, письмо оставлено во «Входящих»")
                                else:
                                    st, _ = server.uid("STORE", uid_s, "+FLAGS", "(\\Deleted)")
                                    if st == "OK":
                                        to_expunge.append(uid_s)
                                        folder = spam_folder
                                    else:
                                        log.append(f"[warn] UID {uid_s}: копия создана в папке спама, оригинал оставлен во «Входящих»")
                        results.append({"subject": subject or "(без темы)", "category": label, "confidence": confidence,
                                        "folder": folder, "low_coverage": low_coverage})
                    except Exception as exc:  # одно письмо не должно прерывать обработку остальных
                        log.append(f"[error] UID {uid_s}: {exc}; письмо оставлено во «Входящих»")

                if to_expunge and "UIDPLUS" in caps:
                    server.uid("EXPUNGE", ",".join(to_expunge))
                elif to_expunge:  # нет UIDPLUS
                    # общий EXPUNGE задел бы чужие письма
                    log.append("[warn] EXPUNGE пропущен")

            self.training_queue.put(("mail_success", (results, log)))
        except Exception as exc:
            self.training_queue.put(("mail_error", exc))

    def on_mail_check_complete(self, payload) -> None:
        results, extra_log = payload if isinstance(payload, tuple) else (payload, [])
        self.is_mail_checking = False
        self._set_busy_state(False)
        for item in self.mail_tree.get_children():
            self.mail_tree.delete(item)
        for r in results:
            self.mail_tree.insert("", "end", values=(r["subject"], r["category"], f"{r['confidence']:.2%}", r["folder"]))

        spam_count = sum(1 for r in results if r["category"] == "spam")
        ham_count = sum(1 for r in results if r["category"] == "ham")
        low_count = sum(1 for r in results if r.get("low_coverage"))
        summary = f"Обработано писем: {len(results)}; спам: {spam_count}; не спам: {ham_count}"
        self.header_badge_var.set("ПОЧТА · проверено")
        self.header_context_var.set("Проверка почты завершена.")
        self.mail_status_var.set(summary)
        self._mail_log_line("[ok] " + summary)
        if low_count:
            self._mail_log_line(f"[info] У {low_count} писем мало слов, знакомых модели: их решение менее надёжно.")
        for r in results:
            self._mail_log_line(f"  «{r['subject']}» -> {r['category']} ({r['confidence']:.2%}) -> {r['folder']}")
        for line in extra_log:
            self._mail_log_line(line)
        self._set_status(f"Проверка почты завершена: {len(results)} писем, {spam_count} помечено как спам.")

    def on_mail_check_error(self, error: Exception) -> None:
        self.is_mail_checking = False
        self._set_busy_state(False)
        self.header_badge_var.set("ПОЧТА · ошибка")
        self.header_context_var.set("Ошибка подключения к почте")
        self.mail_status_var.set("Проверка завершилась ошибкой.")
        self._mail_log_line(f"[error] {error}")
        messagebox.showerror("Ошибка проверки почты", str(error))
        self._set_status("Проверка почты не выполнена.")

    # ---------- Architecture ----------
    def _build_architecture_page(self) -> None:
        page = self._make_page("architecture")
        page.grid_rowconfigure(1, weight=1)
        page.grid_columnconfigure(0, weight=1)

        top = self._card(
            page,
            "Архитектура приложения",
            "Структура модулей и последовательность обработки данных.",
            accent="#2563eb",
        )
        top.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        top_body = tk.Frame(top, bg="#0f1a2f")
        top_body.pack(fill="x", padx=16, pady=(0, 16))
        for item in (
            "• app.py — окно приложения, навигация и обработчики команд",
            "• core/classifier.py — загрузка данных, векторизация, выбор модели и обучение",
            "• результаты обучения включают report, confusion matrix, top features и модель",
        ):
            tk.Label(top_body, text=item, bg="#0f1a2f", fg="#dbe7fb", font=("Segoe UI", 10), justify="left").pack(anchor="w", pady=3)

        body = tk.Frame(page, bg="#09111f")
        body.grid(row=1, column=0, sticky="nsew")
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)

        pane = self._make_paned(body, tk.HORIZONTAL)
        pane.grid(row=0, column=0, sticky="nsew")

        diagram_card = self._card(pane, "Схема модулей", "Схема отображается отдельным рисунком.", accent="#0ea5a3")
        doc_card = self._card(pane, "Описание компонентов", "Назначение основных модулей приложения.", accent="#8b5cf6")
        pane.add(diagram_card, minsize=700)
        pane.add(doc_card, minsize=420)

        canvas_wrap = tk.Frame(diagram_card, bg="#0f1a2f")
        canvas_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        canvas_wrap.grid_rowconfigure(0, weight=1)
        canvas_wrap.grid_columnconfigure(0, weight=1)
        self.arch_canvas = tk.Canvas(canvas_wrap, bg="#0a1324", highlightthickness=0)
        self.arch_canvas.grid(row=0, column=0, sticky="nsew")
        self.arch_canvas.bind("<Configure>", self._render_architecture_image)
        self.arch_image = None
        self.arch_image_tk = None
        image_path = BASE_DIR / "assets" / "architecture_diagram.png"
        if image_path.exists():
            self.arch_image = Image.open(image_path)
        self.after(140, lambda: self._render_architecture_image())

        doc_wrap = tk.Frame(doc_card, bg="#0f1a2f")
        doc_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        doc_wrap.grid_rowconfigure(0, weight=1)
        doc_wrap.grid_columnconfigure(0, weight=1)

        doc_canvas = tk.Canvas(doc_wrap, bg="#0f1a2f", highlightthickness=0)
        doc_scroll = ttk.Scrollbar(doc_wrap, orient="vertical", command=doc_canvas.yview)
        doc_canvas.configure(yscrollcommand=doc_scroll.set)
        doc_canvas.grid(row=0, column=0, sticky="nsew")
        doc_scroll.grid(row=0, column=1, sticky="ns")

        doc_body = tk.Frame(doc_canvas, bg="#0f1a2f")
        doc_window = doc_canvas.create_window((0, 0), window=doc_body, anchor="nw")
        doc_body.bind("<Configure>", lambda e: doc_canvas.configure(scrollregion=doc_canvas.bbox("all")))
        doc_canvas.bind("<Configure>", lambda e: doc_canvas.itemconfigure(doc_window, width=e.width))

        sections = [
            ("1. app.py", "Главное окно приложения, навигация по разделам, загрузка файла, запуск обучения и отображение результатов."),
            ("2. core/classifier.py", "Загрузка датасета, предобработка текста, TF-IDF-векторизация, автоматический выбор MultinomialNB или Logistic Regression и обучение модели."),
            ("3. Data flow", "Файл → подготовка текста → векторизация → выбор модели по threshold → обучение → метрики → прогноз."),
            ("4. Threading", "Загрузка датасета и обучение выполняются в фоновом потоке. Результаты возвращаются в интерфейс через очередь."),
            ("5. Artifacts", "После обучения доступны classification report, confusion matrix, таблица важных признаков, вероятности классов и файл trained_model.pkl."),
        ]

        for title, body_text in sections:
            block = tk.Frame(doc_body, bg="#0a1324", highlightthickness=1, highlightbackground="#1d3158")
            block.pack(fill="x", pady=6)
            title_label = tk.Label(block, text=title, bg="#0a1324", fg="#f8fbff", font=("Segoe UI Semibold", 10), justify="left")
            title_label.pack(anchor="w", padx=14, pady=(12, 5))
            body_label = tk.Label(block, text=body_text, bg="#0a1324", fg="#cdd9f4", font=("Segoe UI", 9), justify="left")
            body_label.pack(anchor="w", padx=14, pady=(0, 12), fill="x")
            block.bind("<Configure>", lambda e, lbl=body_label: lbl.configure(wraplength=max(220, e.width - 30)))

    def _render_architecture_image(self, _event=None) -> None:
        if not hasattr(self, "arch_canvas"):
            return
        canvas = self.arch_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 10)
        height = max(canvas.winfo_height(), 10)
        canvas.create_rectangle(0, 0, width, height, fill="#0a1324", outline="")
        if self.arch_image is None or width < 50 or height < 50:
            canvas.create_text(width / 2, height / 2, text="Схема недоступна", fill="#dbe7fb", font=("Segoe UI", 12))
            return
        img = self.arch_image.copy()
        target_w = max(120, width - 24)
        target_h = max(120, height - 24)
        ratio = min(target_w / img.width, target_h / img.height)
        ratio = max(0.2, ratio)
        resized = img.resize((max(1, int(img.width * ratio)), max(1, int(img.height * ratio))), Image.LANCZOS)
        self.arch_image_tk = ImageTk.PhotoImage(resized)
        canvas.create_image(width / 2, height / 2, image=self.arch_image_tk, anchor="center")

    # ---------- Actions ----------
    def _set_busy_state(self, busy: bool, mode: str = "training") -> None:
        self.is_training = busy and mode == "training"
        self.is_loading = busy and mode == "loading"
        state = tk.DISABLED if busy else tk.NORMAL
        for button in self.busy_buttons:
            try:
                button.configure(state=state)
            except Exception:
                pass
        if busy:
            state_text = {"loading": "loading", "mail": "mail-check"}.get(mode, "training")
        else:
            state_text = "idle"
        self.status_runtime_var.set(f"Состояние: {state_text}")

    def _log(self, message: str) -> None:
        self.training_log.configure(state="normal")
        self.training_log.insert("end", message + "\n")
        self.training_log.see("end")
        self.training_log.configure(state="disabled")

    def _set_status(self, message: str) -> None:
        self.status_label_var.set(message)

    def _update_runtime_badges(self) -> None:
        file_text = self.current_file.name if self.current_file else "—"
        model_text = self.classifier.model_name if self.classifier.model_name else "—"
        self.status_file_var.set(f"Файл: {file_text}")
        self.status_model_var.set(f"Модель: {model_text}")

    def select_dataset(self) -> None:
        if self.is_training or self.is_loading:
            return
        file_path = filedialog.askopenfilename(
            parent=self,
            title="Выберите датасет",
            filetypes=[("Tabular files", "*.csv *.tsv *.txt"), ("All files", "*.*")],
        )
        if not file_path:
            return
        self._begin_dataset_load(Path(file_path))

    def load_demo_dataset(self) -> None:
        self._begin_dataset_load(SAMPLE_FILE)

    def load_large_demo_dataset(self) -> None:
        if not LARGE_SAMPLE_FILE.exists():
            self._generate_large_demo_dataset(LARGE_SAMPLE_FILE)
        self._begin_dataset_load(LARGE_SAMPLE_FILE)

    def _generate_large_demo_dataset(self, path: Path, rows: int = 25_000) -> None:
        spam_messages = [
            "Click here to claim your free prize now",
            "Urgent! Your account requires verification",
            "You won a lottery, send your bank card details",
            "Limited offer, buy now and save big",
            "Your payment is overdue, settle immediately",
            "Exclusive promotion for selected users only",
            "Track your delayed package using this link",
        ]
        ham_messages = [
            "Please confirm the meeting agenda for tomorrow",
            "Thank you for the update on the project",
            "Can we move our call to Friday afternoon",
            "I sent the revised contract for review",
            "The client approved the final design concept",
            "Reminder to submit weekly status report",
            "Let us discuss the roadmap at standup",
        ]
        data = []
        for _ in range(rows):
            label = "spam" if random.random() < 0.2 else "ham"
            source = spam_messages if label == "spam" else ham_messages
            text = random.choice(source) + " " + "".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=random.randint(5, 14)))
            data.append((label, text))
        pd.DataFrame(data, columns=["label", "text"]).to_csv(path, sep="\t", index=False)
        self._log(f"[ok] Сгенерирован demo large dataset: {path.name} | rows={rows}")

    def _begin_dataset_load(self, path: Path) -> None:
        if self.is_training or self.is_loading:
            return
        try:
            threshold_value = int(self.threshold_entry_var.get())
        except ValueError:
            messagebox.showerror("Некорректный порог", "Порог должен быть целым числом.")
            return

        self.header_badge_var.set("ДАННЫЕ · загрузка")
        self.header_context_var.set(f"Загрузка файла: {path.name}")
        self.current_file_var.set(f"Загрузка: {path}")
        self._set_status(f"Загрузка файла: {path.name}.")
        self._log(f"[run] Загрузка датасета: {path}")
        self._set_busy_state(True, mode="loading")

        worker = threading.Thread(target=self._dataset_loader_worker, args=(path, threshold_value), daemon=True)
        worker.start()

    def _dataset_loader_worker(self, path: Path, threshold_value: int) -> None:
        try:
            classifier = HybridClassifier(threshold=threshold_value)
            df = classifier.load_dataset(path)
            self.training_queue.put(("dataset_loaded", (path, classifier, df)))
        except Exception as exc:
            self.training_queue.put(("dataset_error", exc))

    def _load_dataset(self, path: Path, classifier: HybridClassifier, df: pd.DataFrame) -> None:
        self.classifier = classifier
        self.dataset = df
        self.current_file = path
        self.current_file_var.set(str(path))
        self.dataset_size_var.set(f"{len(df):,}".replace(",", " "))
        self.threshold_var.set(f"{self.classifier.threshold:,}".replace(",", " "))
        self.model_var.set("Ожидает обучения")
        self.header_badge_var.set("ДАННЫЕ · загружены")
        self.header_context_var.set("Датасет загружен.")
        self._populate_preview(df)
        self._log(f"[ok] Загружен датасет: {path.name} | записей: {len(df)} | классов: {df['label'].nunique()}")
        self._set_status(f"Файл {path.name} загружен.")
        self._update_runtime_badges()
        self.show_page("data")

    def _populate_preview(self, df: pd.DataFrame) -> None:
        for item in self.preview_tree.get_children():
            self.preview_tree.delete(item)
        preview = df.head(50)
        for _, row in preview.iterrows():
            text = row["text"][:220] + ("…" if len(row["text"]) > 220 else "")
            self.preview_tree.insert("", "end", values=(row["label"], text))

    def start_training(self) -> None:
        if self.dataset is None:
            messagebox.showwarning("Нет данных", "Сначала загрузите датасет.")
            return
        if self.is_training:
            return
        try:
            threshold_value = int(self.threshold_entry_var.get())
            test_size = float(self.test_size_var.get())
            if not 0.05 <= test_size <= 0.45:
                raise ValueError
        except ValueError:
            messagebox.showerror("Некорректные параметры", "Порог должен быть целым числом, а test size — числом от 0.05 до 0.45.")
            return

        self.classifier.threshold = threshold_value
        self.threshold_var.set(f"{threshold_value:,}".replace(",", " "))
        self.header_badge_var.set("МОДЕЛЬ · обучение")
        self.header_context_var.set("Выполняется обучение.")
        self._set_status("Идёт обучение модели.")
        self._set_busy_state(True, mode="training")
        self._log(f"[run] Старт обучения | threshold={threshold_value} | test_size={test_size}")

        worker = threading.Thread(target=self._training_worker, args=(self.dataset.copy(), test_size), daemon=True)
        worker.start()

    def _training_worker(self, df: pd.DataFrame, test_size: float) -> None:
        try:
            artifacts = self.classifier.fit(df, test_size=test_size)
            self.training_queue.put(("success", artifacts))
        except Exception as exc:
            self.training_queue.put(("error", exc))

    def _schedule_queue_polling(self) -> None:
        self.after(200, self._poll_training_queue)

    def _poll_training_queue(self) -> None:
        try:
            while True:
                status, payload = self.training_queue.get_nowait()
                if status == "success":
                    self.on_training_complete(payload)
                elif status == "error":
                    self.on_training_error(payload)
                elif status == "dataset_loaded":
                    path, classifier, df = payload
                    self.on_dataset_load_complete(path, classifier, df)
                elif status == "dataset_error":
                    self.on_dataset_load_error(payload)
                elif status == "mail_success":
                    self.on_mail_check_complete(payload)
                elif status == "mail_error":
                    self.on_mail_check_error(payload)
        except queue.Empty:
            pass
        self._schedule_queue_polling()

    def on_dataset_load_complete(self, path: Path, classifier: HybridClassifier, df: pd.DataFrame) -> None:
        self._set_busy_state(False)
        self._load_dataset(path, classifier, df)

    def on_dataset_load_error(self, error: Exception) -> None:
        self._set_busy_state(False)
        self.header_badge_var.set("ДАННЫЕ · ошибка")
        self.header_context_var.set("Ошибка загрузки файла")
        messagebox.showerror("Ошибка загрузки", str(error))
        self._log(f"[error] Не удалось загрузить файл: {error}")
        self._set_status("Загрузка файла не выполнена.")

    def on_training_complete(self, artifacts: TrainingArtifacts) -> None:
        self._set_busy_state(False)
        self.artifacts = artifacts
        self.model_var.set(artifacts.selected_model_name)
        self.accuracy_var.set(f"{artifacts.accuracy:.2%}")
        self.precision_var.set(f"{artifacts.precision:.2%}")
        self.recall_var.set(f"{artifacts.recall:.2%}")
        self.f1_var.set(f"{artifacts.f1_score:.2%}")
        self.dataset_size_var.set(f"{artifacts.dataset_size:,}".replace(",", " "))
        self.train_holdout_var.set(f"{artifacts.train_size:,} / {artifacts.holdout_size:,}".replace(",", " "))
        distribution_text = ", ".join(f"{name}: {count}" for name, count in artifacts.class_distribution_named.items())
        self.distribution_var.set(distribution_text)
        self.header_badge_var.set("МОДЕЛЬ · готова")
        self.header_context_var.set("Обучение завершено.")
        self._log(f"[ok] Обучение завершено | model={artifacts.selected_model_name} | accuracy={artifacts.accuracy:.4f}")
        self._set_status(f"Обучение завершено. Выбрана модель: {artifacts.selected_model_name}.")
        self._update_report(artifacts.classification_report_text)
        self._update_confusion_matrix(artifacts.confusion_matrix)
        self._populate_features(artifacts.top_features)
        self._update_runtime_badges()
        self.show_page("evaluation")

    def on_training_error(self, error: Exception) -> None:
        self._set_busy_state(False)
        self.header_badge_var.set("МОДЕЛЬ · ошибка")
        self.header_context_var.set("Ошибка обучения. Проверьте параметры и содержимое датасета.")
        messagebox.showerror("Ошибка обучения", str(error))
        self._log(f"[error] Обучение завершилось с ошибкой: {error}")
        self._set_status("Обучение не удалось. Проверьте формат данных и параметры.")

    def _update_report(self, text: str) -> None:
        self.report_text.configure(state="normal")
        self.report_text.delete("1.0", "end")
        self.report_text.insert("end", text)
        self.report_text.configure(state="disabled")

    def _update_confusion_matrix(self, cm) -> None:
        self.cm_ax.clear()
        self.cm_ax.imshow(cm, interpolation="nearest")
        self.cm_ax.set_title("Confusion Matrix")
        self.cm_ax.set_xlabel("Предсказано")
        self.cm_ax.set_ylabel("Фактически")
        self.cm_ax.set_xticks([0, 1])
        self.cm_ax.set_yticks([0, 1])
        self.cm_ax.set_xticklabels(["0", "1"])
        self.cm_ax.set_yticklabels(["0", "1"])
        threshold = cm.max() / 2 if cm.max() else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                self.cm_ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color="white" if cm[i, j] > threshold else "black", fontsize=12, fontweight="bold")
        self.cm_canvas.draw_idle()

    def _draw_placeholder_confusion_matrix(self) -> None:
        self.cm_ax.clear()
        self.cm_ax.text(0.5, 0.5, "Матрица ошибок\nпоявится после обучения", ha="center", va="center", fontsize=14)
        self.cm_ax.set_axis_off()
        self.cm_canvas.draw_idle()

    def _populate_features(self, df: pd.DataFrame) -> None:
        for item in self.features_tree.get_children():
            self.features_tree.delete(item)
        for _, row in df.iterrows():
            self.features_tree.insert("", "end", values=(row["rank"], row["feature"], f"{row['importance']:.4f}"))

    def extract_nb_probabilities(self) -> None:
        """Выводит априорные вероятности и топ признаков с условными вероятностями (для Naive Bayes)."""
        try:
            self.classifier._ensure_ready()
        except Exception as exc:
            messagebox.showwarning("Модель не готова", str(exc))
            return

        model = self.classifier.model
        vectorizer = self.classifier.vectorizer

        if not hasattr(model, "feature_log_prob_"):
            messagebox.showinfo(
                "Не Naive Bayes",
                "Текущая модель — Logistic Regression.\n"
                "Вероятности P(x_i|c) в форме произведения доступны только у Multinomial Naive Bayes\n"
                "(обучайте на выборке меньше порога).",
            )
            return

        import numpy as np

        class_priors = np.exp(model.class_log_prior_)
        class_names = [self.classifier.inverse_label_mapping.get(i, str(i)) for i in range(len(class_priors))]
        feature_probs = np.exp(model.feature_log_prob_)
        feature_names = vectorizer.get_feature_names_out()

        lines = ["=== Априорные вероятности P(c) ==="]
        for name, p in zip(class_names, class_priors):
            lines.append(f"  {name}: {p:.6f}")

        lines.append("\n=== Топ-15 признаков по P(x_i | spam) ===")
        spam_idx = class_names.index("spam") if "spam" in class_names else 1
        spam_probs = feature_probs[spam_idx]
        top_idx = np.argsort(spam_probs)[-15:][::-1]

        lines.append(f"{'#':>3} {'Признак':<22} {'P(x|spam)':>12} {'P(x|ham)':>12}")
        for rank, idx in enumerate(top_idx, 1):
            name = feature_names[idx]
            p_spam = feature_probs[spam_idx, idx]
            p_ham = feature_probs[1 - spam_idx, idx]
            lines.append(f"{rank:3}. {name:<22} {p_spam:12.6f} {p_ham:12.6f}")

        text = "\n".join(lines)
        self._log("[info] Извлечены вероятности Naive Bayes")
        self._log(text)

        win = tk.Toplevel(self)
        win.title("Вероятности для формулы Naive Bayes")
        win.geometry("640x540")
        win.configure(bg="#0f1a2f")
        text_widget = tk.Text(win, bg="#0a1324", fg="#e8eefb", font=("Consolas", 10), wrap="none")
        text_widget.pack(fill="both", expand=True, padx=12, pady=12)
        text_widget.insert("1.0", text)
        text_widget.configure(state="disabled")
        tk.Button(
            win,
            text="Закрыть",
            command=win.destroy,
            bg="#2563eb",
            fg="white",
            relief="flat",
            font=("Segoe UI", 10),
            padx=16,
            pady=6,
        ).pack(pady=(0, 12))

    def predict_single_text(self) -> None:
        text = self.input_text.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Пустой текст", "Введите текст для получения прогноза.")
            return
        try:
            label_name, confidence = self.classifier.predict_label_name(text)
            probs = self.classifier.predict_proba([text])[0]
        except Exception as exc:
            messagebox.showerror("Ошибка прогноза", str(exc))
            return

        self.prediction_result_var.set(f"Результат: {label_name}  |  уверенность: {confidence:.2%}")
        self.header_badge_var.set("МОДЕЛЬ · прогноз")
        self.header_context_var.set("Предсказание выполнено.")
        self._update_probability_chart(probs)
        self._set_status("Одиночное предсказание успешно выполнено.")
        self.show_page("prediction")

    def _update_probability_chart(self, probs) -> None:
        self.prob_ax.clear()
        labels = [self.classifier.inverse_label_mapping.get(0, "Class 0"), self.classifier.inverse_label_mapping.get(1, "Class 1")]
        self.prob_ax.bar(labels, probs)
        self.prob_ax.set_ylim(0, 1)
        self.prob_ax.set_ylabel("Вероятность")
        self.prob_ax.set_title("Predict_proba")
        for idx, value in enumerate(probs):
            self.prob_ax.text(idx, min(value + 0.03, 0.98), f"{value:.2%}", ha="center", va="bottom", fontsize=11)
        self.prob_canvas.draw_idle()

    def _draw_placeholder_probabilities(self) -> None:
        self.prob_ax.clear()
        self.prob_ax.text(0.5, 0.5, "Вероятности\nпоявятся после прогноза", ha="center", va="center", fontsize=14)
        self.prob_ax.set_axis_off()
        self.prob_canvas.draw_idle()

    def batch_predict_from_file(self) -> None:
        try:
            self.classifier._ensure_ready()
        except Exception as exc:
            messagebox.showerror("Модель не готова", str(exc))
            return

        file_path = filedialog.askopenfilename(
            title="Выберите файл с текстами для пакетного прогноза",
            filetypes=[("Tabular files", "*.csv *.tsv *.txt"), ("All files", "*.*")],
        )
        if not file_path:
            return

        path = Path(file_path)
        sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
        try:
            try:
                df = pd.read_csv(path, sep=sep)
            except Exception:
                df = pd.read_csv(path, sep=sep, header=None, names=["text"])
            if "text" not in [str(c).lower() for c in df.columns]:
                first_col = df.columns[0]
                df = df.rename(columns={first_col: "text"})
            text_col = [c for c in df.columns if str(c).lower() == "text"][0]
            prepared_texts = df[text_col].fillna("").astype(str).tolist()
            preds = self.classifier.predict(prepared_texts)
            probs = self.classifier.predict_proba(prepared_texts)
            df["prediction"] = preds
            df["confidence"] = probs.max(axis=1)
        except Exception as exc:
            messagebox.showerror("Ошибка пакетного прогноза", str(exc))
            return

        save_path = filedialog.asksaveasfilename(
            title="Сохранить результаты",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
        )
        if not save_path:
            return
        df.to_csv(save_path, index=False)
        self._log(f"[ok] Пакетный прогноз сохранён: {save_path}")
        self._set_status("Пакетный прогноз успешно сохранён.")
        messagebox.showinfo("Готово", f"Результаты сохранены в:\n{save_path}")

    def export_model_bundle(self) -> None:
        try:
            self.classifier._ensure_ready()
        except Exception as exc:
            messagebox.showerror("Нет модели", str(exc))
            return
        save_path = filedialog.asksaveasfilename(
            title="Сохранить модель",
            initialdir=str(MODELS_DIR),
            initialfile=MODEL_BUNDLE.name,
            defaultextension=".pkl",
            filetypes=[("Pickle model", "*.pkl")],
        )
        if not save_path:
            return
        self.classifier.save_bundle(save_path)
        if MODELS_DIR.resolve() not in Path(save_path).resolve().parents:
            self._log("[warn] Модель сохранена вне каталога models: загрузить её обратно в приложение будет нельзя.")
        self._log(f"[ok] Модель экспортирована: {save_path}")
        self._set_status("Модель успешно сохранена в файл .pkl.")
        messagebox.showinfo("Экспорт завершён", f"Модель сохранена в:\n{save_path}")


def main() -> None:
    app = HybridStudioApp()
    app.mainloop()


if __name__ == "__main__":
    main()
