"""
Disease Risk Analysis Dashboard
================================
UI: Tkinter + Matplotlib
ML: scikit-learn (Random Forest, Logistic Regression, Gradient Boosting)

Dataset: healthcare_dataset.csv  — must be in the same folder as this file.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import tkinter.simpledialog
import threading
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml_pipeline import DiseaseRiskML, load_dataset, DATASET_FILENAME
from dashboard import DashboardWindow

APP_DIR = os.path.dirname(os.path.abspath(__file__))


class App(tk.Tk):
    C = {
        "bg":      "#0F1117",
        "surface": "#1A1D27",
        "card":    "#222636",
        "accent":  "#6C63FF",
        "accent2": "#00D4AA",
        "accent3": "#FF6B6B",
        "text":    "#E8EAED",
        "muted":   "#8A8FA8",
        "border":  "#2E3247",
        "success": "#34D399",
        "warning": "#FCD34D",
    }

    def __init__(self):
        super().__init__()
        self.title("Disease Risk Analysis  ·  ML Dashboard")
        self.geometry("960x680")
        self.configure(bg=self.C["bg"])
        self.resizable(True, True)
        self.df  = None
        self.ml  = None
        self._build_ui()
        # Auto-load dataset if it's sitting next to app.py
        self.after(200, self._auto_load)

    # ── Auto-load ──────────────────────────────────────────────────────────
    def _auto_load(self):
        dataset_path = os.path.join(APP_DIR, DATASET_FILENAME)
        if os.path.exists(dataset_path):
            self._load_from_path(dataset_path, silent=True)
        else:
            self.status_var.set(
                f"⚠  Place '{DATASET_FILENAME}'\nin this folder to auto-load"
            )

    def _load_from_path(self, path, silent=False):
        try:
            import pandas as pd
            self.df = pd.read_csv(path)
            self.status_var.set(
                f"✅  {len(self.df):,} records loaded\n{os.path.basename(path)}"
            )
            self._refresh_stats()
            if not silent:
                messagebox.showinfo("Loaded", f"{len(self.df):,} records loaded.")
        except Exception as e:
            messagebox.showerror("Load Error", str(e))

    # ── UI ─────────────────────────────────────────────────────────────────
    def _build_ui(self):
        C = self.C
        # Header
        hdr = tk.Frame(self, bg=C["surface"], height=60)
        hdr.pack(fill="x"); hdr.pack_propagate(False)
        tk.Label(hdr, text="🧬  Disease Risk Analysis",
                 font=("Segoe UI", 16, "bold"),
                 bg=C["surface"], fg=C["text"]).pack(side="left", padx=20, pady=12)
        tk.Label(hdr, text="ML-Powered Dashboard",
                 font=("Segoe UI", 11),
                 bg=C["surface"], fg=C["muted"]).pack(side="left")

        body = tk.Frame(self, bg=C["bg"])
        body.pack(fill="both", expand=True)

        sidebar = tk.Frame(body, bg=C["surface"], width=270)
        sidebar.pack(side="left", fill="y"); sidebar.pack_propagate(False)
        self.content = tk.Frame(body, bg=C["bg"])
        self.content.pack(side="left", fill="both", expand=True)

        self._build_sidebar(sidebar)
        self._build_home()

    def _build_sidebar(self, p):
        C = self.C

        def section(text):
            tk.Label(p, text=text, font=("Segoe UI", 8, "bold"),
                     bg=C["surface"], fg=C["muted"]).pack(
                anchor="w", padx=18, pady=(20, 4))

        def btn(label, cmd, accent=False):
            bg = C["accent"] if accent else C["card"]
            b = tk.Button(p, text=label, command=cmd,
                          bg=bg, fg=C["text"],
                          activebackground=C["accent2"], activeforeground="#fff",
                          relief="flat", font=("Segoe UI", 10),
                          cursor="hand2", pady=8, padx=12, anchor="w", bd=0,
                          highlightbackground=C["border"], highlightthickness=1)
            b.pack(fill="x", padx=14, pady=3)
            return b

        def divider():
            tk.Frame(p, bg=C["border"], height=1).pack(fill="x", padx=14, pady=10)

        section("DATASET")
        btn("🔄  Reload Dataset", self._auto_load)

        divider()
        section("DASHBOARDS")
        btn("📊  Age-Group Analysis",  lambda: self._dash("age"))
        btn("⚥   Gender Analysis",     lambda: self._dash("gender"))
        btn("🏥  Condition Overview",  lambda: self._dash("condition"))
        btn("💰  Billing Analysis",    lambda: self._dash("billing"))

        divider()
        section("MACHINE LEARNING")
        btn("🤖  Train Models",        self._train,   accent=True)
        btn("📈  Model Performance",   lambda: self._dash("ml"))
        btn("🔮  Risk Predictor",      self._predictor)

        divider()
        btn("📄  Export Report",       self._export)

        self.status_var = tk.StringVar(value="Loading dataset…")
        tk.Label(p, textvariable=self.status_var,
                 font=("Segoe UI", 8), bg=C["surface"],
                 fg=C["muted"], wraplength=230, justify="left"
                 ).pack(side="bottom", padx=16, pady=14, anchor="w")

    def _build_home(self):
        C = self.C
        for w in self.content.winfo_children():
            w.destroy()
        f = tk.Frame(self.content, bg=C["bg"])
        f.pack(fill="both", expand=True, padx=36, pady=36)

        tk.Label(f, text="Disease Risk Analysis Dashboard",
                 font=("Segoe UI", 20, "bold"),
                 bg=C["bg"], fg=C["text"]).pack(anchor="w")
        tk.Label(f,
                 text=f"Dataset: {DATASET_FILENAME}  ·  loaded automatically from the app folder.",
                 font=("Segoe UI", 11), bg=C["bg"], fg=C["muted"]).pack(anchor="w", pady=(4, 28))

        # Stat cards
        self.stat_frame = tk.Frame(f, bg=C["bg"])
        self.stat_frame.pack(fill="x", pady=(0, 28))
        self._stat_card("Total Records", "—", C["accent"])
        self._stat_card("Conditions",    "—", C["accent2"])
        self._stat_card("Age Range",     "—", C["warning"])
        self._stat_card("ML Status",     "Not trained", C["muted"])

        # Steps
        tk.Label(f, text="QUICK START",
                 font=("Segoe UI", 8, "bold"),
                 bg=C["bg"], fg=C["muted"]).pack(anchor="w", pady=(0, 10))
        steps = [
            ("1", "Dataset loads automatically",
             f"Place {DATASET_FILENAME} in the app folder and relaunch"),
            ("2", "Explore the dashboards",
             "Age patterns, gender trends, condition overview, billing analysis"),
            ("3", "Train ML models",
             "Click 'Train Models' — finishes in seconds"),
            ("4", "Predict & export",
             "Use Risk Predictor, then export a full PNG report"),
        ]
        for num, title, desc in steps:
            row = tk.Frame(f, bg=C["card"],
                           highlightbackground=C["border"], highlightthickness=1)
            row.pack(fill="x", pady=3)
            tk.Label(row, text=num, font=("Segoe UI", 13, "bold"),
                     bg=C["accent"], fg="#fff", width=3, height=2).pack(side="left")
            inner = tk.Frame(row, bg=C["card"])
            inner.pack(side="left", padx=14, pady=8)
            tk.Label(inner, text=title, font=("Segoe UI", 10, "bold"),
                     bg=C["card"], fg=C["text"]).pack(anchor="w")
            tk.Label(inner, text=desc, font=("Segoe UI", 9),
                     bg=C["card"], fg=C["muted"]).pack(anchor="w")

    def _stat_card(self, label, value, color):
        C = self.C
        card = tk.Frame(self.stat_frame, bg=C["card"],
                        highlightbackground=C["border"], highlightthickness=1)
        card.pack(side="left", expand=True, fill="x", padx=5)
        tk.Frame(card, bg=color, height=3).pack(fill="x")
        tk.Label(card, text=label, font=("Segoe UI", 8),
                 bg=C["card"], fg=C["muted"]).pack(pady=(8, 2))
        val = tk.Label(card, text=value, font=("Segoe UI", 18, "bold"),
                       bg=C["card"], fg=color)
        val.pack(pady=(0, 10))
        card._val = val; card._color = color
        return card

    def _refresh_stats(self):
        if self.df is None or not hasattr(self, "stat_frame"):
            return
        C = self.C
        vals = [
            (f"{len(self.df):,}",       C["accent"]),
            (str(self.df["Medical Condition"].nunique()), C["accent2"]),
            (f"{self.df['Age'].min()}–{self.df['Age'].max()}", C["warning"]),
            ("✅ Trained" if (self.ml and self.ml.trained) else "Not trained",
             C["success"] if (self.ml and self.ml.trained) else C["muted"]),
        ]
        for card, (v, col) in zip(self.stat_frame.winfo_children(), vals):
            card._val.config(text=v, fg=col)

    # ── Dashboard helper ───────────────────────────────────────────────────
    def _need_data(self):
        if self.df is None:
            messagebox.showwarning("No Data",
                f"Place '{DATASET_FILENAME}' in the app folder and click Reload.")
            return False
        return True

    def _dash(self, mode):
        if mode == "ml":
            if not (self.ml and self.ml.trained):
                messagebox.showwarning("No Models", "Train models first.")
                return
            DashboardWindow(self, self.df, "ml", ml=self.ml)
        else:
            if not self._need_data(): return
            DashboardWindow(self, self.df, mode)

    # ── Training ───────────────────────────────────────────────────────────
    def _train(self):
        if not self._need_data(): return

        win = tk.Toplevel(self)
        win.title("Training…")
        win.geometry("380x180")
        win.configure(bg=self.C["bg"])
        win.resizable(False, False)

        tk.Label(win, text="Training ML Models",
                 font=("Segoe UI", 13, "bold"),
                 bg=self.C["bg"], fg=self.C["text"]).pack(pady=(24, 6))
        msg = tk.Label(win, text="Preprocessing features…",
                       font=("Segoe UI", 10),
                       bg=self.C["bg"], fg=self.C["muted"])
        msg.pack()
        bar = ttk.Progressbar(win, mode="indeterminate", length=300)
        bar.pack(pady=16); bar.start(10)

        def _run():
            try:
                self.ml = DiseaseRiskML(self.df)
                results = self.ml.train_all()
                self.after(0, lambda: [
                    bar.stop(), win.destroy(),
                    self._refresh_stats(),
                    self.status_var.set("✅  Models trained!"),
                    messagebox.showinfo(
                        "Training Complete",
                        "\n".join(f"{k}: {v:.4f}" for k, v in results.items())
                    ),
                ])
            except Exception as e:
                self.after(0, lambda: [
                    win.destroy(),
                    messagebox.showerror("Training Error", str(e))
                ])
        threading.Thread(target=_run, daemon=True).start()

    # ── Predictor ──────────────────────────────────────────────────────────
    def _predictor(self):
        if not (self.ml and self.ml.trained):
            messagebox.showwarning("No Models", "Train models first.")
            return
        from predictor import PredictorWindow
        PredictorWindow(self, self.ml)

    # ── Export ─────────────────────────────────────────────────────────────
    def _export(self):
        if not self._need_data(): return
        from tkinter import filedialog
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png")],
            initialfile="disease_risk_report")
        if not path: return
        try:
            from report_exporter import export_report
            export_report(self.df, self.ml, path)
            messagebox.showinfo("Exported", f"Report saved:\n{path}")
        except Exception as e:
            messagebox.showerror("Export Error", str(e))


if __name__ == "__main__":
    App().mainloop()
