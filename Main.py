import os
import io
import tkinter as tk
import customtkinter as ctk
from tkinter import filedialog, messagebox, colorchooser
import re
import urllib.request
import zipfile
import tempfile

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib import colors as mcolors

# ML imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, silhouette_score, classification_report
)

# Database imports (optional - will check at runtime)
try:
    from sqlalchemy import create_engine
    HAS_SQLALCHEMY = True
except ImportError:
    HAS_SQLALCHEMY = False

try:
    import sqlite3
    HAS_SQLITE = True
except ImportError:
    HAS_SQLITE = False

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    HAS_KAGGLE = True
except ImportError:
    HAS_KAGGLE = False

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class DataApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Statify - Data Analysis")
        self.geometry("1200x750")
        self.minsize(1000, 650)

        self.df: pd.DataFrame | None = None
        self.plot_type = tk.StringVar(value="Bar")
        # Visualization customization state
        self.color_primary = tk.StringVar(value="#3b82f6")
        self.color_secondary = tk.StringVar(value="#10b981")
        self.show_grid = tk.BooleanVar(value=True)
        self.title_text = tk.StringVar(value="")
        self.xlabel_text = tk.StringVar(value="")
        self.ylabel_text = tk.StringVar(value="")
        self.marker_style = tk.StringVar(value="o")
        self.line_style = tk.StringVar(value="-")
        # Feature engineering
        self.categorical_cols: list[str] = []
        self.categorical_hint = tk.StringVar(value="Detected: (none)")
        self.categorical_info: list[tuple[str, int]] = []  # (col, unique_count)
        self.high_card_threshold = 30
        # Chart-specific options
        self.aggregation_mode = tk.StringVar(value="Mean")   # for Bar/Line
        self.hist_bins = tk.IntVar(value=20)                 # for Histogram
        self.scatter_size = tk.IntVar(value=30)              # for Scatter
        self.pie_max_categories = tk.IntVar(value=10)        # for Pie
        self.pie_colors: dict[str, str] = {}                 # label -> hex color
        self.box_orientation = tk.StringVar(value="Vertical") # for Boxplot
        # Data quality / cleaning
        self.remove_outliers = tk.BooleanVar(value=False)
        # Sampling
        self.sample_mode = tk.StringVar(value="All rows")
        # Zoom level for table
        self.table_zoom_level = 0  # -5 to 5 range
        self.base_row_height = 26
        # ML state
        self.ml_model = None
        self.ml_model_type = tk.StringVar(value="Auto-detect")
        self.ml_target_col = tk.StringVar(value="")
        self.ml_test_size = tk.DoubleVar(value=0.2)
        self.ml_results = {}

        self._create_menu()
        self._create_layout()
        self._apply_theme("dark")
        self._update_controls_state(disabled=True)

    def _create_menu(self):
        menubar = tk.Menu(self)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open CSV...", command=self.open_csv)
        file_menu.add_command(label="Open Excel...", command=self.open_excel)
        file_menu.add_separator()
        file_menu.add_command(label="Import from SQL Database...", command=self.import_from_sql)
        file_menu.add_command(label="Import from Kaggle URL...", command=self.import_from_kaggle)
        file_menu.add_separator()
        file_menu.add_command(label="Export Stats CSV...", command=self.export_stats)
        file_menu.add_command(label="Export Plot PNG...", command=self.export_plot)
        file_menu.add_command(label="Export Full Report...", command=self.export_report)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.quit)
        menubar.add_cascade(label="File", menu=file_menu)

        view_menu = tk.Menu(menubar, tearoff=0)
        view_menu.add_command(label="Light Mode", command=lambda: self._apply_theme("light"))
        view_menu.add_command(label="Dark Mode", command=lambda: self._apply_theme("dark"))
        menubar.add_cascade(label="View", menu=view_menu)

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="About", command=lambda: messagebox.showinfo("About", "CustomTkinter version"))
        menubar.add_cascade(label="Help", menu=help_menu)

        self.config(menu=menubar)

    def _create_layout(self):
        top_bar = ctk.CTkFrame(self, corner_radius=0)
        top_bar.pack(fill="x")
        ctk.CTkButton(top_bar, text="Open CSV", command=self.open_csv).pack(side="left", padx=6, pady=6)
        ctk.CTkButton(top_bar, text="Open Excel", command=self.open_excel).pack(side="left", padx=6, pady=6)
        ctk.CTkButton(top_bar, text="Export Stats", command=self.export_stats).pack(side="left", padx=6, pady=6)
        ctk.CTkButton(top_bar, text="Export Plot", command=self.export_plot).pack(side="left", padx=6, pady=6)
        ctk.CTkButton(top_bar, text="Export Report", command=self.export_report).pack(side="left", padx=6, pady=6)
        # Quick access to render chart
        ctk.CTkButton(top_bar, text="Show Chart", command=self.update_plot).pack(side="right", padx=6, pady=6)
        self.toolbar = top_bar

        main = ctk.CTkFrame(self)
        main.pack(fill="both", expand=True)
        self.main_frame = main

        sidebar = ctk.CTkScrollableFrame(main, width=300)
        sidebar.pack(side="left", fill="y")
        self.sidebar = sidebar

        content = ctk.CTkFrame(main)
        content.pack(side="left", fill="both", expand=True)
        self.content = content

        # --- Sidebar: Visualization controls (refactored) ---
        # Section: basic plot selection
        ctk.CTkLabel(sidebar, text="Plot Settings", font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=12, pady=(10, 4))

        ctk.CTkLabel(sidebar, text="Plot Type").pack(anchor="w", padx=12)
        self.plot_type_option = ctk.CTkOptionMenu(
            sidebar,
            values=["Bar", "Line", "Pie", "Histogram", "Boxplot", "Scatter"],
            command=self._on_plot_type_change,
        )
        self.plot_type_option.set("Bar")
        self.plot_type_option.pack(fill="x", padx=12, pady=4)

        ctk.CTkLabel(sidebar, text="X Column").pack(anchor="w", padx=12)
        self.x_combo = ctk.CTkOptionMenu(
            sidebar,
            values=[""],
            command=lambda _: self.update_plot(),
        )
        self.x_combo.pack(fill="x", padx=12, pady=4)

        ctk.CTkLabel(sidebar, text="Y Column (numeric)").pack(anchor="w", padx=12)
        self.y_combo = ctk.CTkOptionMenu(
            sidebar,
            values=[""],
            command=lambda _: self.update_plot(),
        )
        self.y_combo.pack(fill="x", padx=12, pady=4)

        # Section: appearance (colors & grid)
        ctk.CTkLabel(sidebar, text="Appearance", font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=12, pady=(12, 4))

        # Primary color row: entry + palette button
        self.primary_label = ctk.CTkLabel(sidebar, text="Primary Color (bars / points)")
        self.primary_label.pack(anchor="w", padx=12)
        self.primary_row = ctk.CTkFrame(sidebar)
        self.primary_row.pack(fill="x", padx=12, pady=4)
        self.color_primary_entry = ctk.CTkEntry(self.primary_row, textvariable=self.color_primary)
        self.color_primary_entry.pack(side="left", fill="x", expand=True, pady=0)
        ctk.CTkButton(
            self.primary_row,
            text="🎨",
            width=40,
            command=lambda: self._pick_color(self.color_primary),
        ).pack(side="left", padx=(4, 0))

        # Secondary color row: entry + palette button
        self.secondary_label = ctk.CTkLabel(sidebar, text="Secondary Color (lines / accents)")
        self.secondary_label.pack(anchor="w", padx=12)
        self.secondary_row = ctk.CTkFrame(sidebar)
        self.secondary_row.pack(fill="x", padx=12, pady=4)
        self.color_secondary_entry = ctk.CTkEntry(self.secondary_row, textvariable=self.color_secondary)
        self.color_secondary_entry.pack(side="left", fill="x", expand=True, pady=0)
        ctk.CTkButton(
            self.secondary_row,
            text="🎨",
            width=40,
            command=lambda: self._pick_color(self.color_secondary),
        ).pack(side="left", padx=(4, 0))

        self.grid_switch = ctk.CTkSwitch(
            sidebar,
            text="Show Grid",
            variable=self.show_grid,
            command=self.update_plot,
        )
        self.grid_switch.pack(anchor="w", padx=12, pady=6)

        # Section: chart-specific options (dynamic)
        ctk.CTkLabel(sidebar, text="Chart Options", font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=12, pady=(10, 4))
        self.chart_options_frame = ctk.CTkFrame(sidebar)
        self.chart_options_frame.pack(fill="x", padx=12, pady=(0, 8))
        # initial build for default plot type
        self._build_chart_options_ui("Bar")
        self._update_appearance_controls("Bar")

        # Section: data sampling
        ctk.CTkLabel(sidebar, text="Data Sampling", font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=12, pady=(4, 2))
        self.sample_mode_option = ctk.CTkOptionMenu(
            sidebar,
            values=["All rows", "Random sample (1000)"],
            variable=self.sample_mode,
            command=lambda *_: self.update_plot(),
        )
        self.sample_mode_option.pack(fill="x", padx=12, pady=(0, 10))

        # Section: feature engineering
        ctk.CTkLabel(sidebar, text="Feature Engineering", font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=12, pady=(14, 4))
        self.categorical_hint_label = ctk.CTkLabel(sidebar, textvariable=self.categorical_hint, wraplength=260, justify="left")
        self.categorical_hint_label.pack(anchor="w", padx=12, pady=(0, 6))
        ctk.CTkButton(sidebar, text="Select & One-Hot Encode", command=self.open_encoding_dialog).pack(fill="x", padx=12, pady=(0, 10))

        # Section: data cleaning
        ctk.CTkLabel(sidebar, text="Data Cleaning", font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=12, pady=(4, 2))
        self.outlier_checkbox = ctk.CTkCheckBox(
            sidebar,
            text="Remove numeric outliers",
            variable=self.remove_outliers,
        )
        self.outlier_checkbox.pack(anchor="w", padx=12, pady=(0, 4))
        ctk.CTkButton(sidebar, text="Analyze data quality", command=self.analyze_data_quality).pack(fill="x", padx=12, pady=(0, 4))
        ctk.CTkButton(sidebar, text="Apply cleaning", command=self.clean_data).pack(fill="x", padx=12, pady=(0, 10))

        # Section: labels
        ctk.CTkLabel(sidebar, text="Labels", font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=12, pady=(12, 4))

        ctk.CTkLabel(sidebar, text="Title").pack(anchor="w", padx=12)
        self.title_entry = ctk.CTkEntry(sidebar, textvariable=self.title_text)
        self.title_entry.pack(fill="x", padx=12, pady=4)

        ctk.CTkLabel(sidebar, text="X Label").pack(anchor="w", padx=12)
        self.xlabel_entry = ctk.CTkEntry(sidebar, textvariable=self.xlabel_text)
        self.xlabel_entry.pack(fill="x", padx=12, pady=4)

        ctk.CTkLabel(sidebar, text="Y Label").pack(anchor="w", padx=12)
        self.ylabel_entry = ctk.CTkEntry(sidebar, textvariable=self.ylabel_text)
        self.ylabel_entry.pack(fill="x", padx=12, pady=4)

        # Manual refresh button for when text fields change
        ctk.CTkButton(sidebar, text="Update Chart", command=self.update_plot).pack(fill="x", padx=12, pady=12)

        tabs = ctk.CTkTabview(content)
        tabs.pack(fill="both", expand=True, padx=8, pady=8)
        tab_data = tabs.add("Data")
        tab_stats = tabs.add("Statistics")
        tab_plot = tabs.add("Visualization")
        tab_quality = tabs.add("Quality")
        tab_ml = tabs.add("ML Models")
        self.tabs = tabs

        self.table_container = ctk.CTkFrame(tab_data)
        self.table_container.pack(fill="both", expand=True)
        self._init_treeview(self.table_container)

        self.stats_container = ctk.CTkFrame(tab_stats)
        self.stats_container.pack(fill="both", expand=True)
        self._init_stats_tree(self.stats_container)

        self.plot_container = ctk.CTkFrame(tab_plot)
        self.plot_container.pack(fill="both", expand=True)
        self._build_plot(self.plot_container)

        self.quality_container = ctk.CTkFrame(tab_quality)
        self.quality_container.pack(fill="both", expand=True)
        self._init_quality_view(self.quality_container)

        self.ml_container = ctk.CTkFrame(tab_ml)
        self.ml_container.pack(fill="both", expand=True)
        self._init_ml_view(self.ml_container)

        self.status = ctk.CTkLabel(self, text="Ready")
        self.status.pack(fill="x")
        # Center footer credits
        self.footer = ctk.CTkLabel(self, text="@all rights goes to Amr , Nour , Asmaa")
        self.footer.pack(fill="x", pady=6)

    def _apply_theme(self, mode: str = "dark"):
        """Apply a cohesive dark or light UI across CTk widgets, ttk tables, and matplotlib."""
        mode = mode.lower()
        # palettes for dark and light
        if mode == "light":
            ctk.set_appearance_mode("light")
            bg = "#f8fafc"
            panel = "#f1f5f9"
            panel_alt = "#ffffff"
            accent = "#2563eb"
            text = "#0f172a"
            muted = "#475569"
            spine = "#94a3b8"
        else:
            ctk.set_appearance_mode("dark")
            bg = "#0b1220"
            panel = "#111827"
            panel_alt = "#0f172a"
            accent = "#2563eb"
            text = "#e5e7eb"
            muted = "#9ca3af"
            spine = "#9ca3af"

        # Root and major frames
        try:
            self.configure(fg_color=bg)
        except Exception:
            pass
        for frame in (
            getattr(self, "main_frame", None),
            getattr(self, "sidebar", None),
            getattr(self, "content", None),
            getattr(self, "table_container", None),
            getattr(self, "stats_container", None),
            getattr(self, "plot_container", None),
            getattr(self, "toolbar", None),
        ):
            if frame is not None:
                frame.configure(fg_color=panel)

        # Tabs styling
        if hasattr(self, "tabs"):
            try:
                self.tabs.configure(
                    fg_color=panel,
                    segmented_button_fg_color=panel,
                    segmented_button_selected_color=accent,
                    segmented_button_selected_hover_color=accent,
                )
            except tk.TclError:
                pass

        # Status/footer
        self.status.configure(fg_color=panel, text_color=text)
        self.footer.configure(fg_color=panel, text_color=muted)

        # Sidebar labels/buttons entries
        sidebar_widgets = [
            self.plot_type_option,
            self.x_combo,
            self.y_combo,
            self.color_primary_entry,
            self.color_secondary_entry,
            self.grid_switch,
            self.title_entry,
            self.xlabel_entry,
            self.ylabel_entry,
        ]
        for w in sidebar_widgets:
            try:
                w.configure(fg_color=panel_alt, text_color=text)
            except tk.TclError:
                pass

        # Top toolbar buttons
        for child in self.toolbar.winfo_children():
            try:
                child.configure(fg_color=accent, hover_color=accent, text_color="white")
            except tk.TclError:
                pass

        # Treeview themed style (single style name reused)
        import tkinter.ttk as ttk

        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Themed.Treeview",
            background=panel,
            fieldbackground=panel,
            foreground=text,
            bordercolor=panel_alt,
            borderwidth=0,
            rowheight=26,
        )
        style.configure(
            "Themed.Treeview.Heading",
            background=panel_alt,
            foreground=text,
            bordercolor=panel,
            relief="flat",
        )
        style.map("Themed.Treeview", background=[("selected", panel_alt)], foreground=[("selected", text)])
        if hasattr(self, "table"):
            self.table.configure(style="Themed.Treeview")
        if hasattr(self, "stats_view"):
            self.stats_view.configure(style="Themed.Treeview")
        if hasattr(self, "quality_view"):
            self.quality_view.configure(style="Themed.Treeview")

        # Scrollbars (ttk)
        style.configure(
            "Vertical.TScrollbar",
            background=panel_alt,
            troughcolor=panel,
            bordercolor=panel,
            arrowcolor=text,
        )
        style.configure(
            "Horizontal.TScrollbar",
            background=panel_alt,
            troughcolor=panel,
            bordercolor=panel,
            arrowcolor=text,
        )

        # Matplotlib background defaults
        self._mpl_face = panel_alt
        self._mpl_axes = panel
        self._mpl_spine = spine
        self._text_color = text

    def _init_treeview(self, parent):
        import tkinter.ttk as ttk
        self.table = ttk.Treeview(parent, show="headings")
        self.table_scroll_y = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=self.table.yview)
        self.table_scroll_x = ttk.Scrollbar(parent, orient=tk.HORIZONTAL, command=self.table.xview)
        self.table.configure(yscrollcommand=self.table_scroll_y.set, xscrollcommand=self.table_scroll_x.set)
        self.table.pack(fill=tk.BOTH, expand=True, side=tk.TOP)
        self.table_scroll_y.pack(fill=tk.Y, side=tk.RIGHT)
        self.table_scroll_x.pack(fill=tk.X, side=tk.BOTTOM)
        
        # Bind Ctrl+Scroll for zoom
        self.table.bind("<Control-MouseWheel>", self._on_table_zoom)

    def _init_stats_tree(self, parent):
        import tkinter.ttk as ttk
        cols = ("Column", "Count", "Mean", "Median", "Std", "Min", "Max")
        self.stats_view = ttk.Treeview(parent, columns=cols, show="headings")
        self.stats_scroll_y = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=self.stats_view.yview)
        self.stats_scroll_x = ttk.Scrollbar(parent, orient=tk.HORIZONTAL, command=self.stats_view.xview)
        self.stats_view.configure(yscrollcommand=self.stats_scroll_y.set, xscrollcommand=self.stats_scroll_x.set)
        for c in cols:
            self.stats_view.heading(c, text=c)
            self.stats_view.column(c, width=120, anchor="center")
        self.stats_view.pack(fill=tk.BOTH, expand=True, side=tk.TOP)
        self.stats_scroll_y.pack(fill=tk.Y, side=tk.RIGHT)
        self.stats_scroll_x.pack(fill=tk.X, side=tk.BOTTOM)

    def _init_quality_view(self, parent):
        import tkinter.ttk as ttk
        cols = ("Issue", "Column", "Count", "Example")
        self.quality_view = ttk.Treeview(parent, columns=cols, show="headings")
        self.quality_scroll_y = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=self.quality_view.yview)
        self.quality_view.configure(yscrollcommand=self.quality_scroll_y.set)
        for c in cols:
            self.quality_view.heading(c, text=c)
            self.quality_view.column(c, width=200, anchor="w")
        self.quality_view.pack(fill=tk.BOTH, expand=True, side=tk.LEFT)
        self.quality_scroll_y.pack(fill=tk.Y, side=tk.RIGHT)

    def _init_ml_view(self, parent):
        """Initialize ML Models tab with controls and visualization."""
        # Left panel - controls
        control_frame = ctk.CTkFrame(parent, width=300)
        control_frame.pack(side="left", fill="y", padx=10, pady=10)
        control_frame.pack_propagate(False)

        ctk.CTkLabel(control_frame, text="Machine Learning", font=("Segoe UI", 16, "bold")).pack(pady=(10, 20))

        # Target column selection
        ctk.CTkLabel(control_frame, text="Target Column (what to predict):", anchor="w").pack(fill="x", padx=10, pady=(5, 2))
        self.ml_target_combo = ctk.CTkOptionMenu(control_frame, values=[""], variable=self.ml_target_col)
        self.ml_target_combo.pack(fill="x", padx=10, pady=(0, 10))

        # Model type selection
        ctk.CTkLabel(control_frame, text="Model Type:", anchor="w").pack(fill="x", padx=10, pady=(5, 2))
        self.ml_model_combo = ctk.CTkOptionMenu(
            control_frame,
            values=["Auto-detect", "Linear Regression", "Logistic Regression", "Classification", "Clustering"],
            variable=self.ml_model_type
        )
        self.ml_model_combo.pack(fill="x", padx=10, pady=(0, 10))

        # Test size slider
        ctk.CTkLabel(control_frame, text="Test Size (%):", anchor="w").pack(fill="x", padx=10, pady=(5, 2))
        self.ml_test_slider = ctk.CTkSlider(control_frame, from_=10, to=40, variable=self.ml_test_size, number_of_steps=6)
        self.ml_test_slider.pack(fill="x", padx=10, pady=(0, 5))
        self.ml_test_label = ctk.CTkLabel(control_frame, text="20%")
        self.ml_test_label.pack(padx=10, pady=(0, 10))
        self.ml_test_size.trace_add("write", lambda *_: self.ml_test_label.configure(text=f"{int(self.ml_test_size.get())}%"))

        # Train button
        ctk.CTkButton(control_frame, text="🚀 Train Model", command=self.train_ml_model, height=40, font=("Segoe UI", 13, "bold")).pack(fill="x", padx=10, pady=(10, 20))

        # Results text area
        ctk.CTkLabel(control_frame, text="Model Results:", font=("Segoe UI", 12, "bold"), anchor="w").pack(fill="x", padx=10, pady=(5, 2))
        
        import tkinter.ttk as ttk
        self.ml_results_text = tk.Text(control_frame, height=15, width=35, wrap="word", font=("Consolas", 9))
        self.ml_results_text.pack(fill="both", expand=True, padx=10, pady=5)
        ml_scroll = ttk.Scrollbar(control_frame, orient=tk.VERTICAL, command=self.ml_results_text.yview)
        self.ml_results_text.configure(yscrollcommand=ml_scroll.set)

        # Right panel - visualization
        viz_frame = ctk.CTkFrame(parent)
        viz_frame.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)

        ctk.CTkLabel(viz_frame, text="Model Visualization", font=("Segoe UI", 14, "bold")).pack(pady=(10, 5))

        self.ml_fig = Figure(figsize=(8, 6), dpi=100, facecolor='#ffffff')
        self.ml_ax = self.ml_fig.add_subplot(111, facecolor='#f8f8f8')
        self.ml_canvas = FigureCanvasTkAgg(self.ml_fig, master=viz_frame)
        
        # Initial setup with light theme
        self.ml_ax.set_facecolor('#f8f8f8')
        self.ml_fig.patch.set_facecolor('#ffffff')
        self.ml_ax.tick_params(colors='#1f2937', which='both')
        for spine in self.ml_ax.spines.values():
            spine.set_edgecolor('#d1d5db')
        
        self.ml_canvas.draw()
        self.ml_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def _build_plot(self, parent):
        self.fig = Figure(figsize=(6, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def open_csv(self):
        path = filedialog.askopenfilename(title="Open CSV", filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")])
        if not path:
            return
        try:
            df = pd.read_csv(path)
            self._set_dataframe(df, source=os.path.basename(path))
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open CSV:\n{e}")

    def open_excel(self):
        path = filedialog.askopenfilename(title="Open Excel", filetypes=[("Excel Files", "*.xlsx;*.xls"), ("All Files", "*.*")])
        if not path:
            return
        try:
            df = pd.read_excel(path)
            self._set_dataframe(df, source=os.path.basename(path))
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open Excel:\n{e}")

    def import_from_sql(self):
        """Open dialog to import data from SQL database."""
        dialog = ctk.CTkToplevel(self)
        dialog.title("Import from SQL Database")
        dialog.geometry("600x500")
        dialog.grab_set()

        ctk.CTkLabel(dialog, text="SQL Database Connection", font=("Segoe UI", 16, "bold")).pack(pady=(15, 10))

        # Database type selection
        db_type_frame = ctk.CTkFrame(dialog)
        db_type_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(db_type_frame, text="Database Type:", anchor="w").pack(side="left", padx=5)
        db_type_var = tk.StringVar(value="SQLite")
        db_type_combo = ctk.CTkOptionMenu(
            db_type_frame,
            values=["SQLite", "PostgreSQL", "MySQL", "SQL Server", "Custom Connection String"],
            variable=db_type_var,
            width=200
        )
        db_type_combo.pack(side="left", padx=5)

        # Connection parameters frame
        params_frame = ctk.CTkScrollableFrame(dialog, height=200)
        params_frame.pack(fill="both", expand=True, padx=20, pady=10)

        # Fields
        fields = {}
        
        ctk.CTkLabel(params_frame, text="Host/Server:", anchor="w").pack(fill="x", pady=(5, 2))
        fields['host'] = ctk.CTkEntry(params_frame, placeholder_text="localhost")
        fields['host'].pack(fill="x", pady=(0, 5))
        
        ctk.CTkLabel(params_frame, text="Port:", anchor="w").pack(fill="x", pady=(5, 2))
        fields['port'] = ctk.CTkEntry(params_frame, placeholder_text="5432")
        fields['port'].pack(fill="x", pady=(0, 5))
        
        ctk.CTkLabel(params_frame, text="Database Name:", anchor="w").pack(fill="x", pady=(5, 2))
        fields['database'] = ctk.CTkEntry(params_frame, placeholder_text="mydb")
        fields['database'].pack(fill="x", pady=(0, 5))
        
        ctk.CTkLabel(params_frame, text="Username:", anchor="w").pack(fill="x", pady=(5, 2))
        fields['username'] = ctk.CTkEntry(params_frame, placeholder_text="username")
        fields['username'].pack(fill="x", pady=(0, 5))
        
        ctk.CTkLabel(params_frame, text="Password:", anchor="w").pack(fill="x", pady=(5, 2))
        fields['password'] = ctk.CTkEntry(params_frame, placeholder_text="password", show="*")
        fields['password'].pack(fill="x", pady=(0, 5))
        
        ctk.CTkLabel(params_frame, text="SQL Query:", anchor="w").pack(fill="x", pady=(10, 2))
        query_text = tk.Text(params_frame, height=5, wrap="word", font=("Consolas", 10))
        query_text.pack(fill="x", pady=(0, 5))
        query_text.insert("1.0", "SELECT * FROM table_name LIMIT 1000")

        # Connection string (for custom)
        ctk.CTkLabel(params_frame, text="Or Connection String:", anchor="w").pack(fill="x", pady=(10, 2))
        conn_string = ctk.CTkEntry(params_frame, placeholder_text="sqlite:///path/to/database.db")
        conn_string.pack(fill="x", pady=(0, 5))

        # Buttons
        btn_frame = ctk.CTkFrame(dialog)
        btn_frame.pack(fill="x", padx=20, pady=15)
        
        def execute_import():
            if not HAS_SQLALCHEMY and db_type_var.get() != "SQLite":
                messagebox.showerror("Missing Dependency", "SQLAlchemy is required. Install with: pip install sqlalchemy psycopg2-binary pymysql")
                return
            
            try:
                query = query_text.get("1.0", "end-1c").strip()
                if not query:
                    messagebox.showwarning("No Query", "Please enter a SQL query.")
                    return
                
                # Build connection string
                db_type = db_type_var.get()
                if db_type == "Custom Connection String":
                    connection_str = conn_string.get().strip()
                elif db_type == "SQLite":
                    db_path = fields['database'].get() or "database.db"
                    if not HAS_SQLITE:
                        messagebox.showerror("SQLite Error", "SQLite3 module not available.")
                        return
                    connection_str = f"sqlite:///{db_path}"
                else:
                    host = fields['host'].get() or "localhost"
                    port = fields['port'].get()
                    database = fields['database'].get()
                    username = fields['username'].get()
                    password = fields['password'].get()
                    
                    if db_type == "PostgreSQL":
                        port = port or "5432"
                        connection_str = f"postgresql://{username}:{password}@{host}:{port}/{database}"
                    elif db_type == "MySQL":
                        port = port or "3306"
                        connection_str = f"mysql+pymysql://{username}:{password}@{host}:{port}/{database}"
                    elif db_type == "SQL Server":
                        connection_str = f"mssql+pyodbc://{username}:{password}@{host}/{database}?driver=ODBC+Driver+17+for+SQL+Server"
                
                # Execute query
                self.status.configure(text="Connecting to database...")
                dialog.update()
                
                engine = create_engine(connection_str)
                df = pd.read_sql(query, engine)
                engine.dispose()
                
                dialog.destroy()
                self._set_dataframe(df, source=f"{db_type} Database")
                messagebox.showinfo("Success", f"Imported {len(df)} rows from database.")
                
            except Exception as e:
                messagebox.showerror("Import Error", f"Failed to import from database:\n{str(e)}")
                self.status.configure(text="Database import failed")
        
        ctk.CTkButton(btn_frame, text="Cancel", command=dialog.destroy).pack(side="right", padx=5)
        ctk.CTkButton(btn_frame, text="Import Data", command=execute_import).pack(side="right", padx=5)

    def import_from_kaggle(self):
        """Open dialog to import data from Kaggle dataset URL."""
        dialog = ctk.CTkToplevel(self)
        dialog.title("Import from Kaggle")
        dialog.geometry("650x550")
        dialog.grab_set()

        ctk.CTkLabel(dialog, text="Import from Kaggle Dataset", font=("Segoe UI", 16, "bold")).pack(pady=(15, 10))

        # Check if Kaggle API is available
        if not HAS_KAGGLE:
            info_frame = ctk.CTkFrame(dialog)
            info_frame.pack(fill="both", expand=True, padx=20, pady=10)
            
            msg = """Kaggle API is not installed.

To use Kaggle datasets, please install:
  pip install kaggle

Then set up your API credentials:
1. Go to https://www.kaggle.com/settings/account
2. Scroll to "API" section
3. Click "Create New Token"
4. Save kaggle.json to:
   Windows: C:\\Users\\YourUsername\\.kaggle\\kaggle.json
   
Or use direct CSV/Excel URL instead."""
            
            ctk.CTkLabel(info_frame, text=msg, justify="left", wraplength=590).pack(padx=10, pady=10)
            ctk.CTkButton(dialog, text="OK", command=dialog.destroy).pack(pady=10)
            return

        info_frame = ctk.CTkFrame(dialog)
        info_frame.pack(fill="x", padx=20, pady=10)
        
        info_text = """Enter a Kaggle dataset URL or direct CSV/Excel link.

Examples:
• https://www.kaggle.com/datasets/username/dataset-name
• https://example.com/data/file.csv (direct CSV/Excel URL)"""
        
        ctk.CTkLabel(info_frame, text=info_text, justify="left", wraplength=600).pack(padx=10, pady=10)

        # Kaggle API Setup button
        setup_frame = ctk.CTkFrame(dialog)
        setup_frame.pack(fill="x", padx=20, pady=5)
        
        def open_kaggle_setup():
            self._show_kaggle_setup_dialog()
        
        ctk.CTkButton(setup_frame, text="⚙️ Setup Kaggle API Credentials", 
                     command=open_kaggle_setup, height=32).pack(fill="x", padx=10, pady=5)

        # URL input
        url_frame = ctk.CTkFrame(dialog)
        url_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(url_frame, text="Dataset URL:", anchor="w").pack(fill="x", pady=(5, 2))
        url_entry = ctk.CTkEntry(url_frame, placeholder_text="https://www.kaggle.com/datasets/...")
        url_entry.pack(fill="x", pady=(0, 5))

        # File selection (for datasets with multiple files)
        ctk.CTkLabel(url_frame, text="File to load (leave empty for first CSV/Excel file):", anchor="w").pack(fill="x", pady=(10, 2))
        filename_entry = ctk.CTkEntry(url_frame, placeholder_text="data.csv (optional)")
        filename_entry.pack(fill="x", pady=(0, 5))

        # Progress label
        progress_label = ctk.CTkLabel(dialog, text="", text_color="gray")
        progress_label.pack(pady=5)

        # Download location info
        temp_info = ctk.CTkLabel(dialog, text="Files will be downloaded to a temporary directory", 
                                text_color="gray", font=("Segoe UI", 9))
        temp_info.pack(pady=2)

        # Buttons
        btn_frame = ctk.CTkFrame(dialog)
        btn_frame.pack(fill="x", padx=20, pady=15)
        
        def execute_kaggle_import():
            url = url_entry.get().strip()
            if not url:
                messagebox.showwarning("No URL", "Please enter a Kaggle dataset URL or CSV link.")
                return
            
            try:
                # Check if it's a direct CSV/Excel link
                if url.endswith('.csv') or url.endswith('.xlsx') or url.endswith('.xls'):
                    progress_label.configure(text="Downloading file...")
                    dialog.update()
                    
                    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(url)[1])
                    temp_path = temp_file.name
                    temp_file.close()
                    
                    urllib.request.urlretrieve(url, temp_path)
                    
                    if temp_path.endswith('.csv'):
                        df = pd.read_csv(temp_path)
                    else:
                        df = pd.read_excel(temp_path)
                    
                    os.unlink(temp_path)
                    
                    dialog.destroy()
                    self._set_dataframe(df, source="Online Dataset")
                    messagebox.showinfo("Success", f"Imported {len(df)} rows from URL.")
                    
                elif 'kaggle.com' in url:
                    # Kaggle dataset - use API
                    progress_label.configure(text="Parsing Kaggle URL...")
                    dialog.update()
                    
                    # Extract dataset identifier
                    match = re.search(r'kaggle\.com/(?:datasets|competitions)/([^/]+)/([^/?]+)', url)
                    if not match:
                        messagebox.showerror("Invalid URL", "Could not parse Kaggle URL.\nFormat: https://www.kaggle.com/datasets/username/dataset-name")
                        return
                    
                    username, dataset_name = match.groups()
                    dataset_id = f"{username}/{dataset_name}"
                    
                    progress_label.configure(text=f"Connecting to Kaggle API...")
                    dialog.update()
                    
                    # Check if credentials exist
                    kaggle_json_path = os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json")
                    if not os.path.exists(kaggle_json_path):
                        dialog.destroy()
                        messagebox.showinfo("Setup Required", 
                            "Kaggle API credentials not found.\n\n"
                            "Please set up your credentials first.")
                        self._show_kaggle_setup_dialog()
                        return
                    
                    # Initialize Kaggle API
                    api = KaggleApi()
                    try:
                        api.authenticate()
                    except Exception as e:
                        dialog.destroy()
                        result = messagebox.askyesno("Kaggle Authentication Failed", 
                            f"Failed to authenticate with Kaggle API.\n\n{str(e)}\n\n"
                            "Would you like to set up your credentials now?")
                        if result:
                            self._show_kaggle_setup_dialog()
                        return
                    
                    # Download dataset to temp directory
                    temp_dir = tempfile.mkdtemp()
                    progress_label.configure(text=f"Downloading dataset: {dataset_id}...")
                    dialog.update()
                    
                    try:
                        # Check if it's a competition or dataset
                        if '/competitions/' in url:
                            api.competition_download_files(dataset_name, path=temp_dir)
                        else:
                            api.dataset_download_files(dataset_id, path=temp_dir, unzip=True)
                    except Exception as e:
                        messagebox.showerror("Download Failed", f"Failed to download dataset:\n{str(e)}")
                        return
                    
                    progress_label.configure(text="Processing downloaded files...")
                    dialog.update()
                    
                    # Find CSV or Excel file
                    specified_file = filename_entry.get().strip()
                    csv_files = []
                    excel_files = []
                    
                    for root, dirs, files in os.walk(temp_dir):
                        for file in files:
                            full_path = os.path.join(root, file)
                            if file.endswith('.csv'):
                                csv_files.append(full_path)
                            elif file.endswith(('.xlsx', '.xls')):
                                excel_files.append(full_path)
                    
                    # Load the file
                    file_to_load = None
                    
                    if specified_file:
                        # Try to find the specified file
                        for f in csv_files + excel_files:
                            if os.path.basename(f) == specified_file or specified_file in f:
                                file_to_load = f
                                break
                        if not file_to_load:
                            messagebox.showwarning("File Not Found", 
                                f"Could not find '{specified_file}' in downloaded files.\n"
                                f"Available files: {', '.join([os.path.basename(f) for f in csv_files + excel_files])}")
                            return
                    else:
                        # Use first CSV or Excel file
                        if csv_files:
                            file_to_load = csv_files[0]
                        elif excel_files:
                            file_to_load = excel_files[0]
                        else:
                            messagebox.showerror("No Data Files", "No CSV or Excel files found in the downloaded dataset.")
                            return
                    
                    # Load the data
                    progress_label.configure(text=f"Loading {os.path.basename(file_to_load)}...")
                    dialog.update()
                    
                    if file_to_load.endswith('.csv'):
                        df = pd.read_csv(file_to_load)
                    else:
                        df = pd.read_excel(file_to_load)
                    
                    # Cleanup
                    import shutil
                    shutil.rmtree(temp_dir, ignore_errors=True)
                    
                    dialog.destroy()
                    self._set_dataframe(df, source=f"Kaggle: {dataset_id}")
                    messagebox.showinfo("Success", f"Imported {len(df)} rows from Kaggle dataset '{dataset_id}'")
                    
                else:
                    # Try as generic URL
                    progress_label.configure(text="Downloading from URL...")
                    dialog.update()
                    
                    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.csv')
                    temp_path = temp_file.name
                    temp_file.close()
                    
                    urllib.request.urlretrieve(url, temp_path)
                    df = pd.read_csv(temp_path)
                    os.unlink(temp_path)
                    
                    dialog.destroy()
                    self._set_dataframe(df, source="Online Dataset")
                    messagebox.showinfo("Success", f"Imported {len(df)} rows from URL.")
                
            except Exception as e:
                progress_label.configure(text="")
                messagebox.showerror("Import Error", f"Failed to import data:\n{str(e)}")
        
        ctk.CTkButton(btn_frame, text="Cancel", command=dialog.destroy).pack(side="right", padx=5)
        ctk.CTkButton(btn_frame, text="Import", command=execute_kaggle_import, 
                     fg_color="#2563eb", hover_color="#1d4ed8").pack(side="right", padx=5)

    def _show_kaggle_setup_dialog(self):
        """Show dialog to help user set up Kaggle API credentials."""
        dialog = ctk.CTkToplevel(self)
        dialog.title("Setup Kaggle API")
        dialog.geometry("700x600")
        dialog.grab_set()

        ctk.CTkLabel(dialog, text="Kaggle API Setup", font=("Segoe UI", 16, "bold")).pack(pady=(15, 10))

        # Instructions
        instructions_frame = ctk.CTkScrollableFrame(dialog, height=300)
        instructions_frame.pack(fill="both", expand=True, padx=20, pady=10)

        instructions = """Step 1: Get Your Kaggle API Credentials

1. Go to https://www.kaggle.com (sign up if you don't have an account)
2. Click on your profile picture (top right) → Account
3. Scroll down to the "API" section
4. Click "Create New API Token"
5. A file named kaggle.json will be downloaded

Step 2: Set Up Credentials

Enter your credentials below, or manually place kaggle.json in:
  • Windows: C:\\Users\\YourUsername\\.kaggle\\kaggle.json
  • Mac/Linux: ~/.kaggle/kaggle.json

Your kaggle.json file should look like:
{
  "username": "your_username",
  "key": "your_api_key_here"
}"""

        ctk.CTkLabel(instructions_frame, text=instructions, justify="left", 
                    wraplength=640, anchor="w").pack(fill="x", padx=10, pady=10)

        # Credential input
        cred_frame = ctk.CTkFrame(dialog)
        cred_frame.pack(fill="x", padx=20, pady=10)

        ctk.CTkLabel(cred_frame, text="Kaggle Username:", anchor="w").pack(fill="x", pady=(5, 2))
        username_entry = ctk.CTkEntry(cred_frame, placeholder_text="your_kaggle_username")
        username_entry.pack(fill="x", pady=(0, 5))

        ctk.CTkLabel(cred_frame, text="Kaggle API Key:", anchor="w").pack(fill="x", pady=(5, 2))
        key_entry = ctk.CTkEntry(cred_frame, placeholder_text="paste_your_api_key_here", show="*")
        key_entry.pack(fill="x", pady=(0, 5))

        # Buttons
        btn_frame = ctk.CTkFrame(dialog)
        btn_frame.pack(fill="x", padx=20, pady=15)

        def save_credentials():
            username = username_entry.get().strip()
            key = key_entry.get().strip()

            if not username or not key:
                messagebox.showwarning("Missing Info", "Please enter both username and API key.")
                return

            try:
                # Create .kaggle directory
                kaggle_dir = os.path.join(os.path.expanduser("~"), ".kaggle")
                os.makedirs(kaggle_dir, exist_ok=True)

                # Write kaggle.json
                kaggle_json_path = os.path.join(kaggle_dir, "kaggle.json")
                import json
                with open(kaggle_json_path, 'w') as f:
                    json.dump({"username": username, "key": key}, f)

                # Set permissions (important for security)
                if os.name != 'nt':  # Unix-like systems
                    os.chmod(kaggle_json_path, 0o600)

                messagebox.showinfo("Success", 
                    f"Kaggle credentials saved successfully!\n\nLocation: {kaggle_json_path}\n\n"
                    "You can now download Kaggle datasets directly.")
                dialog.destroy()

            except Exception as e:
                messagebox.showerror("Error", f"Failed to save credentials:\n{str(e)}")

        ctk.CTkButton(btn_frame, text="Cancel", command=dialog.destroy).pack(side="right", padx=5)
        ctk.CTkButton(btn_frame, text="Save Credentials", command=save_credentials,
                     fg_color="#10b981", hover_color="#059669").pack(side="right", padx=5)

    def _set_dataframe(self, df: pd.DataFrame, source: str | None = None):
        self.df = df
        self.status.configure(text=f"Loaded {len(df)} rows from {source or 'Data'}")
        self._populate_table(df)
        self._populate_stats(df)
        self._populate_column_selectors(df)
        self._update_controls_state(disabled=False)
        self.update_plot()

    def _populate_table(self, df: pd.DataFrame):
        self.table.delete(*self.table.get_children())
        self.table["columns"] = list(df.columns)
        for c in df.columns:
            self.table.heading(c, text=c)
            self.table.column(c, width=140, anchor="w")
        max_rows = 5000
        for _, row in df.head(max_rows).iterrows():
            values = [str(v) if pd.notna(v) else "" for v in row.tolist()]
            self.table.insert("", tk.END, values=values)

    def _populate_stats(self, df: pd.DataFrame):
        self.stats_view.delete(*self.stats_view.get_children())
        numeric_df = df.select_dtypes(include=["number", "bool"])
        if not numeric_df.empty:
            # ensure bools are numeric for stats
            numeric_df = numeric_df.apply(pd.to_numeric, errors="coerce")
        if numeric_df.empty:
            return
        desc = {
            "Count": numeric_df.count(),
            "Mean": numeric_df.mean(numeric_only=True),
            "Median": numeric_df.median(numeric_only=True),
            "Std": numeric_df.std(numeric_only=True, ddof=1),
            "Min": numeric_df.min(numeric_only=True),
            "Max": numeric_df.max(numeric_only=True),
        }
        for col in numeric_df.columns:
            values = [
                col,
                int(desc["Count"][col]) if pd.notna(desc["Count"][col]) else "",
                self._fmt(desc["Mean"][col]),
                self._fmt(desc["Median"][col]),
                self._fmt(desc["Std"][col]),
                self._fmt(desc["Min"][col]),
                self._fmt(desc["Max"][col]),
            ]
            self.stats_view.insert("", tk.END, values=values)

    def analyze_data_quality(self):
        """Compute data-quality issues (nulls, duplicates, wrong type, spaces, outliers) and show them."""
        if self.df is None:
            messagebox.showinfo("No data", "Please load data first.")
            return
        self.quality_view.delete(*self.quality_view.get_children())
        df = self.df

        # 1) Null values per column
        null_counts = df.isna().sum()
        for col, cnt in null_counts[null_counts > 0].items():
            idx = int(df[df[col].isna()].index[0])
            self.quality_view.insert(
                "",
                tk.END,
                values=("Missing values", col, int(cnt), f"Example row index: {idx}"),
            )

        # 2) Duplicated rows
        dup_mask = df.duplicated()
        dup_count = int(dup_mask.sum())
        if dup_count > 0:
            first_idx = int(df[dup_mask].index[0])
            self.quality_view.insert(
                "",
                tk.END,
                values=("Duplicates", "(all columns)", dup_count, f"First duplicate index: {first_idx}"),
            )

        # 3) Wrong datatype: object columns that look mostly numeric
        obj_df = df.select_dtypes(include="object")
        for col in obj_df.columns:
            series = obj_df[col].astype(str)
            coerced = pd.to_numeric(series.str.replace(",", "").str.strip(), errors="coerce")
            numeric_ratio = coerced.notna().mean()
            if numeric_ratio >= 0.8:
                bad_examples = series[coerced.isna()].dropna().head(1)
                example_val = str(bad_examples.iloc[0]) if not bad_examples.empty else ""
                self.quality_view.insert(
                    "",
                    tk.END,
                    values=("Possibly numeric stored as text", col, int((coerced.notna()).sum()), f"Example non-numeric: {example_val}"),
                )

        # 4) Leading/trailing spaces
        for col in obj_df.columns:
            series = obj_df[col].dropna().astype(str)
            stripped = series.str.strip()
            has_spaces = series != stripped
            cnt = int(has_spaces.sum())
            if cnt > 0:
                example_val = series[has_spaces].iloc[0]
                self.quality_view.insert(
                    "",
                    tk.END,
                    values=("Leading/trailing spaces", col, cnt, f"Example: '{example_val}'"),
                )

        # 5) Outliers: numeric columns, simple z-score threshold > 3
        num_df = df.select_dtypes(include=["number"]).apply(pd.to_numeric, errors="coerce")
        for col in num_df.columns:
            series = num_df[col].dropna()
            if series.empty:
                continue
            std = float(series.std(ddof=1) or 0.0)
            if std == 0:
                continue
            z = (series - series.mean()) / std
            outlier_mask = z.abs() > 3
            cnt = int(outlier_mask.sum())
            if cnt > 0:
                example_val = float(series[outlier_mask].iloc[0])
                self.quality_view.insert(
                    "",
                    tk.END,
                    values=("Outliers (|z| > 3)", col, cnt, f"Example: {example_val:.4g}"),
                )

        if not self.quality_view.get_children():
            self.quality_view.insert("", tk.END, values=("No major issues found", "", "", ""))

    def _populate_column_selectors(self, df: pd.DataFrame):
        cols = list(df.columns)
        self.x_combo.configure(values=cols)
        numeric_cols = list(df.select_dtypes(include=["number", "bool"]).columns)
        self.y_combo.configure(values=numeric_cols)
        # detect categorical columns (non-numeric) for feature engineering
        self._detect_categoricals(df)
        # Update ML target column selector
        if hasattr(self, 'ml_target_combo'):
            self.ml_target_combo.configure(values=cols)
        if cols:
            self.x_combo.set(cols[0])
        if numeric_cols:
            self.y_combo.set(numeric_cols[0])

    def _update_controls_state(self, disabled: bool):
        state = "disabled" if disabled else "normal"
        for child in self.toolbar.winfo_children():
            try:
                child.configure(state=state)
            except tk.TclError:
                pass
        children = self.toolbar.winfo_children()
        for i in (0, 1):
            if i < len(children):
                try:
                    children[i].configure(state="normal")
                except tk.TclError:
                    pass

    def update_plot(self):
        self.ax.clear()
        if self.df is None:
            self.canvas.draw()
            return
        self.plot_type.set(self.plot_type_option.get())
        x = self.x_combo.get()
        y = self.y_combo.get()
        plot = self.plot_type.get()
        # read customization values
        primary = self.color_primary.get() or "#3b82f6"
        secondary = self.color_secondary.get() or "#10b981"
        # fixed marker / line style (no extra controls in sidebar now)
        marker = self.marker_style.get()
        line = self.line_style.get()
        try:
            # reset aspect each draw so switching from pie (equal aspect) does not distort other charts
            self.ax.set_aspect("auto")
            # dark backgrounds
            self.fig.patch.set_facecolor(getattr(self, "_mpl_face", "#0f172a"))
            self.ax.set_facecolor(getattr(self, "_mpl_axes", "#111827"))
            # spine and text colors
            spine_color = getattr(self, "_mpl_spine", "#9ca3af")
            text_color = "#e5e7eb" if ctk.get_appearance_mode() == "Dark" else "#0f172a"
            for spine in self.ax.spines.values():
                spine.set_color(spine_color)
            self.ax.tick_params(colors=text_color)
            self.ax.title.set_color(text_color)
            self.ax.xaxis.label.set_color(text_color)
            self.ax.yaxis.label.set_color(text_color)
            if plot == "Pie":
                counts = self.df[x].value_counts(dropna=False)
                # apply optional sampling of categories
                max_cats = max(1, int(self.pie_max_categories.get() or 10))
                counts = counts.head(max_cats)
                # build color list: per-slice overrides, fallback to tab10 palette
                labels = [str(k) for k in counts.index]
                colors = []
                palette = list(mcolors.TABLEAU_COLORS.values())
                n = max(1, len(labels))
                for i, lab in enumerate(labels):
                    if lab in self.pie_colors:
                        colors.append(self.pie_colors[lab])
                    else:
                        colors.append(palette[i % len(palette)])
                wedges, texts, autotexts = self.ax.pie(
                    counts.values,
                    labels=labels,
                    autopct="%1.1f%%",
                    colors=colors,
                )
                # ensure labels / percentages are visible in dark & light
                for txt in list(texts) + list(autotexts):
                    txt.set_color(text_color)
                self.ax.set_title(f"Pie of {x}")
                # keep pie circular
                self.ax.set_aspect("equal")
            elif plot == "Histogram":
                if not y:
                    self.canvas.draw(); return
                series = pd.to_numeric(self.df[y], errors="coerce").dropna()
                series = self._apply_sampling_series(series)
                bins = max(1, int(self.hist_bins.get() or 20))
                # primary: bar fill, secondary: bar edges
                self.ax.hist(series.values, bins=bins, color=primary, edgecolor=secondary)
                self.ax.set_xlabel(y)
                self.ax.set_ylabel("Frequency")
                self.ax.set_title(self.title_text.get() or f"Histogram of {y}")
            elif plot == "Boxplot":
                if not y:
                    self.canvas.draw(); return
                series = pd.to_numeric(self.df[y], errors="coerce").dropna()
                # primary: box face, secondary: lines
                vert = (self.box_orientation.get() or "Vertical").lower() != "horizontal"
                self.ax.boxplot(
                    series.values,
                    vert=vert,
                    patch_artist=True,
                    boxprops=dict(facecolor=primary, edgecolor=secondary),
                    medianprops=dict(color=secondary),
                    whiskerprops=dict(color=secondary),
                    capprops=dict(color=secondary),
                )
                if vert:
                    self.ax.set_ylabel(y)
                    self.ax.set_xlabel("")
                else:
                    self.ax.set_xlabel(y)
                    self.ax.set_ylabel("")
                self.ax.set_title(self.title_text.get() or f"Boxplot of {y} ({'vertical' if vert else 'horizontal'})")
            elif plot == "Scatter":
                if not x or not y:
                    self.canvas.draw(); return
                data = self.df[[x, y]].dropna()
                data = self._apply_sampling_df(data)
                y_vals = pd.to_numeric(data[y], errors="coerce")
                x_series = data[x]
                if not pd.api.types.is_numeric_dtype(x_series):
                    cats = pd.Categorical(x_series)
                    x_vals = pd.Series(cats.codes)
                    self.ax.set_xticks(range(len(cats.categories)))
                    self.ax.set_xticklabels(cats.categories, rotation=45)
                else:
                    x_vals = pd.to_numeric(x_series, errors="coerce")
                mask = (~pd.isna(x_vals)) & (~pd.isna(y_vals))
                size = max(5, int(self.scatter_size.get() or 30))
                # primary: point face, secondary: outline
                self.ax.scatter(
                    pd.Series(x_vals)[mask],
                    pd.Series(y_vals)[mask],
                    s=size,
                    c=primary,
                    edgecolors=secondary,
                )
                self.ax.set_xlabel(self.xlabel_text.get() or x)
                self.ax.set_ylabel(self.ylabel_text.get() or y)
                self.ax.set_title(self.title_text.get() or f"Scatter: {y} vs {x}")
            else:
                if not x or not y:
                    self.canvas.draw()
                    return
                data = self.df[[x, y]].dropna()
                data = self._apply_sampling_df(data)
                grouped_obj = data.groupby(x)[y]
                agg = (self.aggregation_mode.get() or "Mean").lower()
                if agg == "sum":
                    grouped = grouped_obj.sum()
                    ylabel = f"Sum of {y}"
                elif agg == "count":
                    grouped = grouped_obj.count()
                    ylabel = f"Count of {y}"
                else:
                    grouped = grouped_obj.mean()
                    ylabel = f"Mean of {y}"
                grouped = grouped.sort_index().head(100)
                if plot == "Bar":
                    # primary: bar fill, secondary: bar edge
                    self.ax.bar(
                        grouped.index.astype(str),
                        grouped.values,
                        color=primary,
                        edgecolor=secondary,
                    )
                elif plot == "Line":
                    # primary: line, secondary: marker edge
                    self.ax.plot(
                        grouped.index.astype(str),
                        grouped.values,
                        marker=marker,
                        linestyle=line,
                        color=primary,
                        markeredgecolor=secondary,
                        markerfacecolor=primary,
                    )
                self.ax.set_xlabel(self.xlabel_text.get() or x)
                self.ax.set_ylabel(self.ylabel_text.get() or ylabel)
                self.ax.set_title(self.title_text.get() or f"{plot} chart: {y} by {x}")
                self.ax.tick_params(axis='x', rotation=45)
            # Grid toggle (explicit color/width to make it visible on dark theme)
            self.ax.grid(
                self.show_grid.get(),
                alpha=0.45,
                color="#555555",
                linewidth=0.6,
            )
            self.fig.tight_layout()
            self.canvas.draw()
            self.status.configure(text=f"Updated {plot} plot")
        except Exception as e:
            messagebox.showerror("Plot Error", str(e))

    def clean_data(self):
        """Apply a set of cleaning operations to the current dataframe."""
        if self.df is None:
            messagebox.showinfo("No data", "Please load data first.")
            return
        df = self.df.copy()

        # 1) Strip leading/trailing spaces in object columns
        obj_cols = df.select_dtypes(include="object").columns
        for col in obj_cols:
            df[col] = df[col].astype(str).str.strip()

        # 2) Convert numeric-like object columns to real numbers when safe
        for col in obj_cols:
            series = df[col]
            coerced = pd.to_numeric(series.str.replace(",", "").str.strip(), errors="coerce")
            if coerced.notna().mean() >= 0.8:
                df[col] = coerced

        # 3) Drop duplicate rows
        before = len(df)
        df = df.drop_duplicates()
        dup_removed = before - len(df)

        # 4) Optionally remove outliers in numeric columns
        outlier_removed = 0
        if self.remove_outliers.get():
            num_df = df.select_dtypes(include=["number"]).apply(pd.to_numeric, errors="coerce")
            if not num_df.empty:
                z = (num_df - num_df.mean()) / (num_df.std(ddof=1).replace(0, pd.NA))
                mask = (z.abs() > 3).any(axis=1)
                outlier_removed = int(mask.sum())
                df = df.loc[~mask]

        # 5) Remove rows with any missing values
        na_before = len(df)
        df = df.dropna(how="any")
        na_removed = na_before - len(df)

        # Update app with cleaned frame
        self._set_dataframe(df, source="Cleaned data")
        msg = f"Cleaned data. Removed {dup_removed} duplicates, {na_removed} rows with missing values"
        if self.remove_outliers.get():
            msg += f", {outlier_removed} outlier rows"
        self.status.configure(text=msg)

    def open_encoding_dialog(self):
        """Open a dialog to select which categorical columns to one-hot encode, with high-cardinality warning."""
        if self.df is None:
            messagebox.showinfo("No data", "Please load data first.")
            return
        if not self.categorical_cols:
            messagebox.showinfo("No categorical columns", "No categorical columns detected to encode.")
            return

        dialog = ctk.CTkToplevel(self)
        dialog.title("Select columns to one-hot encode")
        dialog.geometry("380x420")
        dialog.grab_set()

        info = ctk.CTkLabel(dialog, text=f"Detected {len(self.categorical_cols)} categorical columns.\nHigh-cardinality (>{self.high_card_threshold}) are unchecked.", justify="left", wraplength=350)
        info.pack(fill="x", padx=12, pady=(10, 6))

        list_frame = ctk.CTkScrollableFrame(dialog, width=340, height=280)
        list_frame.pack(fill="both", expand=True, padx=12, pady=6)

        self.encode_vars: list[tuple[str, tk.BooleanVar]] = []
        for col, uniq in self.categorical_info:
            var = tk.BooleanVar()
            default_on = uniq <= self.high_card_threshold
            var.set(default_on)
            label = f"{col} ({uniq})"
            if not default_on:
                label += " ⚠"
            chk = ctk.CTkCheckBox(list_frame, text=label, variable=var)
            chk.pack(anchor="w", pady=2)
            self.encode_vars.append((col, var))

        btn_row = ctk.CTkFrame(dialog)
        btn_row.pack(fill="x", padx=12, pady=10)
        ctk.CTkButton(btn_row, text="Cancel", command=dialog.destroy).pack(side="right", padx=4)
        ctk.CTkButton(btn_row, text="Encode selected", command=lambda: self._confirm_encode(dialog)).pack(side="right", padx=4)

    def _confirm_encode(self, dialog):
        selected = [col for col, var in getattr(self, "encode_vars", []) if var.get()]
        dialog.destroy()
        if not selected:
            messagebox.showinfo("Nothing selected", "Please select at least one column to encode.")
            return
        self._apply_one_hot(selected)

    def _apply_one_hot(self, cols: list[str]):
        """Apply pandas.get_dummies to selected columns and refresh views."""
        try:
            encoded = pd.get_dummies(self.df, columns=cols, drop_first=False, dummy_na=False)
            self._set_dataframe(encoded, source="One-hot encoded data")
            self.status.configure(text=f"Encoded {len(cols)} column(s) into {encoded.shape[1]} total features")
        except Exception as e:
            messagebox.showerror("Encoding Error", str(e))

    def export_stats(self):
        if self.df is None:
            messagebox.showinfo("No data", "Please load data first.")
            return
        path = filedialog.asksaveasfilename(title="Export Stats CSV", defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            numeric_df = self.df.select_dtypes(include=["number", "bool"]).apply(pd.to_numeric, errors="coerce")
            summary = pd.DataFrame({
                "Count": numeric_df.count(),
                "Mean": numeric_df.mean(numeric_only=True),
                "Median": numeric_df.median(numeric_only=True),
                "Std": numeric_df.std(numeric_only=True, ddof=1),
                "Min": numeric_df.min(numeric_only=True),
                "Max": numeric_df.max(numeric_only=True),
            })
            summary.to_csv(path, index=True)
            self.status.configure(text=f"Exported stats to {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    def export_plot(self):
        if self.df is None:
            messagebox.showinfo("No data", "Please load data first.")
            return
        path = filedialog.asksaveasfilename(title="Export Plot PNG", defaultextension=".png", filetypes=[("PNG", "*.png")])
        if not path:
            return
        try:
            self.fig.savefig(path, dpi=150)
            self.status.configure(text=f"Exported plot to {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    def export_report(self):
        if self.df is None:
            messagebox.showinfo("No data", "Please load data first.")
            return
        path = filedialog.asksaveasfilename(title="Export Report (TXT)", defaultextension=".txt", filetypes=[("Text", "*.txt")])
        if not path:
            return
        try:
            report = self._generate_report_text()
            with open(path, "w", encoding="utf-8") as f:
                f.write(report)
            png_path = os.path.splitext(path)[0] + "_plot.png"
            self.fig.savefig(png_path, dpi=150)
            self.status.configure(text=f"Exported report and plot")
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    def _generate_report_text(self) -> str:
        buffer = io.StringIO()
        buffer.write("Statical Project Report\n")
        buffer.write("=======================\n\n")
        buffer.write("Overview:\n")
        buffer.write("This application loads CSV/Excel data, displays it, computes descriptive statistics, and visualizes selected columns.\n\n")
        buffer.write("Data Info:\n")
        buffer.write(f"Rows: {len(self.df)}\nColumns: {len(self.df.columns)}\n\n")

        buffer.write("Column Types:\n")
        dtypes = self.df.dtypes
        for col, dt in dtypes.items():
            buffer.write(f" - {col}: {str(dt)}\n")
        buffer.write("\n")

        buffer.write("Descriptive Statistics (numeric columns):\n")
        numeric_df = self.df.select_dtypes(include=["number", "bool"]).apply(pd.to_numeric, errors="coerce")
        if not numeric_df.empty:
            summary = pd.DataFrame({
                "Count": numeric_df.count(),
                "Mean": numeric_df.mean(numeric_only=True),
                "Median": numeric_df.median(numeric_only=True),
                "Std": numeric_df.std(numeric_only=True, ddof=1),
                "Min": numeric_df.min(numeric_only=True),
                "Max": numeric_df.max(numeric_only=True),
            })
            buffer.write(summary.to_string())
            buffer.write("\n\n")
        else:
            buffer.write("No numeric columns found.\n\n")

        buffer.write("Current Visualization:\n")
        buffer.write(f"Type: {self.plot_type.get()}\n")
        buffer.write(f"X Column: {self.x_combo.get()}\n")
        buffer.write(f"Y Column: {self.y_combo.get()}\n")
        buffer.write("The corresponding plot image is saved alongside this report.\n\n")

        buffer.write("Implementation Notes:\n")
        buffer.write(" - Built with CustomTkinter for modern UI\n")
        buffer.write(" - Uses pandas for data import and statistics\n")
        buffer.write(" - Uses matplotlib for visualizations embedded in Tkinter\n")
        buffer.write(" - Supports exporting stats (CSV), plot (PNG), and a text report\n")

        return buffer.getvalue()

    def _fmt(self, val):
        if pd.isna(val):
            return ""
        try:
            return f"{float(val):.4g}"
        except Exception:
            return str(val)

    # --- helpers ---
    def _pick_color(self, tk_string_var: tk.StringVar):
        """Open a color chooser dialog and assign the chosen color (as hex) to the given StringVar."""
        # current color as default if valid, otherwise None
        initial = tk_string_var.get() or None
        color = colorchooser.askcolor(color=initial, title="Choose color")
        # color is ( (r,g,b), "#rrggbb" ) or (None, None) if cancelled
        if color and color[1]:
            tk_string_var.set(color[1])
            # immediately refresh plot so user sees effect
            self.update_plot()

    def _update_categorical_hint(self):
        """Update the hint label showing detected categorical columns."""
        if not self.categorical_cols:
            self.categorical_hint.set("Detected: (none)")
        else:
            preview = ", ".join(self.categorical_cols[:4])
            more = "" if len(self.categorical_cols) <= 4 else f" +{len(self.categorical_cols)-4} more"
            self.categorical_hint.set(f"Detected: {preview}{more}")

    def _detect_categoricals(self, df: pd.DataFrame):
        """Detect non-numeric columns and record unique counts for encoding choices."""
        cat_cols = list(df.select_dtypes(exclude="number").columns)
        self.categorical_cols = cat_cols
        self.categorical_info = []
        for col in cat_cols:
            uniq = df[col].nunique(dropna=True)
            self.categorical_info.append((col, int(uniq)))
        self._update_categorical_hint()

    def _open_pie_color_editor(self):
        """Open a dialog to customize individual pie-slice colors for the current X column."""
        if self.df is None:
            messagebox.showinfo("No data", "Please load data first.")
            return
        x = self.x_combo.get()
        if not x or x not in self.df.columns:
            messagebox.showinfo("No X column", "Please choose a categorical X column first.")
            return

        counts = self.df[x].value_counts(dropna=False)
        max_cats = max(1, int(self.pie_max_categories.get() or 10))
        counts = counts.head(max_cats)
        labels = [str(k) for k in counts.index]

        dlg = ctk.CTkToplevel(self)
        dlg.title("Pie slice colors")
        dlg.geometry("360x420")
        dlg.grab_set()

        ctk.CTkLabel(dlg, text=f"Slice colors for {x}", wraplength=320).pack(fill="x", padx=10, pady=(10, 4))

        frame = ctk.CTkScrollableFrame(dlg, width=320, height=320)
        frame.pack(fill="both", expand=True, padx=10, pady=6)

        def make_row(label: str):
            row = ctk.CTkFrame(frame)
            row.pack(fill="x", pady=3)
            ctk.CTkLabel(row, text=label, width=180, anchor="w").pack(side="left", padx=(2, 6))

            current = self.pie_colors.get(label, self.color_primary.get() or "#3b82f6")

            def pick():
                color = colorchooser.askcolor(color=current, title=f"Color for {label}")
                if color and color[1]:
                    self.pie_colors[label] = color[1]
                    btn.configure(fg_color=color[1])
                    self.update_plot()

            btn = ctk.CTkButton(row, text="", width=40, fg_color=current, command=pick)
            btn.pack(side="left")

        for lab in labels:
            make_row(lab)

        ctk.CTkButton(dlg, text="Close", command=dlg.destroy).pack(pady=8)

    # --- chart options helpers ---
    def _on_plot_type_change(self, *_):
        plot = self.plot_type_option.get()
        self._build_chart_options_ui(plot)
        self._update_appearance_controls(plot)
        self.update_plot()

    def _build_chart_options_ui(self, plot: str):
        """Rebuild the dynamic options section based on selected chart type."""
        for child in self.chart_options_frame.winfo_children():
            child.destroy()

        ctk.CTkLabel(self.chart_options_frame, text=f"{plot} options").pack(anchor="w", pady=(0, 4))

        if plot in ("Bar", "Line"):
            ctk.CTkLabel(self.chart_options_frame, text="Aggregation").pack(anchor="w")
            ctk.CTkOptionMenu(
                self.chart_options_frame,
                variable=self.aggregation_mode,
                values=["Mean", "Sum", "Count"],
                command=lambda *_: self.update_plot(),
            ).pack(fill="x", pady=2)
        elif plot == "Histogram":
            ctk.CTkLabel(self.chart_options_frame, text="Bins").pack(anchor="w")
            ctk.CTkEntry(self.chart_options_frame, textvariable=self.hist_bins).pack(fill="x", pady=2)
        elif plot == "Boxplot":
            ctk.CTkLabel(self.chart_options_frame, text="Orientation").pack(anchor="w")
            ctk.CTkOptionMenu(
                self.chart_options_frame,
                variable=self.box_orientation,
                values=["Vertical", "Horizontal"],
                command=lambda *_: self.update_plot(),
            ).pack(fill="x", pady=2)
        elif plot == "Scatter":
            ctk.CTkLabel(self.chart_options_frame, text="Point size").pack(anchor="w")
            ctk.CTkEntry(self.chart_options_frame, textvariable=self.scatter_size).pack(fill="x", pady=2)
        elif plot == "Pie":
            ctk.CTkLabel(self.chart_options_frame, text="Max categories").pack(anchor="w")
            ctk.CTkEntry(self.chart_options_frame, textvariable=self.pie_max_categories).pack(fill="x", pady=2)
            ctk.CTkButton(
                self.chart_options_frame,
                text="Edit slice colors",
                command=self._open_pie_color_editor,
            ).pack(fill="x", pady=(6, 0))
            ctk.CTkLabel(self.chart_options_frame, text="Falls back to gradient between primary & secondary.").pack(anchor="w", pady=(4, 0))
        else:
            ctk.CTkLabel(self.chart_options_frame, text="No extra options").pack(anchor="w")

    def _update_appearance_controls(self, plot: str):
        """Adjust which appearance controls are visible and what they mean for each chart type."""
        p = plot.lower()

        # Decide visibility and meaning per chart
        if p == "pie":
            # Pie uses per-slice editor; primary/secondary are not needed
            use_primary = False
            use_secondary = False
            self.primary_label.configure(text="Primary Color")
            self.secondary_label.configure(text="Secondary Color")
        elif p in ("bar", "line"):
            use_primary = True   # bar fill / line color
            use_secondary = True # bar edge / marker edge
            self.primary_label.configure(text="Primary Color (fill / line)")
            self.secondary_label.configure(text="Secondary Color (edges / markers)")
        elif p in ("histogram", "boxplot", "scatter"):
            use_primary = True   # bars / boxes / points
            use_secondary = True # edges / outlines
            self.primary_label.configure(text="Primary Color (bars / boxes / points)")
            self.secondary_label.configure(text="Secondary Color (edges / outlines)")
        else:
            use_primary = True
            use_secondary = False
            self.primary_label.configure(text="Primary Color")
            self.secondary_label.configure(text="Secondary Color")

        # Show/hide primary controls
        widgets_primary = [self.primary_label, self.primary_row]
        if use_primary:
            for w in widgets_primary:
                if not w.winfo_manager():
                    if w is self.primary_label:
                        w.pack(anchor="w", padx=12)
                    else:
                        w.pack(fill="x", padx=12, pady=4)
        else:
            for w in widgets_primary:
                if w.winfo_manager():
                    w.pack_forget()

        # Show/hide secondary controls
        widgets_secondary = [self.secondary_label, self.secondary_row]
        if use_secondary:
            for w in widgets_secondary:
                if not w.winfo_manager():
                    if w is self.secondary_label:
                        w.pack(anchor="w", padx=12)
                    else:
                        w.pack(fill="x", padx=12, pady=4)
        else:
            for w in widgets_secondary:
                if w.winfo_manager():
                    w.pack_forget()

        # Grid switch: hide for pie, show otherwise
        use_grid = p != "pie"
        if use_grid:
            if not self.grid_switch.winfo_manager():
                self.grid_switch.pack(anchor="w", padx=12, pady=6)
        else:
            if self.grid_switch.winfo_manager():
                self.grid_switch.pack_forget()

    def _apply_sampling_df(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply row sampling according to sidebar selection."""
        mode = (self.sample_mode.get() or "All rows").lower()
        if "random" in mode and len(data) > 0:
            n = min(1000, len(data))
            return data.sample(n=n, random_state=None)
        return data

    def _apply_sampling_series(self, series: pd.Series) -> pd.Series:
        mode = (self.sample_mode.get() or "All rows").lower()
        if "random" in mode and len(series) > 0:
            n = min(1000, len(series))
            return series.sample(n=n, random_state=None)
        return series

    # ==================== ML METHODS ====================
    
    def _apply_ml_theme(self):
        """Apply current theme to ML matplotlib figure."""
        # Use light theme for ML plots for better visibility
        face_color = '#ffffff'
        axes_color = '#f8f8f8'
        text_color = '#1f2937'
        spine_color = '#d1d5db'
        grid_color = '#e5e7eb'
        
        # Apply to figure and axes
        self.ml_fig.patch.set_facecolor(face_color)
        self.ml_ax.set_facecolor(axes_color)
        
        # Set text colors
        self.ml_ax.tick_params(colors=text_color, which='both', labelsize=9)
        self.ml_ax.xaxis.label.set_color(text_color)
        self.ml_ax.yaxis.label.set_color(text_color)
        self.ml_ax.title.set_color(text_color)
        
        # Set spine colors
        for spine in self.ml_ax.spines.values():
            spine.set_edgecolor(spine_color)
            spine.set_linewidth(1)
        
        # Grid styling
        self.ml_ax.grid(True, alpha=0.3, color=grid_color, linestyle='-', linewidth=0.8)
        
        # Legend styling if present
        legend = self.ml_ax.get_legend()
        if legend:
            legend.get_frame().set_facecolor(face_color)
            legend.get_frame().set_edgecolor(spine_color)
            for text in legend.get_texts():
                text.set_color(text_color)
    
    def train_ml_model(self):
        """Main ML training function - auto-detects best model and trains it."""
        if self.df is None:
            messagebox.showwarning("No Data", "Please load data first.")
            return
        
        target_col = self.ml_target_col.get()
        if not target_col:
            messagebox.showwarning("No Target", "Please select a target column to predict.")
            return
        
        if target_col not in self.df.columns:
            messagebox.showerror("Error", f"Column '{target_col}' not found in data.")
            return
        
        try:
            # Prepare data
            df = self.df.dropna()  # Remove missing values for ML
            if len(df) < 10:
                messagebox.showerror("Insufficient Data", "Need at least 10 rows without missing values.")
                return
            
            model_type = self.ml_model_type.get()
            
            # Auto-detect if needed
            if model_type == "Auto-detect":
                model_type = self._auto_detect_model_type(df, target_col)
                self.status.configure(text=f"Auto-detected model type: {model_type}")
            
            # Train based on type
            if model_type == "Clustering":
                self._train_clustering(df)
            elif model_type in ["Linear Regression", "Logistic Regression", "Classification"]:
                self._train_supervised(df, target_col, model_type)
            else:
                messagebox.showerror("Error", f"Unknown model type: {model_type}")
                
        except Exception as e:
            messagebox.showerror("ML Error", f"Error training model:\n{str(e)}")
            self.status.configure(text=f"ML Error: {str(e)}")
    
    def _auto_detect_model_type(self, df: pd.DataFrame, target_col: str) -> str:
        """Automatically detect the best model type based on data characteristics."""
        target = df[target_col]
        
        # Check if target is numeric
        is_numeric = pd.api.types.is_numeric_dtype(target)
        
        if not is_numeric:
            # Categorical target -> Classification
            unique_count = target.nunique()
            if unique_count == 2:
                return "Logistic Regression"
            else:
                return "Classification"
        else:
            # Numeric target -> check if it's continuous or discrete
            unique_count = target.nunique()
            total_count = len(target)
            
            # If unique values < 10 and represents < 20% of data -> classification
            if unique_count < 10 and (unique_count / total_count) < 0.2:
                if unique_count == 2:
                    return "Logistic Regression"
                else:
                    return "Classification"
            else:
                # Continuous numeric -> Regression
                return "Linear Regression"
    
    def _train_supervised(self, df: pd.DataFrame, target_col: str, model_type: str):
        """Train supervised learning models (regression or classification)."""
        # Separate features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Encode categorical features
        X_processed = X.copy()
        label_encoders = {}
        for col in X_processed.columns:
            if X_processed[col].dtype == 'object':
                le = LabelEncoder()
                X_processed[col] = le.fit_transform(X_processed[col].astype(str))
                label_encoders[col] = le
        
        # Encode target if categorical
        y_processed = y.copy()
        target_encoder = None
        if y_processed.dtype == 'object':
            target_encoder = LabelEncoder()
            y_processed = target_encoder.fit_transform(y_processed.astype(str))
        
        # Split data
        test_size = self.ml_test_size.get() / 100
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y_processed, test_size=test_size, random_state=42
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Select and train model
        if model_type == "Linear Regression":
            model = LinearRegression()
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            # Metrics
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            
            results_text = f"Model: Linear Regression\n"
            results_text += f"Training samples: {len(X_train)}\n"
            results_text += f"Test samples: {len(X_test)}\n\n"
            results_text += f"R² Score: {r2:.4f}\n"
            results_text += f"RMSE: {rmse:.4f}\n"
            results_text += f"MAE: {mae:.4f}\n\n"
            results_text += f"Interpretation:\n"
            results_text += f"- R² closer to 1 is better\n"
            results_text += f"- Lower RMSE/MAE is better\n"
            
            # Visualization: Actual vs Predicted
            self.ml_ax.clear()
            self.ml_ax.scatter(y_test, y_pred, alpha=0.6, color=self.color_primary.get() or '#3b82f6')
            self.ml_ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                           'r--', lw=2, label='Perfect Prediction')
            self.ml_ax.set_xlabel('Actual Values', fontsize=11)
            self.ml_ax.set_ylabel('Predicted Values', fontsize=11)
            self.ml_ax.set_title(f'Linear Regression: R² = {r2:.4f}', fontsize=13, fontweight='bold')
            self.ml_ax.legend()
            self._apply_ml_theme()
            
        elif model_type == "Logistic Regression":
            model = LogisticRegression(max_iter=1000, random_state=42)
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            # Metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            cm = confusion_matrix(y_test, y_pred)
            
            results_text = f"Model: Logistic Regression\n"
            results_text += f"Training samples: {len(X_train)}\n"
            results_text += f"Test samples: {len(X_test)}\n\n"
            results_text += f"Accuracy: {acc:.4f}\n"
            results_text += f"Precision: {prec:.4f}\n"
            results_text += f"Recall: {rec:.4f}\n"
            results_text += f"F1-Score: {f1:.4f}\n\n"
            results_text += f"Confusion Matrix:\n{cm}\n"
            
            # Visualization: Confusion Matrix
            self.ml_ax.clear()
            im = self.ml_ax.imshow(cm, cmap='Blues', aspect='auto')
            self.ml_ax.set_xticks(np.arange(cm.shape[1]))
            self.ml_ax.set_yticks(np.arange(cm.shape[0]))
            self.ml_ax.set_xlabel('Predicted', fontsize=11)
            self.ml_ax.set_ylabel('Actual', fontsize=11)
            self.ml_ax.set_title(f'Confusion Matrix - Accuracy: {acc:.4f}', fontsize=13, fontweight='bold')
            
            # Add text annotations
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    self.ml_ax.text(j, i, str(cm[i, j]), ha='center', va='center', 
                                   color='white' if cm[i, j] > cm.max()/2 else 'black', fontsize=12, fontweight='bold')
            
            self._apply_ml_theme()
            self.ml_fig.colorbar(im, ax=self.ml_ax)
            
        elif model_type == "Classification":
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            # Metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            results_text = f"Model: Random Forest Classifier\n"
            results_text += f"Training samples: {len(X_train)}\n"
            results_text += f"Test samples: {len(X_test)}\n\n"
            results_text += f"Accuracy: {acc:.4f}\n"
            results_text += f"Precision: {prec:.4f}\n"
            results_text += f"Recall: {rec:.4f}\n"
            results_text += f"F1-Score: {f1:.4f}\n\n"
            
            # Feature importance
            importances = model.feature_importances_
            feature_names = X.columns
            top_n = min(10, len(feature_names))
            indices = np.argsort(importances)[-top_n:]
            
            results_text += f"Top {top_n} Important Features:\n"
            for idx in reversed(indices):
                results_text += f"  {feature_names[idx]}: {importances[idx]:.4f}\n"
            
            # Visualization: Feature Importance
            self.ml_ax.clear()
            self.ml_ax.barh(range(top_n), importances[indices], color=self.color_primary.get() or '#3b82f6')
            self.ml_ax.set_yticks(range(top_n))
            self.ml_ax.set_yticklabels([feature_names[i] for i in indices])
            self.ml_ax.set_xlabel('Importance', fontsize=11)
            self.ml_ax.set_title(f'Feature Importance - Accuracy: {acc:.4f}', fontsize=13, fontweight='bold')
            self._apply_ml_theme()
        
        # Update results display
        self.ml_results_text.delete("1.0", tk.END)
        self.ml_results_text.insert("1.0", results_text)
        
        self.ml_canvas.draw()
        self.ml_model = model
        self.status.configure(text=f"Model trained successfully: {model_type}")
    
    def _train_clustering(self, df: pd.DataFrame):
        """Train unsupervised clustering model."""
        # Use only numeric columns
        X = df.select_dtypes(include=[np.number])
        
        if X.empty:
            messagebox.showerror("No Numeric Data", "Clustering requires numeric columns.")
            return
        
        if len(X.columns) < 2:
            messagebox.showwarning("Insufficient Features", "Clustering works best with 2+ numeric features.")
        
        # Remove any remaining NaN
        X = X.dropna()
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Determine optimal number of clusters (2-10)
        max_clusters = min(10, len(X) // 5)
        if max_clusters < 2:
            max_clusters = 2
        
        best_k = 3
        best_score = -1
        
        for k in range(2, max_clusters + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_scaled)
            score = silhouette_score(X_scaled, labels)
            if score > best_score:
                best_score = score
                best_k = k
        
        # Train final model with best k
        model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)
        
        # Metrics
        sil_score = silhouette_score(X_scaled, labels)
        inertia = model.inertia_
        
        results_text = f"Model: K-Means Clustering\n"
        results_text += f"Samples: {len(X)}\n"
        results_text += f"Features: {len(X.columns)}\n\n"
        results_text += f"Optimal Clusters: {best_k}\n"
        results_text += f"Silhouette Score: {sil_score:.4f}\n"
        results_text += f"Inertia: {inertia:.2f}\n\n"
        results_text += f"Cluster Distribution:\n"
        unique, counts = np.unique(labels, return_counts=True)
        for cluster, count in zip(unique, counts):
            results_text += f"  Cluster {cluster}: {count} samples\n"
        results_text += f"\nInterpretation:\n"
        results_text += f"- Silhouette score [-1, 1]\n"
        results_text += f"- Closer to 1 = better clusters\n"
        
        # Visualization: 2D scatter of first 2 PCA components
        self.ml_ax.clear()
        
        if X_scaled.shape[1] >= 2:
            # Use first two features or PCA
            x_plot = X_scaled[:, 0]
            y_plot = X_scaled[:, 1]
            xlabel = X.columns[0]
            ylabel = X.columns[1]
        else:
            x_plot = X_scaled[:, 0]
            y_plot = np.zeros_like(x_plot)
            xlabel = X.columns[0]
            ylabel = "Cluster"
        
        scatter = self.ml_ax.scatter(x_plot, y_plot, c=labels, cmap='viridis', 
                                    alpha=0.6, s=50, edgecolors='k', linewidth=0.5)
        
        # Plot centroids
        if X_scaled.shape[1] >= 2:
            centers = model.cluster_centers_[:, :2]
        else:
            centers = np.column_stack([model.cluster_centers_[:, 0], np.zeros(best_k)])
        
        self.ml_ax.scatter(centers[:, 0], centers[:, 1], c='red', marker='X', 
                          s=200, edgecolors='k', linewidth=2, label='Centroids')
        
        self.ml_ax.set_xlabel(xlabel, fontsize=11)
        self.ml_ax.set_ylabel(ylabel, fontsize=11)
        self.ml_ax.set_title(f'K-Means Clustering (k={best_k}) - Silhouette: {sil_score:.4f}', 
                            fontsize=13, fontweight='bold')
        self.ml_ax.legend()
        
        # Apply theme and add colorbar
        self._apply_ml_theme()
        self.ml_fig.colorbar(scatter, ax=self.ml_ax, label='Cluster')
        
        # Update results display
        self.ml_results_text.delete("1.0", tk.END)
        self.ml_results_text.insert("1.0", results_text)
        
        self.ml_canvas.draw()
        self.ml_model = model
        self.status.configure(text=f"Clustering model trained: {best_k} clusters")

    def _on_table_zoom(self, event):
        """Handle Ctrl+Scroll zoom for the data table."""
        # event.delta is positive for scroll up, negative for scroll down
        if event.delta > 0:
            self.table_zoom_level = min(5, self.table_zoom_level + 1)
        else:
            self.table_zoom_level = max(-5, self.table_zoom_level - 1)
        
        # Calculate new row height
        new_height = self.base_row_height + (self.table_zoom_level * 4)
        
        # Update the treeview style
        import tkinter.ttk as ttk
        style = ttk.Style()
        style.configure("Themed.Treeview", rowheight=new_height)
        
        # Update font size for headings and cells
        base_font_size = 10
        new_font_size = base_font_size + self.table_zoom_level
        
        style.configure("Themed.Treeview", font=("Segoe UI", new_font_size))
        style.configure("Themed.Treeview.Heading", font=("Segoe UI", new_font_size, "bold"))
        
        return "break"  # Prevent default scroll behavior


def main():
    app = DataApp()
    app.mainloop()


if __name__ == "__main__":
    main()
