import os
import json
import random
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import torch

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

class TkinterLoggerCallback(tf.keras.callbacks.Callback):
    def __init__(self, log_func, progress_var, total_epochs, root):
        super().__init__()
        self.log_func = log_func
        self.progress_var = progress_var
        self.total_epochs = total_epochs
        self.root = root

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        msg = (
            f"Epoch {epoch + 1:02d}/{self.total_epochs:02d}  |  "
            f"Loss: {logs.get('loss', 0):.4f}  |  "
            f"Acc: {logs.get('accuracy', 0)*100:.2f}%  |  "
            f"Val Loss: {logs.get('val_loss', 0):.4f}  |  "
            f"Val Acc: {logs.get('val_accuracy', 0)*100:.2f}%"
        )
        self.log_func(msg)
        progress = ((epoch + 1) / self.total_epochs) * 100
        self.root.after(0, lambda: self.progress_var.set(progress))

class CustomCNNStudio:
    def __init__(self, root):
        self.root = root
        self.root.title("DeepVision Studio - Custom Sequential CNN Builder")
        self.root.geometry("1340x880")
        self.root.configure(bg="#0F111A")

        self.train_dir = ""
        self.val_dir = ""
        self.save_dir = os.path.join(os.getcwd(), "saved_models")
        self.selected_classes = []
        self.image_refs = []
        self.layer_configs = []

        self.setup_styles()
        self.setup_ui()

    def setup_styles(self):
        self.style = ttk.Style()
        self.style.theme_use("clam")

        bg_dark = "#0F111A"
        card_bg = "#181B28"
        accent = "#00E676"
        accent_hover = "#00C853"
        secondary = "#2979FF"
        text_main = "#E2E8F0"
        text_muted = "#94A3B8"

        self.style.configure("TFrame", background=bg_dark)
        self.style.configure("Card.TFrame", background=card_bg, relief="flat")
        self.style.configure("SubCard.TFrame", background="#212536", relief="flat")
        self.style.configure("TLabel", background=bg_dark, foreground=text_main, font=("Segoe UI", 10))
        self.style.configure("Card.TLabel", background=card_bg, foreground=text_main, font=("Segoe UI", 10))
        self.style.configure("Muted.TLabel", background=card_bg, foreground=text_muted, font=("Segoe UI", 9))
        self.style.configure("Header.TLabel", background=bg_dark, foreground=accent, font=("Segoe UI", 18, "bold"))
        self.style.configure("Section.TLabel", background=card_bg, foreground="#FFFFFF", font=("Segoe UI", 11, "bold"))

        self.style.configure("Accent.TButton", background=accent, foreground="#0F111A", font=("Segoe UI", 10, "bold"), padding=8)
        self.style.map("Accent.TButton", background=[("active", accent_hover), ("disabled", "#334155")])

        self.style.configure("Blue.TButton", background=secondary, foreground="#FFFFFF", font=("Segoe UI", 9, "bold"), padding=6)
        self.style.map("Blue.TButton", background=[("active", "#1565C0")])

        self.style.configure("Danger.TButton", background="#FF5252", foreground="#FFFFFF", font=("Segoe UI", 9, "bold"), padding=6)
        self.style.map("Danger.TButton", background=[("active", "#D50000")])

        self.style.configure("Horizontal.TProgressbar", troughcolor="#212536", background=accent, thickness=16)

        self.style.configure("TCombobox", fieldbackground="#212536", background="#2979FF", foreground="#FFFFFF", arrowcolor="#FFFFFF")
        self.style.map("TCombobox", fieldbackground=[("readonly", "#212536")], selectbackground=[("readonly", "#2979FF")])

    def setup_ui(self):
        main_container = ttk.Frame(self.root, padding=16)
        main_container.pack(fill=tk.BOTH, expand=True)

        header_frame = ttk.Frame(main_container)
        header_frame.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(header_frame, text="⚡ DeepVision Studio — Custom Sequential CNN Architect", style="Header.TLabel").pack(side=tk.LEFT)
        self.status_badge = tk.Label(
            header_frame, text="● IDLE", bg="#1E293B", fg="#FBBF24",
            font=("Segoe UI", 9, "bold"), padx=12, pady=4
        )
        self.status_badge.pack(side=tk.RIGHT)

        top_row = ttk.Frame(main_container)
        top_row.pack(fill=tk.X, pady=(0, 12))

        folder_card = ttk.Frame(top_row, style="Card.TFrame", padding=14)
        folder_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        ttk.Label(folder_card, text="1. Dataset Directories", style="Section.TLabel").pack(anchor="w", pady=(0, 10))

        train_row = ttk.Frame(folder_card, style="Card.TFrame")
        train_row.pack(fill=tk.X, pady=4)
        ttk.Button(train_row, text="📁 Select Train Folder", style="Blue.TButton", command=self.select_train_dir).pack(side=tk.LEFT)
        self.train_path_lbl = ttk.Label(train_row, text="No folder selected...", style="Muted.TLabel")
        self.train_path_lbl.pack(side=tk.LEFT, padx=10)

        val_row = ttk.Frame(folder_card, style="Card.TFrame")
        val_row.pack(fill=tk.X, pady=4)
        ttk.Button(val_row, text="📁 Select Valid Folder", style="Blue.TButton", command=self.select_val_dir).pack(side=tk.LEFT)
        self.val_path_lbl = ttk.Label(val_row, text="No folder selected...", style="Muted.TLabel")
        self.val_path_lbl.pack(side=tk.LEFT, padx=10)

        class_row = ttk.Frame(folder_card, style="Card.TFrame")
        class_row.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(class_row, text="Max Classes to Load:", style="Card.TLabel").pack(side=tk.LEFT)
        self.max_class_var = tk.IntVar(value=5)
        ttk.Spinbox(class_row, from_=2, to=50, textvariable=self.max_class_var, width=6, font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=8)
        ttk.Button(class_row, text="👁 Load & Preview Samples", style="Accent.TButton", command=self.load_and_preview).pack(side=tk.RIGHT)

        preview_card = ttk.Frame(top_row, style="Card.TFrame", padding=14)
        preview_card.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(8, 0))
        ttk.Label(preview_card, text="2. Dataset Sample Preview (2 Images / Class)", style="Section.TLabel").pack(anchor="w", pady=(0, 8))

        self.canvas_preview = tk.Canvas(preview_card, bg="#181B28", height=195, highlightthickness=0)
        self.h_scroll = ttk.Scrollbar(preview_card, orient=tk.HORIZONTAL, command=self.canvas_preview.xview)
        self.canvas_preview.configure(xscrollcommand=self.h_scroll.set)

        self.grid_frame = ttk.Frame(self.canvas_preview, style="Card.TFrame")
        self.canvas_preview.create_window((0, 0), window=self.grid_frame, anchor="nw")
        self.grid_frame.bind("<Configure>", lambda e: self.canvas_preview.configure(scrollregion=self.canvas_preview.bbox("all")))

        self.canvas_preview.pack(fill=tk.X, expand=True)
        self.h_scroll.pack(fill=tk.X)

        mid_row = ttk.Frame(main_container)
        mid_row.pack(fill=tk.BOTH, expand=True, pady=(0, 12))

        builder_card = ttk.Frame(mid_row, style="Card.TFrame", padding=14)
        builder_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        ttk.Label(builder_card, text="3. Sequential Architecture & Weight Initializer Builder", style="Section.TLabel").pack(anchor="w", pady=(0, 10))

        ctrl_grid = ttk.Frame(builder_card, style="Card.TFrame")
        ctrl_grid.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(ctrl_grid, text="Layer Type:", style="Card.TLabel").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.layer_type_var = tk.StringVar(value="Conv2D")
        self.layer_cb = ttk.Combobox(
            ctrl_grid, textvariable=self.layer_type_var, state="readonly", width=18,
            values=["Conv2D", "MaxPooling2D", "BatchNormalization", "Flatten", "GlobalAveragePooling2D", "Dense", "Dropout"]
        )
        self.layer_cb.grid(row=0, column=1, padx=4, pady=4)
        self.layer_cb.bind("<<ComboboxSelected>>", self.on_layer_type_change)

        ttk.Label(ctrl_grid, text="Units / Filters / Rate:", style="Card.TLabel").grid(row=0, column=2, sticky="w", padx=4, pady=4)
        self.param_var = tk.StringVar(value="32")
        self.param_entry = tk.Entry(ctrl_grid, textvariable=self.param_var, width=10, bg="#212536", fg="#FFFFFF", insertbackground="#FFFFFF", relief="flat", font=("Segoe UI", 10))
        self.param_entry.grid(row=0, column=3, padx=4, pady=4)

        ttk.Label(ctrl_grid, text="Activation:", style="Card.TLabel").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        self.act_var = tk.StringVar(value="relu")
        self.act_cb = ttk.Combobox(
            ctrl_grid, textvariable=self.act_var, state="readonly", width=18,
            values=["relu", "leaky_relu", "elu", "swish", "tanh", "sigmoid", "none"]
        )
        self.act_cb.grid(row=1, column=1, padx=4, pady=4)

        ttk.Label(ctrl_grid, text="Kernel Weight Init:", style="Card.TLabel").grid(row=1, column=2, sticky="w", padx=4, pady=4)
        self.weight_var = tk.StringVar(value="he_normal")
        self.weight_cb = ttk.Combobox(
            ctrl_grid, textvariable=self.weight_var, state="readonly", width=18,
            values=["he_normal", "he_uniform", "glorot_uniform", "glorot_normal", "lecun_normal", "random_normal", "ones", "zeros"]
        )
        self.weight_cb.grid(row=1, column=3, padx=4, pady=4)

        btn_layer_row = ttk.Frame(builder_card, style="Card.TFrame")
        btn_layer_row.pack(fill=tk.X, pady=6)
        ttk.Button(btn_layer_row, text="➕ Add Layer", style="Blue.TButton", command=self.add_layer).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_layer_row, text="⬆ Move Up", style="Blue.TButton", command=self.move_layer_up).pack(side=tk.LEFT, padx=6)
        ttk.Button(btn_layer_row, text="⬇ Move Down", style="Blue.TButton", command=self.move_layer_down).pack(side=tk.LEFT, padx=6)
        ttk.Button(btn_layer_row, text="🗑 Remove", style="Danger.TButton", command=self.remove_layer).pack(side=tk.LEFT, padx=6)
        ttk.Button(btn_layer_row, text="✨ Load Preset CNN", style="Blue.TButton", command=self.load_default_architecture).pack(side=tk.RIGHT)

        list_frame = ttk.Frame(builder_card, style="Card.TFrame")
        list_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

        self.arch_listbox = tk.Listbox(
            list_frame, bg="#0D0F17", fg="#38BDF8", selectbackground="#2979FF", selectforeground="#FFFFFF",
            font=("Consolas", 10), relief="flat", borderwidth=0, height=11
        )
        self.arch_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        arch_scroll = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.arch_listbox.yview)
        arch_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.arch_listbox.config(yscrollcommand=arch_scroll.set)

        right_panel = ttk.Frame(mid_row)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(8, 0))

        hyper_card = ttk.Frame(right_panel, style="Card.TFrame", padding=14)
        hyper_card.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(hyper_card, text="4. Training, Optimizer & Export Configuration", style="Section.TLabel").pack(anchor="w", pady=(0, 8))

        hp_grid = ttk.Frame(hyper_card, style="Card.TFrame")
        hp_grid.pack(fill=tk.X)

        ttk.Label(hp_grid, text="Optimizer:", style="Card.TLabel").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.opt_var = tk.StringVar(value="Adam")
        ttk.Combobox(hp_grid, textvariable=self.opt_var, state="readonly", width=13, values=["Adam", "SGD", "RMSprop", "AdamW"]).grid(row=0, column=1, padx=4, pady=4)

        ttk.Label(hp_grid, text="Learning Rate:", style="Card.TLabel").grid(row=0, column=2, sticky="w", padx=4, pady=4)
        self.lr_var = tk.StringVar(value="0.001")
        tk.Entry(hp_grid, textvariable=self.lr_var, width=10, bg="#212536", fg="#FFFFFF", insertbackground="#FFFFFF", relief="flat", font=("Segoe UI", 10)).grid(row=0, column=3, padx=4, pady=4)

        ttk.Label(hp_grid, text="Epochs:", style="Card.TLabel").grid(row=0, column=4, sticky="w", padx=4, pady=4)
        self.epochs_var = tk.IntVar(value=10)
        ttk.Spinbox(hp_grid, from_=1, to=200, textvariable=self.epochs_var, width=6, font=("Segoe UI", 10)).grid(row=0, column=5, padx=4, pady=4)

        ttk.Label(hp_grid, text="Pretrained Weights (.h5/.keras):", style="Card.TLabel").grid(row=1, column=0, columnspan=2, sticky="w", padx=4, pady=4)
        self.weights_file_var = tk.StringVar(value="")
        tk.Entry(hp_grid, textvariable=self.weights_file_var, width=24, bg="#212536", fg="#94A3B8", relief="flat", font=("Segoe UI", 9)).grid(row=1, column=2, columnspan=2, padx=4, pady=4)
        ttk.Button(hp_grid, text="Browse", style="Blue.TButton", command=self.select_weights_file).grid(row=1, column=4, padx=4, pady=4)
        ttk.Button(hp_grid, text="Clear", style="Danger.TButton", command=lambda: self.weights_file_var.set("")).grid(row=1, column=5, padx=4, pady=4)

        ttk.Label(hp_grid, text="Export Folder (JSON/H5/PT):", style="Card.TLabel").grid(row=2, column=0, columnspan=2, sticky="w", padx=4, pady=4)
        self.save_dir_var = tk.StringVar(value=self.save_dir)
        tk.Entry(hp_grid, textvariable=self.save_dir_var, width=24, bg="#212536", fg="#00E676", relief="flat", font=("Segoe UI", 9)).grid(row=2, column=2, columnspan=2, padx=4, pady=4)
        ttk.Button(hp_grid, text="Output Dir", style="Blue.TButton", command=self.select_save_dir).grid(row=2, column=4, columnspan=2, sticky="ew", padx=4, pady=4)

        action_bar = ttk.Frame(hyper_card, style="Card.TFrame")
        action_bar.pack(fill=tk.X, pady=(8, 0))
        self.train_btn = ttk.Button(action_bar, text="🚀 Build, Train & Export (JSON + H5 + PT)", style="Accent.TButton", command=self.start_training)
        self.train_btn.pack(side=tk.LEFT, padx=(0, 12))

        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(action_bar, variable=self.progress_var, maximum=100, style="Horizontal.TProgressbar")
        self.progress_bar.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        log_card = ttk.Frame(right_panel, style="Card.TFrame", padding=14)
        log_card.pack(fill=tk.BOTH, expand=True)
        ttk.Label(log_card, text="5. Live Training & Multi-Format Export Console", style="Section.TLabel").pack(anchor="w", pady=(0, 6))

        self.log_box = scrolledtext.ScrolledText(
            log_card, bg="#090B10", fg="#00E676", font=("Consolas", 10),
            insertbackground="#FFFFFF", relief="flat", height=11
        )
        self.log_box.pack(fill=tk.BOTH, expand=True)

        self.load_default_architecture()

    def set_status(self, text, color="#FBBF24"):
        self.root.after(0, lambda: self.status_badge.config(text=f"● {text}", fg=color))

    def log(self, message):
        self.root.after(0, self._append_log, message)

    def _append_log(self, message):
        self.log_box.insert(tk.END, message + "\n")
        self.log_box.see(tk.END)

    def select_train_dir(self):
        folder = filedialog.askdirectory(title="Select Training Dataset Folder")
        if folder:
            self.train_dir = folder
            self.train_path_lbl.config(text=folder, foreground="#00E676")

    def select_val_dir(self):
        folder = filedialog.askdirectory(title="Select Validation Dataset Folder")
        if folder:
            self.val_dir = folder
            self.val_path_lbl.config(text=folder, foreground="#00E676")

    def select_save_dir(self):
        folder = filedialog.askdirectory(title="Select Folder to Save Exported Models")
        if folder:
            self.save_dir = folder
            self.save_dir_var.set(folder)

    def select_weights_file(self):
        filepath = filedialog.askopenfilename(
            title="Select Pretrained Weights File",
            filetypes=[("Keras Weights / Model", "*.h5 *.keras"), ("All Files", "*.*")]
        )
        if filepath:
            self.weights_file_var.set(filepath)

    def load_and_preview(self):
        if not self.train_dir or not os.path.isdir(self.train_dir):
            messagebox.showwarning("Missing Directory", "Please select a valid Train Folder first.")
            return
        if not self.val_dir or not os.path.isdir(self.val_dir):
            messagebox.showwarning("Missing Directory", "Please select a valid Validation Folder first.")
            return

        for widget in self.grid_frame.winfo_children():
            widget.destroy()
        self.image_refs.clear()

        all_dirs = sorted([d for d in os.listdir(self.train_dir) if os.path.isdir(os.path.join(self.train_dir, d))])
        if not all_dirs:
            messagebox.showerror("Invalid Folder", "No class subdirectories found in Train Folder.")
            return

        limit = self.max_class_var.get()
        self.selected_classes = all_dirs[:limit]
        self.log(f"Loaded {len(self.selected_classes)} classes: {self.selected_classes}")

        valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        for idx, class_name in enumerate(self.selected_classes):
            col_frame = ttk.Frame(self.grid_frame, style="SubCard.TFrame", padding=6)
            col_frame.grid(row=0, column=idx, padx=6, pady=2, sticky="n")

            clean_name = class_name.replace("___", "\n").replace("_", " ")
            if len(clean_name) > 22:
                clean_name = clean_name[:20] + ".."

            lbl = tk.Label(col_frame, text=clean_name, bg="#212536", fg="#38BDF8", font=("Segoe UI", 8, "bold"), justify="center")
            lbl.pack(pady=(0, 4))

            class_path = os.path.join(self.train_dir, class_name)
            images = [f for f in os.listdir(class_path) if f.lower().endswith(valid_exts)]
            samples = random.sample(images, min(2, len(images)))

            img_pair_frame = ttk.Frame(col_frame, style="SubCard.TFrame")
            img_pair_frame.pack()

            for img_name in samples:
                img_path = os.path.join(class_path, img_name)
                try:
                    img = Image.open(img_path).convert("RGB").resize((76, 76))
                    photo = ImageTk.PhotoImage(img)
                    self.image_refs.append(photo)
                    img_lbl = tk.Label(img_pair_frame, image=photo, bg="#0F111A", bd=1, relief="solid")
                    img_lbl.pack(side=tk.LEFT, padx=2)
                except Exception:
                    pass

        self.set_status("DATASET PREVIEWED", "#38BDF8")

    def on_layer_type_change(self, event=None):
        ltype = self.layer_type_var.get()
        if ltype == "Conv2D":
            self.param_var.set("32")
            self.act_var.set("relu")
        elif ltype == "Dense":
            self.param_var.set("128")
            self.act_var.set("relu")
        elif ltype == "Dropout":
            self.param_var.set("0.3")
            self.act_var.set("none")
        elif ltype == "MaxPooling2D":
            self.param_var.set("2")
            self.act_var.set("none")
        else:
            self.param_var.set("-")
            self.act_var.set("none")

    def format_layer_text(self, cfg):
        ltype = cfg["type"]
        if ltype == "Conv2D":
            return f"Conv2D(filters={cfg['param']}, kernel=(3,3), act='{cfg['act']}', init='{cfg['weight']}')"
        elif ltype == "Dense":
            return f"Dense(units={cfg['param']}, act='{cfg['act']}', init='{cfg['weight']}')"
        elif ltype == "Dropout":
            return f"Dropout(rate={cfg['param']})"
        elif ltype == "MaxPooling2D":
            return f"MaxPooling2D(pool_size=({cfg['param']},{cfg['param']}))"
        else:
            return f"{ltype}()"

    def refresh_arch_listbox(self):
        self.arch_listbox.delete(0, tk.END)
        self.arch_listbox.insert(tk.END, f"00 | Input(shape=({IMG_SIZE[0]}, {IMG_SIZE[1]}, 3)) -> Rescaling(1./255)")
        for i, cfg in enumerate(self.layer_configs, start=1):
            self.arch_listbox.insert(tk.END, f"{i:02d} | {self.format_layer_text(cfg)}")
        num_out = len(self.selected_classes) if self.selected_classes else "N_CLASSES"
        self.arch_listbox.insert(tk.END, f"{len(self.layer_configs)+1:02d} | [AUTO OUTPUT] Dense(units={num_out}, act='softmax')")

    def add_layer(self):
        ltype = self.layer_type_var.get()
        param = self.param_var.get().strip()
        act = self.act_var.get()
        weight = self.weight_var.get()

        try:
            if ltype in ("Conv2D", "Dense", "MaxPooling2D"):
                val = int(param)
                if val <= 0:
                    raise ValueError
            elif ltype == "Dropout":
                val = float(param)
                if not (0.0 < val < 1.0):
                    raise ValueError
            else:
                val = None
        except ValueError:
            messagebox.showerror("Invalid Parameter", f"Invalid numeric parameter '{param}' for {ltype}.")
            return

        self.layer_configs.append({"type": ltype, "param": val, "act": act, "weight": weight})
        self.refresh_arch_listbox()

    def remove_layer(self):
        sel = self.arch_listbox.curselection()
        if not sel:
            return
        idx = sel[0] - 1
        if 0 <= idx < len(self.layer_configs):
            self.layer_configs.pop(idx)
            self.refresh_arch_listbox()

    def move_layer_up(self):
        sel = self.arch_listbox.curselection()
        if not sel:
            return
        idx = sel[0] - 1
        if 1 <= idx < len(self.layer_configs):
            self.layer_configs[idx - 1], self.layer_configs[idx] = self.layer_configs[idx], self.layer_configs[idx - 1]
            self.refresh_arch_listbox()
            self.arch_listbox.selection_set(idx)

    def move_layer_down(self):
        sel = self.arch_listbox.curselection()
        if not sel:
            return
        idx = sel[0] - 1
        if 0 <= idx < len(self.layer_configs) - 1:
            self.layer_configs[idx + 1], self.layer_configs[idx] = self.layer_configs[idx], self.layer_configs[idx + 1]
            self.refresh_arch_listbox()
            self.arch_listbox.selection_set(idx + 2)

    def load_default_architecture(self):
        self.layer_configs = [
            {"type": "Conv2D", "param": 32, "act": "relu", "weight": "he_normal"},
            {"type": "BatchNormalization", "param": None, "act": "none", "weight": "he_normal"},
            {"type": "MaxPooling2D", "param": 2, "act": "none", "weight": "he_normal"},
            {"type": "Conv2D", "param": 64, "act": "relu", "weight": "he_normal"},
            {"type": "BatchNormalization", "param": None, "act": "none", "weight": "he_normal"},
            {"type": "MaxPooling2D", "param": 2, "act": "none", "weight": "he_normal"},
            {"type": "Conv2D", "param": 128, "act": "relu", "weight": "he_normal"},
            {"type": "MaxPooling2D", "param": 2, "act": "none", "weight": "he_normal"},
            {"type": "Flatten", "param": None, "act": "none", "weight": "he_normal"},
            {"type": "Dense", "param": 256, "act": "relu", "weight": "he_normal"},
            {"type": "Dropout", "param": 0.4, "act": "none", "weight": "he_normal"},
        ]
        self.refresh_arch_listbox()

    def build_sequential_model(self, num_classes, lr, opt_name):
        model = models.Sequential()
        model.add(layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)))
        model.add(layers.Rescaling(1.0 / 255))

        for cfg in self.layer_configs:
            ltype = cfg["type"]
            act = None if cfg["act"] == "none" else cfg["act"]
            init = cfg["weight"]

            if ltype == "Conv2D":
                model.add(layers.Conv2D(cfg["param"], (3, 3), padding="same", activation=act, kernel_initializer=init))
            elif ltype == "MaxPooling2D":
                model.add(layers.MaxPooling2D((cfg["param"], cfg["param"])))
            elif ltype == "BatchNormalization":
                model.add(layers.BatchNormalization())
            elif ltype == "Flatten":
                model.add(layers.Flatten())
            elif ltype == "GlobalAveragePooling2D":
                model.add(layers.GlobalAveragePooling2D())
            elif ltype == "Dense":
                model.add(layers.Dense(cfg["param"], activation=act, kernel_initializer=init))
            elif ltype == "Dropout":
                model.add(layers.Dropout(cfg["param"]))

        model.add(layers.Dense(num_classes, activation="softmax", kernel_initializer="glorot_uniform"))

        if opt_name == "Adam":
            optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
        elif opt_name == "SGD":
            optimizer = tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
        elif opt_name == "RMSprop":
            optimizer = tf.keras.optimizers.RMSprop(learning_rate=lr)
        else:
            optimizer = tf.keras.optimizers.AdamW(learning_rate=lr)

        model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])
        return model

    def export_all_formats(self, model, out_dir):
        os.makedirs(out_dir, exist_ok=True)

        json_path = os.path.join(out_dir, "custom_cnn_architecture.json")
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(model.to_json(indent=2))

        meta_json_path = os.path.join(out_dir, "custom_cnn_metadata.json")
        metadata = {
            "classes": self.selected_classes,
            "img_size": list(IMG_SIZE),
            "layers": self.layer_configs
        }
        with open(meta_json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        h5_model_path = os.path.join(out_dir, "custom_cnn_full.h5")
        model.save(h5_model_path)

        h5_weights_path = os.path.join(out_dir, "custom_cnn_weights.weights.h5")
        model.save_weights(h5_weights_path)

        pt_path = os.path.join(out_dir, "custom_cnn_pytorch.pt")
        state_dict = {}
        for layer in model.layers:
            weights = layer.get_weights()
            if not weights:
                continue
            if isinstance(layer, layers.Conv2D):
                w_tf, b_tf = weights[0], weights[1]
                w_pt = np.transpose(w_tf, (3, 2, 0, 1))
                state_dict[f"{layer.name}.weight"] = torch.tensor(w_pt, dtype=torch.float32)
                state_dict[f"{layer.name}.bias"] = torch.tensor(b_tf, dtype=torch.float32)
            elif isinstance(layer, layers.Dense):
                w_tf, b_tf = weights[0], weights[1]
                w_pt = np.transpose(w_tf, (1, 0))
                state_dict[f"{layer.name}.weight"] = torch.tensor(w_pt, dtype=torch.float32)
                state_dict[f"{layer.name}.bias"] = torch.tensor(b_tf, dtype=torch.float32)
            elif isinstance(layer, layers.BatchNormalization):
                gamma, beta, moving_mean, moving_var = weights
                state_dict[f"{layer.name}.weight"] = torch.tensor(gamma, dtype=torch.float32)
                state_dict[f"{layer.name}.bias"] = torch.tensor(beta, dtype=torch.float32)
                state_dict[f"{layer.name}.running_mean"] = torch.tensor(moving_mean, dtype=torch.float32)
                state_dict[f"{layer.name}.running_var"] = torch.tensor(moving_var, dtype=torch.float32)

        torch.save({
            "state_dict": state_dict,
            "classes": self.selected_classes,
            "img_size": IMG_SIZE,
            "architecture_config": self.layer_configs
        }, pt_path)

        self.log("\n--- Multi-Format Model Export Complete ---")
        self.log(f"[1/4] JSON Architecture : {json_path}")
        self.log(f"[2/4] H5 Full Model     : {h5_model_path}")
        self.log(f"[3/4] H5 Weights Only   : {h5_weights_path}")
        self.log(f"[4/4] PyTorch (.pt)     : {pt_path}")

    def start_training(self):
        if not self.selected_classes:
            messagebox.showwarning("Dataset Not Loaded", "Please select folders and click 'Load & Preview Samples' first.")
            return
        if not self.layer_configs:
            messagebox.showwarning("Empty Architecture", "Please add at least one layer to the Sequential model.")
            return

        try:
            lr = float(self.lr_var.get())
            epochs = int(self.epochs_var.get())
        except ValueError:
            messagebox.showerror("Invalid Hyperparameters", "Learning rate must be a float and epochs must be an integer.")
            return

        out_dir = self.save_dir_var.get().strip() or os.path.join(os.getcwd(), "saved_models")
        self.refresh_arch_listbox()
        self.train_btn.config(state=tk.DISABLED)
        self.progress_var.set(0)
        threading.Thread(target=self.run_pipeline, args=(lr, epochs, out_dir), daemon=True).start()

    def run_pipeline(self, lr, epochs, out_dir):
        try:
            self.set_status("PREPARING DATASETS", "#38BDF8")
            self.log("\n==========================================")
            self.log("Preparing Train, Validation & Test Datasets...")

            train_ds = tf.keras.utils.image_dataset_from_directory(
                self.train_dir,
                class_names=self.selected_classes,
                image_size=IMG_SIZE,
                batch_size=BATCH_SIZE,
                label_mode="categorical",
                shuffle=True,
                seed=42
            )

            val_full_ds = tf.keras.utils.image_dataset_from_directory(
                self.val_dir,
                class_names=self.selected_classes,
                image_size=IMG_SIZE,
                batch_size=BATCH_SIZE,
                label_mode="categorical",
                shuffle=True,
                seed=42
            )

            val_batches = tf.data.experimental.cardinality(val_full_ds).numpy()
            if val_batches >= 2:
                val_ds = val_full_ds.take(val_batches // 2)
                test_ds = val_full_ds.skip(val_batches // 2)
            else:
                val_ds = val_full_ds
                test_ds = val_full_ds

            augmentation = tf.keras.Sequential([
                layers.RandomFlip("horizontal_and_vertical"),
                layers.RandomRotation(0.2),
                layers.RandomZoom(0.2)
            ])

            AUTOTUNE = tf.data.AUTOTUNE
            train_ds = train_ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
            val_ds = val_ds.prefetch(AUTOTUNE)
            test_ds = test_ds.prefetch(AUTOTUNE)

            self.set_status("BUILDING MODEL", "#A78BFA")
            opt_name = self.opt_var.get()
            model = self.build_sequential_model(len(self.selected_classes), lr, opt_name)

            weights_path = self.weights_file_var.get().strip()
            if weights_path and os.path.isfile(weights_path):
                model.load_weights(weights_path)
                self.log(f"Loaded custom pretrained weights from: {weights_path}")

            summary_lines = []
            model.summary(print_fn=lambda x: summary_lines.append(x))
            self.log("\n--- Custom Sequential Model Summary ---")
            for line in summary_lines:
                self.log(line)

            self.set_status("TRAINING IN PROGRESS", "#00E676")
            self.log(f"\n--- Starting Training ({epochs} Epochs | {opt_name} | LR={lr}) ---")

            tk_cb = TkinterLoggerCallback(self.log, self.progress_var, epochs, self.root)
            early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)

            model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=epochs,
                callbacks=[tk_cb, early_stop],
                verbose=0
            )

            self.set_status("EVALUATING MODEL", "#38BDF8")
            self.log("\n--- Evaluating on Test Split ---")
            test_loss, test_acc = model.evaluate(test_ds, verbose=0)
            self.log(f"Final Test Loss     : {test_loss:.4f}")
            self.log(f"Final Test Accuracy : {test_acc * 100:.2f}%")

            self.set_status("EXPORTING JSON / H5 / PT", "#FBBF24")
            self.export_all_formats(model, out_dir)

            self.set_status("COMPLETED & SAVED", "#00E676")
            self.root.after(0, lambda: messagebox.showinfo(
                "Training & Export Complete",
                f"Model successfully trained and exported in JSON, H5, and PyTorch (.pt) formats!\n\nFolder:\n{out_dir}"
            ))

        except Exception as e:
            self.log(f"\n[ERROR]: {str(e)}")
            self.set_status("ERROR", "#FF5252")
        finally:
            self.root.after(0, lambda: self.train_btn.config(state=tk.NORMAL))

if __name__ == "__main__":
    root = tk.Tk()
    app = CustomCNNStudio(root)
    root.mainloop()