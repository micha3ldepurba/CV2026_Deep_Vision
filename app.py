import os
import sys
import json
import threading
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
import customtkinter as ctk
from tkinter import filedialog, messagebox
from tkinterdnd2 import DND_FILES, TkinterDnD

# ==========================================
# KONFIGURASI TAMPILAN & PATH RESOURCE
# ==========================================
ctk.set_appearance_mode("Dark")  # Pilihan: "Dark", "Light", "System"
ctk.set_default_color_theme("blue")


def resource_path(relative_path):
    """Ambil path file baik saat mode script biasa maupun saat sudah jadi .exe (--onefile)."""
    if hasattr(sys, "_MEIPASS"):
        base_path = sys._MEIPASS
    else:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, relative_path)


MODEL_DIR = "model"
MODEL_PATH = resource_path(os.path.join(MODEL_DIR, "custom_cnn_full.h5"))
META_PATH = resource_path(os.path.join(MODEL_DIR, "custom_cnn_metadata.json"))


# Class Wrapper agar CustomTkinter mendukung Drag & Drop
class TkDNDWindow(ctk.CTk, TkinterDnD.DnDWrapper):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.TkdndVersion = TkinterDnD._require(self)


class DeepVisionGUI(TkDNDWindow):
    def __init__(self):
        super().__init__()

        self.title("DeepVision AI - Image Classifier")
        self.geometry("1050x680")
        self.minsize(900, 600)

        # Variabel State
        self.model = None
        self.classes = []
        self.img_size = (224, 224)
        self.image_paths = []
        self.results = {}  # Menyimpan hasil prediksi {path: (pred_class, confidence, all_probs)}
        self.current_selected_path = None

        self._build_ui()
        # Load model di background thread agar GUI tidak freeze saat startup
        threading.Thread(target=self._load_model_async, daemon=True).start()

    def _build_ui(self):
        # Grid Layout Utama (2 Kolom: Kiri = Daftar & Dropzone, Kanan = Detail & Confidence)
        self.grid_columnconfigure(0, weight=4)
        self.grid_columnconfigure(1, weight=6)
        self.grid_rowconfigure(1, weight=1)

        # --- HEADER ---
        header_frame = ctk.CTkFrame(self, height=60, corner_radius=0)
        header_frame.grid(row=0, column=0, columnspan=2, sticky="ew")
        header_frame.grid_columnconfigure(0, weight=1)

        title_lbl = ctk.CTkLabel(
            header_frame,
            text="🧠 DeepVision Classifier Studio",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        title_lbl.grid(row=0, column=0, padx=20, pady=15, sticky="w")

        self.status_badge = ctk.CTkLabel(
            header_frame,
            text="⏳ Memuat Model...",
            text_color="#F59E0B",
            font=ctk.CTkFont(size=13, weight="bold")
        )
        self.status_badge.grid(row=0, column=1, padx=20, pady=15, sticky="e")

        # --- PANEL KIRI: DROPZONE & ANTRIAN GAMBAR ---
        left_panel = ctk.CTkFrame(self, corner_radius=12)
        left_panel.grid(row=1, column=0, padx=(15, 7), pady=15, sticky="nsew")
        left_panel.grid_rowconfigure(2, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)

        # Area Drag & Drop
        self.drop_frame = ctk.CTkFrame(
            left_panel,
            height=130,
            corner_radius=10,
            border_width=2,
            border_color="#3B82F6",
            fg_color=("#E5E7EB", "#1F2937")
        )
        self.drop_frame.grid(row=0, column=0, padx=15, pady=(15, 10), sticky="ew")
        self.drop_frame.grid_propagate(False)
        self.drop_frame.grid_columnconfigure(0, weight=1)
        self.drop_frame.grid_rowconfigure(0, weight=1)

        drop_label = ctk.CTkLabel(
            self.drop_frame,
            text="📥 Drag & Drop Gambar di Sini\n(Mendukung banyak file sekaligus)\n\natau klik tombol di bawah untuk memilih file",
            font=ctk.CTkFont(size=13),
            justify="center"
        )
        drop_label.grid(row=0, column=0, padx=10, pady=10)

        # Registrasi Event Drag & Drop pada Frame dan Labelnya
        for widget in (self.drop_frame, drop_label):
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind("<<Drop>>", self._on_drop_files)

        # Tombol Aksi (Pilih File, Deteksi Semua, Hapus)
        btn_frame = ctk.CTkFrame(left_panel, fg_color="transparent")
        btn_frame.grid(row=1, column=0, padx=15, pady=5, sticky="ew")
        btn_frame.grid_columnconfigure((0, 1, 2), weight=1)

        self.btn_browse = ctk.CTkButton(
            btn_frame, text="📂 Pilih Gambar", command=self._browse_files, height=36
        )
        self.btn_browse.grid(row=0, column=0, padx=(0, 4), sticky="ew")

        self.btn_detect = ctk.CTkButton(
            btn_frame,
            text="🚀 Deteksi Semua",
            command=self._run_batch_prediction,
            fg_color="#10B981",
            hover_color="#059669",
            height=36,
            state="disabled"
        )
        self.btn_detect.grid(row=0, column=1, padx=4, sticky="ew")

        self.btn_clear = ctk.CTkButton(
            btn_frame,
            text="🗑️ Bersihkan",
            command=self._clear_all,
            fg_color="#EF4444",
            hover_color="#DC2626",
            height=36
        )
        self.btn_clear.grid(row=0, column=2, padx=(4, 0), sticky="ew")

        # Daftar Antrian Gambar (Scrollable)
        list_header = ctk.CTkLabel(
            left_panel,
            text="Daftar Gambar (Klik item untuk detail):",
            font=ctk.CTkFont(size=12, weight="bold"),
            anchor="w"
        )
        list_header.grid(row=2, column=0, padx=18, pady=(8, 0), sticky="nw")

        self.file_list_frame = ctk.CTkScrollableFrame(left_panel, corner_radius=8)
        self.file_list_frame.grid(row=2, column=0, padx=15, pady=(32, 15), sticky="nsew")
        self.file_list_frame.grid_columnconfigure(0, weight=1)

        # --- PANEL KANAN: PREVIEW & HASIL CONFIDENCE ---
        right_panel = ctk.CTkFrame(self, corner_radius=12)
        right_panel.grid(row=1, column=1, padx=(7, 15), pady=15, sticky="nsew")
        right_panel.grid_rowconfigure(0, weight=5)
        right_panel.grid_rowconfigure(1, weight=5)
        right_panel.grid_columnconfigure(0, weight=1)

        # Area Preview Gambar
        preview_container = ctk.CTkFrame(right_panel, corner_radius=10, fg_color=("#F3F4F6", "#111827"))
        preview_container.grid(row=0, column=0, padx=15, pady=(15, 8), sticky="nsew")
        preview_container.grid_columnconfigure(0, weight=1)
        preview_container.grid_rowconfigure(0, weight=1)

        self.preview_label = ctk.CTkLabel(
            preview_container,
            text="Belum ada gambar dipilih",
            font=ctk.CTkFont(size=14),
            text_color="gray"
        )
        self.preview_label.grid(row=0, column=0, padx=10, pady=10)

        # Area Hasil & Confidence Bars
        result_container = ctk.CTkFrame(right_panel, corner_radius=10)
        result_container.grid(row=1, column=0, padx=15, pady=(8, 15), sticky="nsew")
        result_container.grid_columnconfigure(0, weight=1)
        result_container.grid_rowconfigure(2, weight=1)

        self.pred_title_lbl = ctk.CTkLabel(
            result_container,
            text="Hasil Prediksi: -",
            font=ctk.CTkFont(size=18, weight="bold")
        )
        self.pred_title_lbl.grid(row=0, column=0, padx=15, pady=(12, 2), sticky="w")

        self.pred_sub_lbl = ctk.CTkLabel(
            result_container,
            text="Masukkan gambar dan klik 'Deteksi Semua' untuk melihat analisis confidence.",
            font=ctk.CTkFont(size=12),
            text_color="gray"
        )
        self.pred_sub_lbl.grid(row=1, column=0, padx=15, pady=(0, 10), sticky="w")

        # Frame Scrollable untuk Bar Probabilitas Tiap Kelas
        self.bars_frame = ctk.CTkScrollableFrame(result_container, fg_color="transparent")
        self.bars_frame.grid(row=2, column=0, padx=10, pady=(0, 10), sticky="nsew")
        self.bars_frame.grid_columnconfigure(1, weight=1)

    # ==========================================
    # LOGIKA LOAD MODEL & PREDIKSI
    # ==========================================
    def _load_model_async(self):
        try:
            with open(META_PATH, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            self.classes = metadata["classes"]
            self.img_size = tuple(metadata["img_size"])
            self.model = tf.keras.models.load_model(MODEL_PATH)

            self.after(0, lambda: self._on_model_loaded(True))
        except Exception as e:
            self.after(0, lambda: self._on_model_loaded(False, str(e)))

    def _on_model_loaded(self, success, error_msg=""):
        if success:
            self.status_badge.configure(
                text=f"✅ Model Siap ({len(self.classes)} Kelas | {self.img_size[0]}x{self.img_size[1]})",
                text_color="#10B981"
            )
            if self.image_paths:
                self.btn_detect.configure(state="normal")
        else:
            self.status_badge.configure(text="❌ Gagal Memuat Model", text_color="#EF4444")
            messagebox.showerror("Error Model", f"Gagal memuat model/metadata:\n{error_msg}")

    def _predict_single(self, image_path):
        img = Image.open(image_path).convert("RGB")
        img_resized = img.resize(self.img_size)
        img_array = np.array(img_resized, dtype=np.float32)
        img_batch = np.expand_dims(img_array, axis=0)

        predictions = self.model.predict(img_batch, verbose=0)
        probabilities = predictions[0]

        # Cek jika output belum berupa probabilitas (misal logits), terapkan softmax
        if not np.isclose(np.sum(probabilities), 1.0, atol=1e-2):
            probabilities = tf.nn.softmax(probabilities).numpy()

        predicted_index = int(np.argmax(probabilities))
        predicted_class = self.classes[predicted_index]
        confidence = float(probabilities[predicted_index]) * 100

        return predicted_class, confidence, probabilities

    def _run_batch_prediction(self):
        if not self.model or not self.image_paths:
            return

        self.btn_detect.configure(state="disabled", text="⏳ Memproses...")
        self.status_badge.configure(text="🔄 Sedang mendeteksi...", text_color="#3B82F6")

        def worker():
            for path in self.image_paths:
                if path not in self.results:
                    pred_cls, conf, probs = self._predict_single(path)
                    self.results[path] = (pred_cls, conf, probs)
            self.after(0, self._on_batch_complete)

        threading.Thread(target=worker, daemon=True).start()

    def _on_batch_complete(self):
        self.btn_detect.configure(state="normal", text="🚀 Deteksi Semua")
        self.status_badge.configure(
            text=f"✅ Selesai ({len(self.results)} Gambar Terdeteksi)",
            text_color="#10B981"
        )
        self._refresh_file_list()
        if self.current_selected_path:
            self._select_image(self.current_selected_path)
        elif self.image_paths:
            self._select_image(self.image_paths[0])

    # ==========================================
    # PENANGANAN FILE & DRAG-DROP
    # ==========================================
    def _on_drop_files(self, event):
        # Parse path file dari TkinterDnD (menangani spasi dalam kurung kurawal)
        raw_files = self.tk.splitlist(event.data)
        self._add_files(raw_files)

    def _browse_files(self):
        files = filedialog.askopenfilenames(
            title="Pilih Gambar untuk Deteksi",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if files:
            self._add_files(files)

    def _add_files(self, file_list):
        valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        added_count = 0

        for f in file_list:
            if os.path.isfile(f) and f.lower().endswith(valid_ext):
                if f not in self.image_paths:
                    self.image_paths.append(f)
                    added_count += 1

        if added_count > 0:
            self._refresh_file_list()
            if self.model is not None:
                self.btn_detect.configure(state="normal")
            if not self.current_selected_path:
                self._select_image(self.image_paths[0])

    def _clear_all(self):
        self.image_paths.clear()
        self.results.clear()
        self.current_selected_path = None
        self._refresh_file_list()
        self.preview_label.configure(image=None, text="Belum ada gambar dipilih")
        self.pred_title_lbl.configure(text="Hasil Prediksi: -", text_color=("black", "white"))
        self.pred_sub_lbl.configure(text="Masukkan gambar dan klik 'Deteksi Semua' untuk melihat analisis confidence.")
        for widget in self.bars_frame.winfo_children():
            widget.destroy()
        self.btn_detect.configure(state="disabled")

    # ==========================================
    # RENDER UI LIST & DETAIL CONFIDENCE
    # ==========================================
    def _refresh_file_list(self):
        for widget in self.file_list_frame.winfo_children():
            widget.destroy()

        for idx, path in enumerate(self.image_paths):
            filename = os.path.basename(path)
            is_selected = (path == self.current_selected_path)

            item_bg = ("#DBEAFE", "#1E3A8A") if is_selected else ("#F9FAFB", "#2B2B2B")
            card = ctk.CTkFrame(self.file_list_frame, fg_color=item_bg, corner_radius=8)
            card.grid(row=idx, column=0, padx=4, pady=4, sticky="ew")
            card.grid_columnconfigure(0, weight=1)

            # Status teks di kartu antrian
            if path in self.results:
                pred_cls, conf, _ = self.results[path]
                badge_text = f"{pred_cls} ({conf:.1f}%)"
                badge_color = "#10B981" if conf >= 75 else ("#F59E0B" if conf >= 50 else "#EF4444")
            else:
                badge_text = "Menunggu deteksi"
                badge_color = "gray"

            lbl_name = ctk.CTkLabel(
                card, text=f"🖼️ {filename}", font=ctk.CTkFont(size=12, weight="bold"), anchor="w"
            )
            lbl_name.grid(row=0, column=0, padx=10, pady=(6, 0), sticky="ew")

            lbl_res = ctk.CTkLabel(
                card,
                text=badge_text,
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=badge_color,
                anchor="w"
            )
            lbl_res.grid(row=1, column=0, padx=10, pady=(0, 6), sticky="ew")

            # Klik kartu untuk memilih gambar
            for w in (card, lbl_name, lbl_res):
                w.bind("<Button-1>", lambda e, p=path: self._select_image(p))

    def _select_image(self, path):
        self.current_selected_path = path
        self._refresh_file_list()

        # 1. Tampilkan Preview Gambar dengan Aspect Ratio Terjaga
        try:
            pil_img = Image.open(path)
            pil_img = ImageOps.exif_transpose(pil_img)  # Perbaiki orientasi EXIF kamera HP
            pil_img.thumbnail((420, 260))
            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=pil_img.size)
            self.preview_label.configure(image=ctk_img, text="")
        except Exception as e:
            self.preview_label.configure(image=None, text=f"Gagal memuat preview: {e}")

        # 2. Bersihkan Bar Probabilitas Sebelumnya
        for widget in self.bars_frame.winfo_children():
            widget.destroy()

        # 3. Tampilkan Detail Hasil & Progress Bar Confidence
        if path in self.results:
            pred_cls, conf, probs = self.results[path]

            # Warna indikator berdasarkan tingkat keyakinan
            if conf >= 80:
                status_color = "#10B981"  # Hijau (Sangat Yakin)
            elif conf >= 50:
                status_color = "#F59E0B"  # Kuning/Oranye (Cukup Yakin)
            else:
                status_color = "#EF4444"  # Merah (Ragu-ragu)

            self.pred_title_lbl.configure(
                text=f"🎯 Prediksi: {pred_cls} ({conf:.2f}%)",
                text_color=status_color
            )
            self.pred_sub_lbl.configure(
                text=f"File: {os.path.basename(path)}  •  Distribusi Probabilitas Semua Kelas:"
            )

            # Urutkan kelas dari confidence tertinggi ke terendah
            sorted_indices = np.argsort(probs)[::-1]

            for row_idx, class_idx in enumerate(sorted_indices):
                cls_name = self.classes[class_idx]
                prob_val = float(probs[class_idx])
                pct_val = prob_val * 100

                is_top = (row_idx == 0)
                text_weight = "bold" if is_top else "normal"
                bar_color = status_color if is_top else "#6B7280"

                lbl_cls = ctk.CTkLabel(
                    self.bars_frame,
                    text=cls_name,
                    width=130,
                    anchor="w",
                    font=ctk.CTkFont(size=12, weight=text_weight)
                )
                lbl_cls.grid(row=row_idx, column=0, padx=(5, 10), pady=6, sticky="w")

                progress = ctk.CTkProgressBar(
                    self.bars_frame, height=14, corner_radius=7, progress_color=bar_color
                )
                progress.set(prob_val)
                progress.grid(row=row_idx, column=1, padx=5, pady=6, sticky="ew")

                lbl_pct = ctk.CTkLabel(
                    self.bars_frame,
                    text=f"{pct_val:6.2f}%",
                    width=65,
                    anchor="e",
                    font=ctk.CTkFont(size=12, weight=text_weight)
                )
                lbl_pct.grid(row=row_idx, column=2, padx=(10, 5), pady=6, sticky="e")
        else:
            self.pred_title_lbl.configure(
                text="⏳ Menunggu Deteksi", text_color=("black", "white")
            )
            self.pred_sub_lbl.configure(
                text=f"File: {os.path.basename(path)} — Klik tombol '🚀 Deteksi Semua' untuk memproses."
            )


if __name__ == "__main__":
    app = DeepVisionGUI()
    app.mainloop()