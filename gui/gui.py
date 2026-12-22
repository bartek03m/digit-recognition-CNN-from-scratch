"""Desktop app for drawing a digit and classifying it with a trained model."""

import os
import tkinter as tk
import tkinter.font as tkfont
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageTk
from scipy.ndimage import center_of_mass, shift

# high DPI on Windows to prevent blurry text
try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

# repo root, used to find the saved models
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# colors
BG_DARK = "#121214"
CARD_BG = "#1a1a1e"
BORDER_COLOR = "#2a2a30"
SURFACE = "#25252b"
ACCENT = "#10b981"
ACCENT_HOVER = "#059669"
TEXT_LIGHT = "#f4f4f5"
TEXT_DIM = "#a1a1aa"
TEXT_MUTED = "#71717a"
CANVAS_BG = "#000000"  # same black as the empty PIL image
ERROR = "#ef4444"
WARNING = "#eab308"

HINT = "Draw a digit and click Predict"
MAX_UNDO = 20
POLL_MS = 50  # how often to check if a model has finished loading

# models shown in the app: display name -> file path, type ("custom" or "keras") and a short label
MODELS: dict[str, dict[str, str]] = {
    "Custom CNN (NumPy)": {
        "path": os.path.join(BASE_DIR, "models", "custom_cnn.pkl"),
        "type": "custom",
        "desc": "Scratch NumPy"
    },
    "Keras CNN": {
        "path": os.path.join(BASE_DIR, "models", "digit-recognizer-without-augmentation.keras"),
        "type": "keras",
        "desc": "Baseline"
    },
    "Keras CNN (augmented)": {
        "path": os.path.join(BASE_DIR, "models", "digit-recognizer-with-augmentation.keras"),
        "type": "keras",
        "desc": "Augmented"
    }
}


def preprocess(image: Image.Image) -> tuple[Image.Image, np.ndarray] | None:
    """Convert a drawing to an MNIST-like 28x28 image and a (1, 28, 28, 1) tensor, None if empty."""
    bbox = image.getbbox()
    if bbox is None:
        return None

    cropped = image.crop(bbox)
    w, h = cropped.size
    ratio = 20.0 / max(w, h)
    new_w = max(1, int(round(w * ratio)))
    new_h = max(1, int(round(h * ratio)))
    resized = cropped.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)

    # paste into the center of a 28x28 image
    base_img = Image.new("L", (28, 28), color=0)
    base_img.paste(resized, ((28 - new_w) // 2, (28 - new_h) // 2))
    arr = np.array(base_img, dtype=np.float32)

    # center by center of mass, but keep the strokes inside the frame
    rows, cols = np.where(arr > 10)
    if len(rows) > 0:
        cy, cx = center_of_mass(arr)
        shift_y = float(np.clip(14.0 - cy, 1 - rows.min(), 26 - rows.max()))
        shift_x = float(np.clip(14.0 - cx, 1 - cols.min(), 26 - cols.max()))
        arr = shift(arr, [shift_y, shift_x], mode="constant", cval=0.0)
        arr = np.clip(arr, 0.0, 255.0)

    final = Image.fromarray(arr.astype(np.uint8))
    tensor = arr.reshape(1, 28, 28, 1).astype("float32")
    return final, tensor


def _make_card(parent: tk.Misc, pady: int = 12, title: str | None = None) -> tk.Frame:
    """Create a bordered panel with an optional title."""
    card = tk.Frame(
        parent, bg=CARD_BG, highlightthickness=1, highlightbackground=BORDER_COLOR, padx=16, pady=pady
    )
    if title is not None:
        tk.Label(card, text=title, font=("Segoe UI", 10, "bold"), bg=CARD_BG, fg=TEXT_DIM).pack(
            anchor="w", pady=(0, 6)
        )
    return card


def _make_button(parent: tk.Misc, text: str, command: Callable[[], None], **options: Any) -> tk.Button:
    """Create a flat button in the app style."""
    style: dict[str, Any] = {
        "font": ("Segoe UI", 9),
        "bg": SURFACE,
        "fg": TEXT_DIM,
        "activebackground": BORDER_COLOR,
        "activeforeground": TEXT_LIGHT,
        "relief": "flat",
        "bd": 0,
        "padx": 12,
        "pady": 5,
        "cursor": "hand2",
    }
    return tk.Button(parent, text=text, command=command, **(style | options))


class DigitRecognizerApp:
    """Main window with the drawing canvas, model choice and prediction."""
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Digit Recognition")
        self.root.configure(bg=BG_DARK)
        self.root.withdraw()  # shown by _show_window, when the layout is ready

        # my_cnn.Model or a Keras model, so the type is left open
        self.model: Any = None
        self.model_name: str = list(MODELS.keys())[0]
        self.model_cache: dict[str, Any] = {}
        # one worker, so two models are never loaded at the same time
        self.loader = ThreadPoolExecutor(max_workers=1)
        self.loading: dict[str, Future[Any]] = {}
        self.load_error: str | None = None

        self.image_size: int = 400
        self.canvas_size: int = self.image_size
        self.brush_radius: int = 18  # in pixels of the image
        self.tool: str = "brush"
        self.last_x: int | None = None
        self.last_y: int | None = None
        self.undo_stack: deque[Image.Image] = deque(maxlen=MAX_UNDO)
        self.probs: np.ndarray | None = None

        self.image: Image.Image = Image.new("L", (self.image_size, self.image_size), color=0)
        self.draw_engine: ImageDraw.ImageDraw = ImageDraw.Draw(self.image)
        self.canvas_photo: ImageTk.PhotoImage = ImageTk.PhotoImage(self.image)
        self.preview_photo: ImageTk.PhotoImage | None = None

        self._build_ui()
        self._bind_shortcuts()
        self._show_window()
        self._load_model(self.model_name)

    def _build_ui(self) -> None:
        """Create all widgets."""
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)

        # header
        header = _make_card(self.root, pady=10)
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 8))

        tk.Label(
            header, text="Digit Recognition", font=("Segoe UI", 16, "bold"), bg=CARD_BG, fg=TEXT_LIGHT
        ).pack(side="left")
        self.status_label = tk.Label(header, text="", font=("Segoe UI", 10), bg=CARD_BG, fg=TEXT_DIM)
        self.status_label.pack(side="right")

        # main container
        body = tk.Frame(self.root, bg=BG_DARK)
        body.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 16))
        body.grid_columnconfigure(0, weight=0)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)
        body.bind("<Configure>", self._fit_canvas)

        # left panel (canvas & tools)
        self.left_panel = _make_card(body, pady=14)
        self.left_panel.grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        self._build_drawing_panel(self.left_panel)

        # right panel (model, prediction, probabilities)
        right = tk.Frame(body, bg=BG_DARK)
        right.grid(row=0, column=1, sticky="nsew")
        self._build_model_card(right)
        self._build_prediction_card(right)
        self._build_probabilities_card(right)

    def _build_drawing_panel(self, parent: tk.Frame) -> None:
        """Create the drawing canvas, tool buttons and Predict button."""
        self.canvas = tk.Canvas(
            parent,
            width=self.canvas_size,
            height=self.canvas_size,
            bg=CANVAS_BG,
            cursor="crosshair",
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        self.canvas.pack()
        # (1, 1) is the first pixel inside the border
        self.canvas_item = self.canvas.create_image(1, 1, image=self.canvas_photo, anchor="nw")
        self.canvas.bind("<Button-1>", self._draw_start)
        self.canvas.bind("<B1-Motion>", self._draw_move)
        self.canvas.bind("<ButtonRelease-1>", self._draw_end)

        tools = tk.Frame(parent, bg=CARD_BG)
        tools.pack(fill="x", pady=(10, 12))

        self.btn_brush = _make_button(tools, "Brush", lambda: self._set_tool("brush"))
        self.btn_eraser = _make_button(tools, "Eraser", lambda: self._set_tool("eraser"))
        btn_undo = _make_button(tools, "Undo", self._undo)
        btn_clear = _make_button(tools, "Clear", self._clear)
        for button in (self.btn_brush, self.btn_eraser, btn_undo, btn_clear):
            button.pack(side="left", padx=(0, 5))
        self._set_tool(self.tool)

        _make_button(
            parent,
            "Predict",
            self._predict,
            font=("Segoe UI", 11, "bold"),
            bg=ACCENT,
            fg="#ffffff",
            activebackground=ACCENT_HOVER,
            activeforeground="#ffffff",
            pady=8,
        ).pack(fill="x")

    def _build_model_card(self, parent: tk.Frame) -> None:
        """Create the list of models to choose from."""
        card = _make_card(parent, title="Model")
        card.pack(fill="x", pady=(0, 10))

        self.model_var = tk.StringVar(value=self.model_name)
        for name, info in MODELS.items():
            row = tk.Frame(card, bg=CARD_BG)
            row.pack(fill="x", pady=2)
            tk.Radiobutton(
                row,
                text=name,
                variable=self.model_var,
                value=name,
                font=("Segoe UI", 10),
                bg=CARD_BG,
                fg=TEXT_LIGHT,
                selectcolor=SURFACE,
                activebackground=CARD_BG,
                activeforeground=TEXT_LIGHT,
                command=lambda: self._load_model(self.model_var.get()),
            ).pack(side="left")
            tk.Label(row, text=f"({info['desc']})", font=("Segoe UI", 9), bg=CARD_BG, fg=TEXT_MUTED).pack(
                side="left", padx=(8, 0)
            )

    def _build_prediction_card(self, parent: tk.Frame) -> None:
        """Create the predicted digit, its message and the 28x28 preview."""
        card = _make_card(parent, title="Prediction")
        card.pack(fill="x", pady=(0, 10))

        hero = tk.Frame(card, bg=CARD_BG)
        hero.pack(fill="x")

        digit_box = tk.Frame(
            hero, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER_COLOR, width=90, height=90
        )
        digit_box.pack(side="left", padx=(0, 16))
        digit_box.pack_propagate(False)
        # negative size = pixels, like the box, so the digit fits at any screen DPI
        self.digit_label = tk.Label(digit_box, text="-", font=("Segoe UI", -59, "bold"), bg=SURFACE, fg=TEXT_LIGHT)
        self.digit_label.pack(expand=True)

        # packed before the message, so a long message cannot push the preview out
        p_box = tk.Frame(hero, bg=CARD_BG)
        p_box.pack(side="right")
        tk.Label(p_box, text="Input (28x28)", font=("Segoe UI", 8), bg=CARD_BG, fg=TEXT_MUTED).pack(pady=(0, 2))
        self.preview_canvas = tk.Canvas(
            p_box, width=84, height=84, bg=CANVAS_BG, highlightthickness=1, highlightbackground=BORDER_COLOR
        )
        self.preview_canvas.pack()

        self.conf_label = tk.Label(
            hero, text=HINT, font=("Segoe UI", 11), bg=CARD_BG, fg=TEXT_DIM, anchor="w", justify="left", bd=0, padx=0
        )
        self.conf_label.pack(side="left", fill="both", expand=True)
        # wrap long messages to the available width
        self.conf_label.bind("<Configure>", lambda e: self.conf_label.config(wraplength=e.width))

    def _build_probabilities_card(self, parent: tk.Frame) -> None:
        """Create the canvas with the probability bars."""
        card = _make_card(parent, title="Probabilities")
        card.pack(fill="both", expand=True)

        self.prob_canvas = tk.Canvas(card, bg=CARD_BG, highlightthickness=0, height=255)
        self.prob_canvas.pack(fill="both", expand=True)
        # also fires when the window is first shown, which draws the empty bars
        self.prob_canvas.bind("<Configure>", lambda e: self._draw_prob_bars())

    def _show_window(self) -> None:
        """Set the minimum window size and maximize the window."""
        self.root.update_idletasks()
        # space in the left panel taken by everything except the drawing
        self.panel_extra_w = self.left_panel.winfo_reqwidth() - self.canvas_size
        self.panel_extra_h = self.left_panel.winfo_reqheight() - self.canvas_size

        width = min(self.root.winfo_reqwidth(), self.root.winfo_screenwidth())
        height = min(self.root.winfo_reqheight(), self.root.winfo_screenheight() - 100)
        self.root.minsize(width, height)
        # size after leaving the maximized state; without it the window would follow the enlarged canvas
        self.root.geometry(f"{width}x{height}")

        try:
            self.root.state("zoomed")
        except tk.TclError:
            # Linux (X11) has no "zoomed" state, only an attribute
            self.root.deiconify()
            self.root.attributes("-zoomed", True)

    def _fit_canvas(self, event: tk.Event) -> None:
        """Resize the canvas to the window height, up to half of its width."""
        size = max(
            self.image_size,
            min(event.height - self.panel_extra_h, event.width // 2 - self.panel_extra_w),
        )
        if size == self.canvas_size:
            return
        self.canvas_size = size
        self.canvas.config(width=size, height=size)
        self.canvas_photo = ImageTk.PhotoImage("L", (size, size))
        self.canvas.itemconfig(self.canvas_item, image=self.canvas_photo)
        self._show_drawing()

    def _bind_shortcuts(self) -> None:
        """Bind keyboard shortcuts for undo, clear, brush, eraser and predict."""
        shortcuts: dict[str, Callable[[], None]] = {
            "<Control-z>": self._undo,
            "<Control-Z>": self._undo,
            "<Delete>": self._clear,
            "<Return>": self._predict,
            "<KP_Enter>": self._predict,
        }
        for letter, action in (
            ("c", self._clear),
            ("b", lambda: self._set_tool("brush")),
            ("e", lambda: self._set_tool("eraser")),
        ):
            # letters arrive as uppercase with Caps Lock on, so bind both
            for key in (letter, letter.upper()):
                shortcuts[f"<Key-{key}>"] = action
                # Tk ignores extra modifiers, so without these Ctrl+C would clear the drawing
                shortcuts[f"<Control-Key-{key}>"] = lambda: None
                shortcuts[f"<Alt-Key-{key}>"] = lambda: None

        for key, action in shortcuts.items():
            self.root.bind(key, lambda e, action=action: action())

    def _load_model(self, name: str) -> None:
        """Choose a model, loading it in the background if it is not cached."""
        self.model_name = name
        self.model = self.model_cache.get(name)
        self.load_error = None
        self._reset_results()
        if self.model is not None:
            self.status_label.config(text=f"loaded: {name}", fg=ACCENT)
            return

        self.status_label.config(text=f"loading: {name}", fg=WARNING)
        if name not in self.loading:
            if not self.loading:
                self.root.after(POLL_MS, self._check_loading)
            self.loading[name] = self.loader.submit(self._read_model, MODELS[name])

    def _check_loading(self) -> None:
        """Collect finished loads and repeat until none are left."""
        for name, future in list(self.loading.items()):
            if future.done():
                del self.loading[name]
                self._finish_loading(name, future)
        if self.loading:
            self.root.after(POLL_MS, self._check_loading)

    def _finish_loading(self, name: str, future: "Future[Any]") -> None:
        """Cache a loaded model and use it if it is still the chosen one."""
        error = future.exception()
        if error is None:
            self.model_cache[name] = future.result()
        else:
            print(f"Failed to load model {name}: {error}")
        if name != self.model_name:
            return  # another model was chosen in the meantime

        if error is None:
            self.model = self.model_cache[name]
            self.status_label.config(text=f"loaded: {name}", fg=ACCENT)
            self._reset_results()  # removes the "still loading" message
            return

        if isinstance(error, ModuleNotFoundError) and error.name == "tensorflow":
            self.load_error = 'TensorFlow is not installed. Run: pip install -e ".[gui,keras]"'
        else:
            self.load_error = f"Could not load the model: {error}"
        self.status_label.config(text=f"error: {name}", fg=ERROR)
        self.conf_label.config(text=self.load_error, fg=ERROR)

    @staticmethod
    def _read_model(info: dict[str, str]) -> Any:
        """Read a model from disk in the background thread, so without using Tkinter."""
        if info["type"] == "keras":
            import tensorflow as tf
            return tf.keras.models.load_model(info["path"])

        import my_cnn
        return my_cnn.Model.load(info["path"])

    def _set_tool(self, tool: str) -> None:
        """Switch between brush and eraser and highlight the active button."""
        self.tool = tool
        if tool == "brush":
            self.btn_brush.config(bg=ACCENT, fg="#ffffff")
            self.btn_eraser.config(bg=SURFACE, fg=TEXT_DIM)
        else:
            self.btn_brush.config(bg=SURFACE, fg=TEXT_DIM)
            self.btn_eraser.config(bg=ACCENT, fg="#ffffff")

    def _to_image(self, event: tk.Event) -> tuple[int, int]:
        """Convert a mouse position on the canvas to (x, y) in the image."""
        scale = self.image_size / self.canvas_size
        return round(event.x * scale), round(event.y * scale)

    def _draw_start(self, event: tk.Event) -> None:
        """Save the drawing for undo and start a stroke with a dot."""
        self.undo_stack.append(self.image.copy())
        self._reset_results()

        x, y = self._to_image(event)
        color = 255 if self.tool == "brush" else 0
        r = self.brush_radius
        self.draw_engine.ellipse([x - r, y - r, x + r, y + r], fill=color)
        self.last_x, self.last_y = x, y
        self._show_drawing()

    def _draw_move(self, event: tk.Event) -> None:
        """Continue the stroke with a line from the last mouse position."""
        if self.last_x is None or self.last_y is None:
            return

        x, y = self._to_image(event)
        color = 255 if self.tool == "brush" else 0
        r = self.brush_radius
        # the ellipse below is 2r + 1 px wide, the line must match it or the joints stick out
        self.draw_engine.line([(self.last_x, self.last_y), (x, y)], fill=color, width=r * 2 + 1)
        self.draw_engine.ellipse([x - r, y - r, x + r, y + r], fill=color)
        self.last_x, self.last_y = x, y
        self._show_drawing()

    def _draw_end(self, event: tk.Event | None = None) -> None:
        """End the stroke, also when undo, clear or predict interrupts it."""
        self.last_x = None
        self.last_y = None

    def _show_drawing(self) -> None:
        """Show the image on the canvas, enlarged to the canvas size."""
        size = (self.canvas_size, self.canvas_size)
        self.canvas_photo.paste(self.image.resize(size, resample=Image.Resampling.BILINEAR))

    def _undo(self) -> None:
        """Restore the drawing from before the last stroke or clear."""
        if not self.undo_stack:
            return
        self._draw_end()
        self.image = self.undo_stack.pop()
        self.draw_engine = ImageDraw.Draw(self.image)
        self._show_drawing()
        self._reset_results()

    def _clear(self) -> None:
        """Erase the drawing and the prediction."""
        self._draw_end()
        if self.image.getbbox() is not None:
            self.undo_stack.append(self.image.copy())
        self.image = Image.new("L", (self.image_size, self.image_size), color=0)
        self.draw_engine = ImageDraw.Draw(self.image)
        self._show_drawing()
        self._reset_results()

    def _reset_results(self) -> None:
        """Clear the predicted digit, preview and probability bars."""
        self.digit_label.config(text="-", fg=TEXT_LIGHT)
        self.conf_label.config(text=HINT, fg=TEXT_DIM)
        self.preview_canvas.delete("all")
        self.probs = None
        self._draw_prob_bars()

    def _predict(self) -> None:
        """Classify the drawing and show the results."""
        self._draw_end()
        if self.model is None:
            if self.load_error is not None:
                self.conf_label.config(text=self.load_error, fg=ERROR)
            else:
                self.conf_label.config(text="The model is still loading", fg=WARNING)
            return

        prepared = preprocess(self.image)
        if prepared is None:
            self._reset_results()
            self.conf_label.config(text="Canvas is empty", fg=WARNING)
            return
        final_img, tensor = prepared

        preview_scaled = final_img.resize((84, 84), resample=Image.Resampling.NEAREST)
        self.preview_photo = ImageTk.PhotoImage(preview_scaled)
        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(0, 0, image=self.preview_photo, anchor="nw")

        if MODELS[self.model_name]["type"] == "keras":
            # for a single image a direct call is faster than predict()
            pred = np.asarray(self.model(tensor, training=False))
        else:
            pred = self.model.predict(tensor)

        self.probs = pred.flatten()
        digit = int(np.argmax(self.probs))
        confidence = float(self.probs[digit]) * 100

        self.digit_label.config(text=str(digit), fg=ACCENT)
        self.conf_label.config(text=f"Digit {digit}  ({confidence:.1f}% confidence)", fg=ACCENT)
        self._draw_prob_bars()

    def _draw_prob_bars(self) -> None:
        """Draw one bar per digit from probs and highlight the most probable one."""
        self.prob_canvas.delete("all")
        w = self.prob_canvas.winfo_width()
        h = self.prob_canvas.winfo_height()
        if w <= 1:
            return  # not shown yet, <Configure> will call this again

        probs = self.probs
        top_digit = int(np.argmax(probs)) if probs is not None else -1

        # the rows fill the whole height; bars and text grow with them up to a limit
        row_h = (h - 8) / 10
        zoom = min(max(row_h / 24, 1.0), 1.8)
        half_bar = 5 * zoom
        label_size = round(10 * zoom)
        pct_size = round(9 * zoom)

        bar_x = round(30 * zoom)
        # leave room for the widest percentage, which depends on the screen DPI
        pct_w = tkfont.Font(font=("Segoe UI", pct_size, "bold")).measure("100.0%")
        bar_w = max(120, w - bar_x - pct_w - 20)

        for digit in range(10):
            y = 4 + (digit + 0.5) * row_h  # middle of the row
            p = float(probs[digit]) if probs is not None else 0.0
            is_winner = digit == top_digit
            weight = "bold" if is_winner else "normal"

            label_fg = "#ffffff" if is_winner else TEXT_MUTED
            self.prob_canvas.create_text(
                bar_x // 2, y, text=str(digit), fill=label_fg, font=("Segoe UI", label_size, weight)
            )
            self.prob_canvas.create_rectangle(
                bar_x, y - half_bar, bar_x + bar_w, y + half_bar, fill="#26262d", outline=""
            )

            filled_len = int(p * bar_w)
            if filled_len > 0:
                bar_color = ACCENT if is_winner else "#3f3f4a"
                self.prob_canvas.create_rectangle(
                    bar_x, y - half_bar, bar_x + filled_len, y + half_bar, fill=bar_color, outline=""
                )

            pct_str = f"{p * 100:5.1f}%" if probs is not None else "  --.-%"
            pct_fg = TEXT_LIGHT if is_winner else TEXT_MUTED
            self.prob_canvas.create_text(
                bar_x + bar_w + 10, y, text=pct_str, fill=pct_fg, font=("Segoe UI", pct_size, weight), anchor="w"
            )


if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognizerApp(root)
    root.mainloop()
