"""Draw a doodle and watch the model's confidence, without spoiling the category.

Usage:
    python doodle_game.py                 # expects doodle_cnn.pt next to this script
    python doodle_game.py path/to/model.pt

How it works:
    - A random category from CATEGORIES is picked and printed in the TERMINAL
      (so you know what to draw), while the window hides it from the audience.
    - Every UPDATE_MS milliseconds the model looks at the canvas and the window shows
      its probability that the drawing is the secret category (Model's Confidence).
    - "Reveal" shows the category in the window, "Next" starts a new round.
"""

import random
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

# ----------------------------- settings ------------------------------------
# The categories you can be asked to draw. Names must match the ones the model
# was trained on (the .npy file names without ".npy").
CATEGORIES = [
    'full_numpy_bitmap_snowman',
    'full_numpy_bitmap_ice cream',
    'full_numpy_bitmap_lightning',
    'full_numpy_bitmap_cactus',
    'full_numpy_bitmap_banana',
    'full_numpy_bitmap_diamond',
    'full_numpy_bitmap_hat',
    'full_numpy_bitmap_octopus',
    'full_numpy_bitmap_syringe',
    'full_numpy_bitmap_circle',
]

def getCategoryName(category: str):
    return category[18:].capitalize()

MODEL_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("doodle_cnn.pt")
UPDATE_MS = 300             # how often the model is queried
CANVAS_SIZE = 640           # drawing area in pixels
PEN_WIDTH = 12              # thickness of the pen on the canvas
FIT_SIZE = 28               # size the drawing's longest side is scaled to (max 28)
# ---------------------------------------------------------------------------


# Must match the model definition in train.py
class DoodleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 3 * 3, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def load_model(path):
    ckpt = torch.load(path, map_location="cpu")
    class_names = ckpt["class_names"]
    model = DoodleCNN(len(class_names))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, class_names


def preprocess(pil_img):
    """Crop to the drawing, scale it to fit 28x28, centre it, return a tensor.

    Quick, Draw! bitmaps are white strokes on black, scaled to fill the frame,
    so we do the same to the user's drawing.
    """
    arr = np.array(pil_img)
    ys, xs = np.nonzero(arr > 0)
    if len(xs) == 0:
        return None
    crop = pil_img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w, h = crop.size
    scale = FIT_SIZE / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    crop = crop.resize((new_w, new_h), Image.BOX)

    out = Image.new("L", (28, 28), 0)
    out.paste(crop, ((28 - new_w) // 2, (28 - new_h) // 2))
    x = torch.from_numpy(np.array(out, dtype=np.float32) / 255.0)
    return x.view(1, 1, 28, 28)


class DoodleApp:
    def __init__(self, root, model, class_names):
        self.root = root
        self.model = model
        self.class_idx = {c: i for i, c in enumerate(class_names)}
        self.idx_to_class = {v: k for k, v in self.class_idx.items()}

        missing = [c for c in CATEGORIES if c not in self.class_idx]
        if missing:
            raise SystemExit(
                f"These categories are not in the trained model: {missing}\n"
                f"Model knows: {class_names}"
            )

        self.index = -1
        self.target = None
        self.revealed = False
        self.top_predictions = ""
        self.last_pos = None

        root.title("Guess the Image")
        root.resizable(False, False)

        container = ttk.Frame(root)
        container.place(relx=0.5, rely=0.5, anchor="center")

        self.hint_var = tk.StringVar()
        self.cat_var = tk.StringVar()
        self.pred_var = tk.StringVar()

        ttk.Label(container, textvariable=self.hint_var, font=("Arial", 14)).pack()

        square = ttk.Frame(container)
        square.pack(pady=20)

        self.canvas = tk.Canvas(
            square, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black",
            highlightthickness=2, highlightbackground="#222222", cursor="pencil",
        )
        self.canvas.grid(row=0, column=1, padx=4)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        self.bar = ttk.Progressbar(square, length=CANVAS_SIZE, maximum=100, mode="determinate", orient="vertical")
        self.bar.grid(row=0, column=0)

        ttk.Label(container, textvariable=self.cat_var, font=("Arial", 20)).pack()
        ttk.Label(container, textvariable=self.pred_var, font=("Arial", 14)).pack(pady=10)

        buttons = ttk.Frame(container)
        buttons.pack(pady=20)
        ttk.Button(buttons, text="Clear", command=self.clear).grid(row=0, column=0, padx=4)
        ttk.Button(buttons, text="Reveal", command=self.reveal).grid(row=0, column=1, padx=4)
        ttk.Button(buttons, text="Prev", command=self.prev_round).grid(row=0, column=2, padx=4)
        ttk.Button(buttons, text="Next", command=self.next_round).grid(row=0, column=3, padx=4)

        self.next_round()
        self.root.after(UPDATE_MS, self.update_confidence)

    # --------------------------- drawing -----------------------------------
    def new_image(self):
        self.img = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.img)

    def on_press(self, e):
        self.last_pos = (e.x, e.y)
        self.stroke(e.x, e.y, e.x, e.y)

    def on_drag(self, e):
        if self.last_pos:
            self.stroke(*self.last_pos, e.x, e.y)
        self.last_pos = (e.x, e.y)

    def on_release(self, _):
        self.last_pos = None

    def stroke(self, x0, y0, x1, y1):
        r = PEN_WIDTH / 2
        self.canvas.create_line(x0, y0, x1, y1, fill="white", width=PEN_WIDTH,
                                capstyle=tk.ROUND, smooth=True)
        self.draw.line((x0, y0, x1, y1), fill=255, width=PEN_WIDTH)
        for x, y in ((x0, y0), (x1, y1)):
            self.draw.ellipse((x - r, y - r, x + r, y + r), fill=255)

    def clear(self):
        self.canvas.delete("all")
        self.new_image()
        self.bar["value"] = 0

    # --------------------------- game flow ---------------------------------

    def new_round(self):
        self.target = CATEGORIES[self.index]
        self.revealed = False
        self.cat_var.set("Category: ?")
        self.hint_var.set("Guess the Category")
        self.pred_var.set("")
        self.clear()

    def next_round(self):
        if self.index + 1 < len(CATEGORIES):
            self.index += 1
        self.new_round()

    def prev_round(self):
        if self.index > 0:
            self.index -= 1
        self.new_round()

    def reveal(self):
        self.revealed = True
        self.cat_var.set(f"Category: {getCategoryName(self.target.upper())}")
        self.pred_var.set(self.top_predictions)

    # --------------------------- model query -------------------------------
    def update_confidence(self):
        x = preprocess(self.img)
        if x is not None:
            with torch.no_grad():
                probs = torch.softmax(self.model(x), dim=1)[0]
            p = probs[self.class_idx[self.target]].item() * 100
            top3_probs, top3_indices = torch.topk(probs, 3)
            top3 = []
            for prob, idx in zip(top3_probs, top3_indices):
                category = self.idx_to_class[idx.item()]
                percentage = prob.item() * 100
                top3.append(f"{getCategoryName(category)}: {percentage:.2f}%")
            self.top_predictions = " ".join(top3)
            if self.revealed:
                self.pred_var.set(self.top_predictions)

            self.bar["value"] = p
        self.root.after(UPDATE_MS, self.update_confidence)


def main():
    if not MODEL_PATH.exists():
        raise SystemExit(f"Model file not found: {MODEL_PATH.resolve()}")
    model, class_names = load_model(MODEL_PATH)
    root = tk.Tk()
    root.attributes("-fullscreen", True)
    root.bind("<Escape>", lambda e: root.attributes("-fullscreen", False))
    root.configure(bg="#000000")

    style = ttk.Style()
    style.theme_use("clam")   # the default theme ignores most color settings
    style.configure("TLabel", background="#000000", foreground="#ffffff")
    style.configure("TFrame", background="#000000")
    style.configure(
        "Vertical.TProgressbar",
        troughcolor="#000000",      # the empty part
        background="#15ff00",       # the filled part
        bordercolor="#222222",      # outline: match the trough
        lightcolor="#15ff00",       # bevel edges: match the fill
        darkcolor="#15ff00",
        borderwidth=0,
        thickness=30,               # bar height in pixels
    )
    style.configure(
        "TButton",
        background="#111111",
        foreground="#ffffff",
        font=("Arial", 12),
        padding=(18, 8),           # (horizontal, vertical)
        borderwidth=0,
        lightcolor="#111111",
        darkcolor="#111111",
        focuscolor="#111111",       # the dotted ring shown on a focused button
        relief="flat",
    )
    style.map(
        "TButton",
        background=[("pressed", "#111111"), ("active", "#222222")],
        bordercolor=[("pressed", "#111111"), ("active", "#222222")],
        lightcolor=[("pressed", "#111111"), ("active", "#222222")],
        darkcolor=[("pressed", "#111111"), ("active", "#222222")],
    )
    DoodleApp(root, model, class_names)
    root.mainloop()


if __name__ == "__main__":
    main()