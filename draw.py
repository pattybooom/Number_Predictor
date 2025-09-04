import tkinter as tk 
from PIL import Image, ImageOps, ImageGrab, ImageFilter
import numpy as np
import re
import os

#import weights and biases
WEIGHTS_FILE = "./final_weights_biases.txt"

#parsing
def parse_weights_file(path):
    file = open(path,'r')
    text = file.read()

    # Split into blocks after each header in the text file
    pattern = r"(Dense\d+ (?:Weights|Biases):)" #dense[1 ore more digits] [either 1 of weights or biases]
    parts = re.split(pattern, text) #splits the text at every pattern (every header)
    sections = {}

    for i in range(1, len(parts), 2):  # headers are at odd indices
        header = parts[i].strip()
        body = parts[i+1]
        toks = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", body) #matches any decimal number e.g. 4.6 or -5 for each body
        sections[header] = np.array([float(t) for t in toks], dtype=np.float32)

    # Reshape each section
    d1w = sections["Dense1 Weights:"].reshape((784, 64))
    d1b = sections["Dense1 Biases:"].reshape((1, 64))
    d2w = sections["Dense2 Weights:"].reshape((64, 16))
    d2b = sections["Dense2 Biases:"].reshape((1, 16))
    d3w = sections["Dense3 Weights:"].reshape((16, 10))
    d3b = sections["Dense3 Biases:"].reshape((1, 10))

    return (d1w, d1b), (d2w, d2b), (d3w, d3b)



# Activation functions
def relu(x):
    return np.maximum(x, 0.0)

def softmax(x):
    exp = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp / np.sum(exp, axis=1, keepdims=True)

#goes through a forward pass 
def predict_from_flat(x_flat, params):
    """
    x_flat: shape (1,784) float32
    params: tuple of ((d1w,d1b),(d2w,d2b),(d3w,d3b))
    """
    (d1w,d1b),(d2w,d2b),(d3w,d3b) = params
    z1 = np.dot(x_flat, d1w) + d1b  # (1,64)
    a1 = relu(z1)
    z2 = np.dot(a1, d2w) + d2b     # (1,16)
    a2 = relu(z2)
    z3 = np.dot(a2, d3w) + d3b     # (1,10)
    probs = softmax(z3)
    pred = int(np.argmax(probs, axis=1)[0])
    confidence = float(np.max(probs))
    return pred, confidence, probs

# GUI drawing app
class DrawApp:
    def __init__(self, root, params):
        self.root = root
        self.params = params
        self.root.title("MNIST Draw & Predict")
        self.canvas_size = 840  # 30x scale for easier drawing
        self.bg = "black"
        self.fg = "white"
        self.brush_size = 40

        self.canvas = tk.Canvas(root, width=self.canvas_size, height=self.canvas_size, bg=self.bg)
        self.canvas.grid(row=0, column=0, columnspan=4, padx=10, pady=10)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<Button-1>", self.draw)

        self.predict_btn = tk.Button(root, text="Predict", command=self.on_predict)
        self.predict_btn.grid(row=1, column=0, sticky="ew", padx=5, pady=5)

        self.clear_btn = tk.Button(root, text="Clear", command=self.clear)
        self.clear_btn.grid(row=1, column=1, sticky="ew", padx=5, pady=5)

        self.save_btn = tk.Button(root, text="Save 28x28", command=self.save_28)
        self.save_btn.grid(row=1, column=2, sticky="ew", padx=5, pady=5)

        self.label_var = tk.StringVar()
        self.label_var.set("Draw a digit and click Predict")
        self.label = tk.Label(root, textvariable=self.label_var, font=("Helvetica", 14))
        self.label.grid(row=1, column=3, sticky="w", padx=5)

        self.pred = 0

    
    def draw(self, event):
        x1 = event.x - self.brush_size
        y1 = event.y - self.brush_size
        x2 = event.x + self.brush_size
        y2 = event.y + self.brush_size
        self.canvas.create_oval(x1, y1, x2, y2, fill=self.fg, outline=self.fg)
        
        

    def clear(self):
        self.canvas.delete("all")
        self.label_var.set("Draw a digit and click Predict")

    def get_canvas_image(self):
        # Get the canvas as a PIL image
        self.root.update()
        x = self.root.winfo_rootx() + self.canvas.winfo_x()
        y = self.root.winfo_rooty() + self.canvas.winfo_y()
        x2 = x + self.canvas_size
        y2 = y + self.canvas_size
        img = ImageGrab.grab(bbox=(x, y, x2, y2)).convert("L")  # grayscale
        return img

    def preprocess_for_mnist(self, pil_img):
        """
        Convert canvas image -> 28x28 numpy row vector with the same preprocessing:
        (pixel - 127.5) / 127.5  so approx range [-1, 1]
        Also invert because drawing is white on black but MNIST is white(>0) on black(0).
        """
        img = pil_img.resize((28,28), Image.LANCZOS)
   
        # optional slight blur to smooth strokes - makes it look more like the dataset
        img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
        arr = np.asarray(img).astype(np.float32)

        # normalize similar to your training preprocessing
        arr = (arr - 127.5) / 127.5
        flat = arr.reshape(1, -1)
        return flat

    def save_28(self):
        img = self.get_canvas_image().resize((28,28), Image.LANCZOS)
        path = f"./saved/last{self.pred}.png"
        img.save(path)
        self.label_var.set(f"Saved 28x28 -> {path}")

    def on_predict(self):
        img = self.get_canvas_image()
        x = self.preprocess_for_mnist(img)
        self.pred, conf, probs = predict_from_flat(x, self.params)
        self.label_var.set(f"Prediction: {self.pred}   Confidence: {conf:.3f}")

def main():
    if not os.path.exists(WEIGHTS_FILE):
        raise FileNotFoundError(f"Weights file not found: {WEIGHTS_FILE}")
    params = parse_weights_file(WEIGHTS_FILE)
    root = tk.Tk()
    app = DrawApp(root, params)
    root.mainloop()

if __name__ == "__main__":
    main()
