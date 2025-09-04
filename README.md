# 🖌️ MNIST Neural Network & Digit Drawing App  

This project combines a **NumPy-based MNIST neural network** (trained from scratch) with an interactive **Tkinter digit drawing app**.  

- Train a **fully-connected neural network** on MNIST using only NumPy.  
- Save the learned **weights & biases** to a text file.  
- Load the trained model in a Tkinter GUI where you can **draw digits** and see real-time predictions.  

---

## ✨ Features
- **MNIST training (NumPy only)**  
  - Custom IDX file parser (no TensorFlow / PyTorch).  
  - Dense layers, ReLU, Softmax.  
  - Loss: Softmax + Categorical Cross-Entropy.  
  - Optimizers: **SGD**, **RMSProp**, **Adam**.  
  - Saves best model to `final_weights_biases.txt`.  

- **Tkinter GUI predictor**  
  - Canvas for digit drawing (black bg, white brush).  
  - Buttons: **Predict**, **Clear**, **Save (28×28)**.  
  - Real-time predictions with confidence scores.  
  - Preprocessing: resizes, blurs, normalizes input like MNIST.  

---

## 🧠 Network Architecture
- Dense1: 784 → 64 (ReLU)  
- Dense2: 64 → 16 (ReLU)  
- Dense3: 16 → 10 (Softmax)  

---













