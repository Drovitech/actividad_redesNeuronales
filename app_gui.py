# app_gui.py
import tkinter as tk
from tkinter import messagebox
import joblib
from tensorflow.keras.models import load_model
import numpy as np

TARGETS = ['setosa', 'versicolor', 'virginica']

class IrisApp:
    def __init__(self, root):
        self.root = root
        root.title("Predictor Iris - NN simple")
        labels = ['sepal length', 'sepal width', 'petal length', 'petal width']
        self.entries = []
        for i, lab in enumerate(labels):
            tk.Label(root, text=lab).grid(row=i, column=0, padx=5, pady=5)
            e = tk.Entry(root)
            e.grid(row=i, column=1, padx=5, pady=5)
            self.entries.append(e)
        tk.Button(root, text="Predecir", command=self.predict).grid(row=4, column=0, columnspan=2, pady=10)
        # Cargar modelos
        try:
            self.scaler = joblib.load("scaler_iris.pkl")
            self.model = load_model("modelo_iris.h5")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo cargar modelo: {e}")
            root.quit()

    def predict(self):
        try:
            vals = [float(e.get()) for e in self.entries]
            arr = np.array(vals).reshape(1, -1)
            arr_scaled = self.scaler.transform(arr)
            prob = self.model.predict(arr_scaled)[0]
            pred = np.argmax(prob)
            messagebox.showinfo("Resultado", f"Predicción: {TARGETS[pred]}\nProbabilidades: {prob}")
        except Exception as e:
            messagebox.showerror("Error", f"Entrada inválida: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = IrisApp(root)
    root.mainloop()
