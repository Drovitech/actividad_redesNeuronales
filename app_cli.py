# app_cli.py
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
import argparse
import sys

def predict_from_array(model, scaler, arr):
    arr = np.array(arr, dtype=float).reshape(1, -1)
    arr_scaled = scaler.transform(arr)
    prob = model.predict(arr_scaled)
    pred = np.argmax(prob, axis=1)[0]
    return pred, prob[0]

def main():
    parser = argparse.ArgumentParser(description="CLI para predecir Iris con modelo Keras")
    parser.add_argument("--input-csv", help="Archivo CSV con columnas: sepal length,sepal width,petal length,petal width")
    parser.add_argument("--manual", nargs=4, metavar=('SL','SW','PL','PW'),
                        help="Ingresar 4 valores manualmente: sepal_length sepal_width petal_length petal_width")
    args = parser.parse_args()

    # Cargar scaler y modelo
    try:
        scaler = joblib.load("scaler_iris.pkl")
        model = load_model("modelo_iris.h5")
    except Exception as e:
        print("Error cargando modelo/scaler:", e)
        sys.exit(1)

    target_names = ['setosa', 'versicolor', 'virginica']

    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        # esperar columnas en el orden correcto o manejar por índice
        for idx, row in df.iterrows():
            arr = row.values[:4]
            pred, prob = predict_from_array(model, scaler, arr)
            print(f"Fila {idx}: predicción = {target_names[pred]}, probabilidades = {prob}")
    elif args.manual:
        arr = args.manual
        pred, prob = predict_from_array(model, scaler, arr)
        print(f"Predicción = {target_names[pred]}, probabilidades = {prob}")
    else:
        print("Modo interactivo. Ingresa 4 valores separados por espacios (SL SW PL PW):")
        vals = input().strip().split()
        if len(vals) != 4:
            print("Se requieren 4 valores.")
            sys.exit(1)
        pred, prob = predict_from_array(model, scaler, vals)
        print(f"Predicción = {target_names[pred]}, probabilidades = {prob}")

if __name__ == "__main__":
    main()
