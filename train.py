# train.py
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

def main():
    # 1. Cargar dataset
    iris = load_iris()
    X = iris.data  # 4 features
    y = iris.target  # 0,1,2

    # 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # 3. Escalado
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Guardar scaler
    joblib.dump(scaler, "scaler_iris.pkl")

    # 4. Preparar etiquetas para Keras (one-hot)
    y_train_cat = to_categorical(y_train, num_classes=3)
    y_test_cat = to_categorical(y_test, num_classes=3)

    # 5. Definir modelo (mínimo 1 capa oculta)
    model = Sequential([
        Dense(16, input_shape=(X_train_scaled.shape[1],), activation='relu'),
        Dense(12, activation='relu'),  # segunda capa oculta (opcional)
        Dense(3, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    # 6. Entrenamiento
    history = model.fit(
        X_train_scaled, y_train_cat,
        validation_data=(X_test_scaled, y_test_cat),
        epochs=50, batch_size=8, verbose=2
    )

    # 7. Evaluar y guardar model
    loss, acc = model.evaluate(X_test_scaled, y_test_cat, verbose=0)
    print(f"Test loss: {loss:.4f}, Test accuracy: {acc:.4f}")

    model.save("modelo_iris.h5")
    print("Modelo guardado como modelo_iris.h5")

    # 8. Predicciones y matriz de confusión
    y_pred_prob = model.predict(X_test_scaled)
    y_pred = np.argmax(y_pred_prob, axis=1)

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:\n", cm)
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    # 9. Guardar figura matriz de confusión
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_title("Matriz de confusión - Iris")
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_xticks([0,1,2])
    ax.set_yticks([0,1,2])
    ax.set_xticklabels(iris.target_names, rotation=45)
    ax.set_yticklabels(iris.target_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white", fontsize=12)
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig("confusion.png")
    print("Matriz de confusión guardada en confusion.png")

    # (Opcional) guardar historial de entrenamiento
    pd.DataFrame(history.history).to_csv("history.csv", index=False)
    print("Historial guardado en history.csv")

if __name__ == "__main__":
    main()
