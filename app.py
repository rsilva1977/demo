"""Classificação de imagens em tempo real a partir da webcam usando um modelo Keras (.h5).

O modelo foi exportado pelo Teachable Machine (formato Keras 2 / HDF5) e classifica
cada frame da câmara numa das classes definidas em ``labels.txt``.
gadsa dsa sdas dga sdg asdg asdg sa dg sadg asd gsad gasdgasd g sadg asdg asd sdag sa dgsa gsg 
"""

import argparse
import os
import sys
from pathlib import Path

# Reduz mensagens informativas do TensorFlow no terminal (mostra apenas erros/avisos graves)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# Ativa o modo legacy do Keras 2 para compatibilidade com modelos .h5 do Teachable Machine
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import cv2
import numpy as np

# Usa tf_keras (Keras 2) no TensorFlow 2.16+; faz fallback para keras em versões anteriores
try:
    from tf_keras.models import load_model
except ImportError:
    from keras.models import load_model

# Desativa notação científica ao imprimir arrays NumPy para facilitar a leitura
np.set_printoptions(suppress=True)

# Caminhos resolvidos relativamente à pasta onde este script se encontra
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "keras_model.h5"
LABELS_PATH = BASE_DIR / "labels.txt"
WINDOW_NAME = "Webcam - Classificacao"


def preprocess_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """Pré-processa um frame da webcam para o formato esperado pelo modelo.

    Passos aplicados (iguais aos usados pelo Teachable Machine no treino):
    1. Converte o espaço de cores de BGR (OpenCV) para RGB.
    2. Recorta um quadrado centrado para manter a proporção sem distorcer a imagem.
    3. Redimensiona para 224x224 píxeis.
    4. Normaliza os valores dos píxeis de [0, 255] para [-1.0, 1.0].
    5. Adiciona a dimensão de batch: (224, 224, 3) -> (1, 224, 224, 3).
    """
    # O OpenCV captura em BGR, mas o modelo foi treinado em RGB
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Calcula o maior quadrado possível centrado no frame
    h, w = rgb.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    cropped = rgb[top : top + side, left : left + side]

    # Redimensiona para o tamanho de entrada do modelo (224x224)
    resized = cv2.resize(cropped, (224, 224), interpolation=cv2.INTER_AREA)

    # Normaliza de [0, 255] para [-1, 1] em float32
    normalized = (resized.astype(np.float32) / 127.5) - 1.0

    # Adiciona o eixo do batch (1 imagem de cada vez)
    return np.expand_dims(normalized, axis=0)


def parse_args() -> argparse.Namespace:
    """Lê os argumentos passados na linha de comandos."""
    parser = argparse.ArgumentParser(
        description="Classifica imagens em tempo real a partir da webcam."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Índice da webcam (por omissão: 0).",
    )
    return parser.parse_args()


def main() -> None:
    """Carrega o modelo e as etiquetas, abre a webcam e executa classificação em tempo real."""
    args = parse_args()

    # Carrega os nomes das classes a partir de labels.txt (ex.: "0 Aberta" -> "Aberta")
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        class_names = [line.strip().split(" ", 1)[-1] for line in f if line.strip()]

    # Carrega o modelo treinado sem compilar (apenas necessário para inferência)
    model = load_model(MODEL_PATH, compile=False)

    # Inicializa a captura de vídeo na webcam escolhida
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        print(
            f"Erro: não foi possível abrir a webcam (índice {args.camera}).",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Webcam iniciada. Prima 'q' ou ESC na janela de vídeo para sair.")

    try:
        while True:
            # Captura um frame da webcam
            ret, frame = camera.read()
            if not ret or frame is None:
                print("Erro: não foi possível ler imagem da webcam.", file=sys.stderr)
                break

            # Pré-processa o frame e executa inferência direta (mais rápido que model.predict em loop)
            data = preprocess_frame(frame)
            prediction = model(data, training=False).numpy()

            # Obtém a classe com maior probabilidade e a respetiva confiança
            index = int(np.argmax(prediction))
            class_name = class_names[index]
            confidence_score = float(prediction[0][index])

            # Mostra o resultado atualizado na mesma linha do terminal
            label_text = f"{class_name}: {confidence_score * 100:.1f}%"
            print(
                f"\rClass: {class_name:<15} | Confidence Score: {confidence_score * 100:5.1f}%",
                end="",
                flush=True,
            )

            # Desenha uma barra preta no topo do frame para melhorar o contraste do texto
            display_frame = frame.copy()
            cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], 48), (0, 0, 0), -1)
            cv2.putText(
                display_frame,
                label_text,
                (12, 33),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            # Exibe a imagem anotada na janela do OpenCV
            cv2.imshow(WINDOW_NAME, display_frame)

            # Termina se o utilizador premir 'q', 'Q', ESC (27) ou fechar a janela
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        # Permite sair de forma limpa com Ctrl+C no terminal
        pass
    finally:
        # Garante a libertação da webcam e o fecho das janelas mesmo em caso de erro
        print()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
