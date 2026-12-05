# Classificação em Tempo Real com Webcam (Keras / Teachable Machine)

Script Python que captura vídeo em tempo real a partir da webcam e classifica cada frame usando o modelo Keras (`keras_model.h5`) exportado pelo Google Teachable Machine.

## Classes do Modelo

Definidas em `labels.txt`:

- `0 Aberta`
- `1 Fechada`
- `2 Vazio`

## Estrutura da Pasta

```text
.
├── app.py           # Script principal de captura de webcam e classificação
├── keras_model.h5   # Modelo treinado exportado em formato Keras HDF5
├── labels.txt       # Lista de classes do modelo
├── README.md        # Documentação do projeto
└── .venv/           # Ambiente virtual Python com as dependências instaladas
```

## Requisitos

- Python **3.12** (necessário para compatibilidade com TensorFlow)
- Webcam funcional
- Bibliotecas Python:
  - `tensorflow`
  - `tf-keras` (necessário para carregar modelos `.h5` do Teachable Machine no TensorFlow 2.16+)
  - `opencv-python`
  - `numpy`

### Criar/recriar o ambiente virtual (caso necessário)

O ambiente virtual `.venv` já está configurado nesta pasta. Se precisares de o recriar do zero:

Com `uv`:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python tensorflow tf-keras opencv-python numpy
```

Ou com `python3.12` e `pip`:

```bash
python3.12 -m venv .venv
.venv/bin/pip install tensorflow tf-keras opencv-python numpy
```

## Como Executar

Executar com a webcam principal (índice `0`):

```bash
.venv/bin/python app.py
```

Se tiveres mais do que uma câmara ligada, indica o índice com `--camera`:

```bash
.venv/bin/python app.py --camera 1
```

Para ver as opções disponíveis:

```bash
.venv/bin/python app.py --help
```

### Como Sair

- Premir **`q`** ou **`ESC`** na janela de vídeo
- Fechar a janela no botão `X`
- Premir **`Ctrl+C`** no terminal

## Como Funciona

1. Carrega as etiquetas de `labels.txt` e o modelo `keras_model.h5` através do `tf_keras`.
2. Captura frames contínuos da webcam via OpenCV (`cv2.VideoCapture`).
3. Para cada frame:
   - Converte de BGR para RGB.
   - Faz um recorte quadrado centrado (*center-crop*) para preservar a proporção da imagem.
   - Redimensiona para `224x224` e normaliza os píxeis para o intervalo `[-1, 1]`.
   - Executa a inferência com `model(data, training=False)` para obter baixa latência.
4. Apresenta a classe prevista e a percentagem de confiança sobre o vídeo e no terminal.

## Notas e Resolução de Problemas

- **Aviso `failed call to cuInit` / `CUDA error`**: É normal em computadores sem GPU NVIDIA; o TensorFlow executa automaticamente em CPU sem afetar o funcionamento.
- **Erro ao abrir a webcam**: Verifica se outra aplicação está a usar a câmara ou tenta outro índice (ex.: `--camera 1` ou `--camera 2`).
- **Erro de compatibilidade com Keras 3**: O script usa `tf_keras` e define `TF_USE_LEGACY_KERAS=1` porque modelos `.h5` antigos do Teachable Machine não são diretamente compatíveis com o carregador do Keras 3.
