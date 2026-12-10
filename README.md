# tactaContador — Contagem Automatizada de Pontos no Jogo TACTA

Aplicativo Android offline para detecção e contagem automática de pontos por cor no jogo de tabuleiro **TACTA**, utilizando Visão Computacional com **YOLOv8s** exportado para **LiteRT / TensorFlow Lite** (`800×800`).

O sistema identifica simultaneamente as 6 cores de pontuação do baralho sobre a mesa, exibe o placar detalhado por jogador e desenha as caixas delimitadoras diretamente na imagem capturada, operando 100% localmente no smartphone sem necessidade de conexão com a internet.

---

## Arquitetura e Fluxo do Sistema

1. **Coleta e Anotação (`Roboflow`):** dataset anotado com 6 classes (`ponto_aamarelo`, `ponto_azul`, `ponto_rosa`, `ponto_roxo`, `ponto_verde` e `ponto_vermelho`), abrangendo partidas de 2 e 3 jogadores, cartas sobrepostas, diferentes ângulos de captura e variações de iluminação ambiente.
2. **Treinamento e Exportação (`Google Colab` / `Ultralytics`):** treinamento do detector **YOLOv8s** (`11,1M` parâmetros, resolução de entrada `800×800`) e conversão para o formato embarcado **`best.tflite` (`42,7 MB`)**.
3. **Inferência Offline (`Android / Kotlin`):** aplicativo nativo que captura ou carrega a foto da partida, executa a inferência via interpretador TFLite no próprio dispositivo, aplica *Non-Maximum Suppression* (NMS) e contabiliza automaticamente os pontos de cada cor.

---

## Resultados Quantitativos (Conjunto de Teste)

Avaliação realizada no conjunto de teste inédito (**15 imagens**, **1.832 instâncias** de pontos anotados):

| Classe | Imagens | Instâncias | Precisão (`Box P`) | Recall (`R`) | `mAP50` | `mAP50-95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Geral (`all`)** | **15** | **1.832** | **89,7%** | **89,4%** | **91,4%** | **34,3%** |
| Roxo (`ponto_roxo`) | 7 | 305 | 90,2% | 94,1% | **95,8%** | 38,2% |
| Verde (`ponto_verde`) | 7 | 306 | 92,9% | 94,6% | **95,6%** | 40,7% |
| Vermelho (`ponto_vermelho`) | 7 | 335 | 93,1% | 92,2% | **93,8%** | 39,8% |
| Rosa (`ponto_rosa`) | 8 | 337 | 90,6% | 85,4% | **90,4%** | 31,6% |
| Amarelo (`ponto_aamarelo`) | 6 | 303 | 85,4% | 89,1% | **89,1%** | 28,4% |
| Azul (`ponto_azul`) | 6 | 246 | 85,9% | 80,9% | **83,8%** | 27,1% |

> **Nota técnica sobre `mAP50` vs. `mAP50-95`:** Como cada ponto do baralho ocupa uma área muito reduzida no enquadramento completo da mesa (~122 pontos por foto), deslocamentos de apenas 1 a 2 pixels nas bordas da caixa delimitadora reduzem o IoU em limiares rígidos (`0.85–0.95`). Para a tarefa de **contagem**, a métrica determinante é o **`mAP50` (`91,4%`)**, que atesta a localização e classificação correta da grande maioria dos pontos em cenário real.

---

## Testes Práticos no Dispositivo Móvel e Limitações Observadas

Durante os testes em tempo real no aplicativo Android (`tactaContador`), foram observados os seguintes comportamentos:

* **Robustez angular e luminosa:** o modelo manteve contagens precisas mesmo com o smartphone inclinado em relação à mesa e sob iluminação ambiente intensa (ex.: acerto integral de 13 pontos verdes e 6 azuis em superfície clara iluminada).
* **Viés de escala (proximidade excessiva):** ao aproximar demais a câmera de poucas cartas (*close-up*), o modelo deixa de reconhecer os pontos porque o conjunto de treino foi composto majoritariamente por enquadramentos completos da partida.
* **Mudança de domínio (fundo de madeira):** superfícies de madeira com veios e tons quentes aumentam a ocorrência de falsos positivos (especialmente na classe vermelha), pois o treinamento ocorreu predominantemente sobre piso frio e superfícies neutras.

---

## Estrutura do Repositório

```text
├── app_android/              # Código-fonte Kotlin do app Android e modelo best.tflite
├── dataset/                  # Imagens anotadas (train, valid, test) e arquivo data.yaml
├── treinamento_yolo/         # Notebook Colab (.ipynb) de treino/exportação e gráficos de métricas
└── resultados/
    ├── testes_dataset/       # Imagens do conjunto de teste e predições da validação
    └── testes_android/       # Capturas de tela do aplicativo em execução no celular
