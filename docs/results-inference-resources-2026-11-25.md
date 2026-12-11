# Custo de inferência com todos os dados preparados — 25/11/2026

Foram processadas **3,193,715 janelas**, em **565,565 fluxos**, nos 51 datasets únicos: **1,036.4 MiB de CSVs**. Todos os casos recebem exatamente a mesma população, incluindo janelas ambíguas. O uso de dados de treino neste ensaio serve apenas para medir recursos; não se calcula acurácia.

Hardware: Intel(R) Core(TM) Ultra 9 185H; 22 CPUs lógicas. GPU: NVIDIA GeForce RTX 4080 Laptop GPU. Memória física do host: 30.7 GiB.

## Tempo e vazão medidos

A classificação inclui lotes de 1.024, o cálculo dos escores, decisão de classe e, na CNN CUDA, transferências CPU/GPU. A coluna total também inclui imports, carga/aquecimento do modelo, leitura/ordenação dos CSVs e preparação das entradas. Não inclui decodificação de PCAPs nem extração das medidas a partir dos pacotes.

| Caso | Classificação (s) | Total (s) | Janelas/s, classificação | Janelas/s, total |
| --- | ---: | ---: | ---: | ---: |
| xgboost-cpu-1 | 94.42 | 108.88 | 33,826 | 29,332 |
| xgboost-cpu-6 | 42.71 | 58.58 | 74,774 | 54,520 |
| cnn-cpu-6 | 51.11 | 70.77 | 62,485 | 45,126 |
| cnn-cuda-6 | 4.61 | 20.86 | 692,713 | 153,128 |

## CPU, RAM e VRAM

Núcleos médios são segundos de CPU do processo divididos pelo tempo real da classificação: 1,0 corresponde aproximadamente a um núcleo ocupado. RAM é o pico de RSS do processo inteiro, incluindo Python, bibliotecas, CSVs, entradas e modelo; não somente os pesos. VRAM é o pico do alocador PyTorch depois do aquecimento; a memória reservada inclui cache.

| Caso | Núcleos médios na classificação | CPU s / milhão de janelas | Pico RAM (MiB) | Pico VRAM alocada / reservada (MiB) |
| --- | ---: | ---: | ---: | ---: |
| xgboost-cpu-1 | 1.00 | 29.6 | 503.8 | — |
| xgboost-cpu-6 | 5.95 | 79.5 | 497.5 | — |
| cnn-cpu-6 | 5.97 | 95.5 | 832.4 | — |
| cnn-cuda-6 | 0.99 | 1.4 | 1373.6 | 24.4 / 46.0 |

A utilização amostrada da GPU durante a classificação teve média **7.3%** e máximo **36%**. São leituras do dispositivo inteiro via nvidia-smi, não uso exclusivo por processo. Há amostras de RAM a cada 50 ms e de GPU aproximadamente a cada 0,5 s mais o tempo da consulta; a série está em telemetry.csv. O pico amostrado de memória usada do dispositivo inteiro foi **284 MiB**, incluindo contexto CUDA e possíveis usos externos, além das alocações rastreadas pelo PyTorch.

## Custo por etapa

| Caso | Imports/modelo/aquecimento (s) | Leitura/ordenação (s) | Entradas/contexto (s) | Classificação (s) |
| --- | ---: | ---: | ---: | ---: |
| xgboost-cpu-1 | 2.80 | 9.66 | 1.89 | 94.42 |
| xgboost-cpu-6 | 1.80 | 11.67 | 2.25 | 42.71 |
| cnn-cpu-6 | 2.65 | 12.14 | 4.71 | 51.11 |
| cnn-cuda-6 | 3.29 | 9.14 | 3.68 | 4.61 |

## Modelos e verificações

O XGBoost tem **400 rodadas de boosting e 3,200 árvores** (saídas multiclasse), não apenas uma árvore por rodada. A CNN tem **125,192 parâmetros**. Os checkpoints ocupam 10.19 MiB e 0.49 MiB, respectivamente.

Os digests das previsões XGBoost de 1 e 6 threads coincidem. Os digests CNN CPU/GPU diferem; diferenças numéricas entre backends podem afetar decisões próximas do empate. Cada caso verifica a identidade do checkpoint e dos datasets antes/depois. As previsões são agregadas, sem sobrescrever modelos, dados ou avaliações anteriores.

## O que isto permite concluir

Estes números medem o custo local de classificar entradas já extraídas. A GPU não é requisito para inferência: os casos CPU efetivamente percorrem toda a população. Os resultados não medem Gbit/s de inspeção, custo de captura/extração, rastreio de conexões em escala de operadora ou latência para decidir um bloqueio. Bytes de CSV não são bytes originais da rede e as janelas de diferentes fluxos sobrepõem-se no tempo.

É uma passagem completa por configuração, com tempos por dataset registrados, não uma repetição de benchmarks independentes. O cache de arquivos pode favorecer casos posteriores; carga externa, temperatura e gerenciamento de energia do notebook também influenciam. Os fluxos são processados um dataset por vez, limitando RAM; este pico não representa guardar toda a campanha simultaneamente. Os modelos continuam retrospectivos, com contexto futuro e estatísticas de fluxo completo.

Comandos, escopo e coleta em `experiments/inference-resources-20261125/README.md`. Resultados brutos em `artifacts/benchmarks/inference-resources-20261125/`.
