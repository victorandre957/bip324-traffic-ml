# Esteira causal no ritmo original — prefixo de 60 s (25/11/2026)

PCAP misturado → decodificação → fluxo → janela de 250 ms → 23 entradas causais → classificação. Sem CSVs pré-extraídos durante o replay. Modelos causais separados, com o mesmo split por execução e sem alterar os checkpoints offline.

Todos os casos reproduzem os mesmos 60 segundos iniciais do PCAP reservado `ml-steady-v1-006`: **40.593 pacotes TCP/UDP e 1.360 janelas**. As capturas são reproduzidas no ritmo original, não geradas novamente.

| Caso | CPU média (núcleos) | CPU consumida (s) | Pico RSS (MiB) | Latência p50 / p99 / máxima (s) | Lag ingestão p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| xgboost-cpu-1 | 0.054 | 3.30 | 455.4 | 1.155 / 1.258 / 1.259 | 3.54 |
| cnn-cpu-1 | 0.048 | 2.91 | 688.1 | 1.152 / 1.258 / 1.265 | 1.06 |
| cnn-cpu-6 | 1.771 | 108.01 | 696.8 | 1.152 / 1.257 / 1.262 | 12.05 |
| cnn-cuda-6 | 0.047 | 2.87 | 1245.1 | 1.153 / 1.262 / 1.271 | 1.41 |

Um núcleo corresponde aproximadamente a 100% de CPU por processo. Portanto, 0,05 núcleo equivale a cerca de 5% de um núcleo. Os picos de RAM incluem Python, bibliotecas, modelo e aquecimento.

A latência começa no fim da janela; inclui **1 s de buffer de ordenação de timestamps e até 250 ms de espera por lote**. Isso é configuração da esteira, não um atraso exigido pela BIP324. O lag de ingestão é amostrado a cada 64 pacotes. Não é a latência até uma identificação necessariamente correta de Bitcoin: é o tempo até uma previsão daquela janela.

## Acurácia causal separada

Nos mesmos testes reservados da mistura, o macro F1 dos modelos causais de 23 entradas foi **0,695 no XGBoost e 0,645 na CNN**, contra 0,787/0,811 nos modelos offline. Foram retreinados com oito classes e nenhuma entrada futura; a CNN usa janelas anteriores.

A representação causal escolhida é conservadora, não uma busca pelo melhor modelo online. Os novos resultados de acurácia são sobre as janelas preparadas reservadas. O replay usa exclusivamente pacotes, e uma auditoria de captura completa validou suas entradas e contexto da CNN contra o preparo.

## Limites

Os casos com uma thread acompanharam a carga deste prefixo com baixo uso de CPU. Isso não mede a capacidade em Gbit/s de um ISP. O ensaio completo de replay acelerado de todos os PCAPs disponíveis é separado. Não houve captura live/NIC nem política de bloqueio aplicada. O voto de conexão das avaliações usa a conexão observada inteira, e não demonstra bloqueio imediato.

Reprodução e detalhes: `experiments/online-resources-20261125/README.md`. Dados brutos: `artifacts/benchmarks/online-resources-20261125/paced/`.
