# Pacotes até classificação: esteira causal — 25/11/2026

## O que mudou

Este ensaio **decodifica o PCAP misturado, separa fluxos, fecha janelas e executa os modelos na mesma passagem**. Não lê CSVs de features durante o replay. Usa modelos retreinados com 23 entradas causais, sem leads, totais do fluxo completo ou resumos finais da abertura. A CNN recebe a janela atual e os oito buckets anteriores; os pesos e modelos offline foram preservados.

Há dois ensaios: replay acelerado de todos os PCAPs originais disponíveis e um prefixo de 60 s reproduzido no ritmo original para cada configuração isolada. São reproduções de arquivos existentes, não novas simulações ou captura live.

## Todos os PCAPs disponíveis, esteira compartilhada

**40 PCAPs**, **13.99 GiB**, **70,816,619 pacotes TCP/UDP** e **2,325,696 janelas**. As capturas somam 31.04 horas. Faltam os PCAPs originais de 11 dos 51 datasets preparados; eles não foram reconstruídos nem substituídos por CSV neste ensaio. O benchmark offline anterior percorreu os 51 datasets.

Parsing, separação e medidas são compartilhados, seguidos por XGBoost na CPU (uma thread) e CNN na GPU. O tempo total inclui as duas classificações, serializadas para cada lote. O pico de RAM abaixo é do processo combinado.

| Medida | Resultado |
| --- | ---: |
| Tempo da esteira, excluindo carga/aquecimento | 2405.00 s |
| CPU consumida | 2400.34 s |
| Núcleos médios | 1.00 |
| Pacotes TCP/UDP por segundo de processamento | 29,446 |
| Janelas classificadas por segundo da esteira | 967 |
| Velocidade relativa à duração das capturas | 46.5× |
| Pico de RSS do processo | 1363.4 MiB |
| Pico PyTorch alocado / reservado na GPU | 14.9 / 24.0 MiB |
| Maior quantidade de estados de fluxo simultâneos num PCAP | 17,001 |

| Classificador no replay compartilhado | Tempo de inferência | CPU consumida |
| --- | ---: | ---: |
| cnn | 369.75 s | 367.63 s |
| xgboost | 978.98 s | 982.15 s |

A GPU teve utilização amostrada média de **2.39%**, pico de **4%** e pico de memória do dispositivo de **262 MiB**. Estes valores são do dispositivo inteiro, incluindo contexto CUDA e possíveis outros usos; diferem das alocações do PyTorch na tabela.

O volume em GiB identifica arquivos PCAP completos, incluindo seus cabeçalhos. Não é um ensaio de porta Ethernet, perdas de NIC ou vazão sustentada de uma operadora. A velocidade relativa usa durações somadas de workloads distintos; não equivale a essa quantidade de links simultâneos.

## Replay no ritmo original: 60 segundos

Cada configuração roda em processo separado no prefixo do mesmo PCAP reservado (`ml-steady-v1-006`). O parser e os modelos trabalham durante a chegada simulada dos pacotes, com deadlines de fechamento e lote. O reorder buffer acrescenta 1 s e a espera máxima por lote é 250 ms. Latência é medida do fim da janela ao término da previsão, sem usar o fim da conexão.

| Caso | Pacotes | Janelas | Núcleos médios durante replay | Pico RAM (MiB) | Latência p50 / p99 / máxima (s) | Lag de ingestão p99 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| xgboost-cpu-1 | 40,593 | 1,360 | 0.054 | 455.4 | 1.155 / 1.258 / 1.259 | 0.0035 |
| cnn-cpu-1 | 40,593 | 1,360 | 0.048 | 688.1 | 1.152 / 1.258 / 1.265 | 0.0011 |
| cnn-cpu-6 | 40,593 | 1,360 | 1.771 | 696.8 | 1.152 / 1.257 / 1.262 | 0.0120 |
| cnn-cuda-6 | 40,593 | 1,360 | 0.047 | 1245.1 | 1.153 / 1.262 / 1.271 | 0.0014 |

O lag é amostrado a cada 64 pacotes. A sustentação vale para o ritmo observado neste prefixo, não para qualquer taxa de chegada. Pico de RAM inclui importações/modelo e aquecimento. Medições de GPU são do dispositivo ou do alocador PyTorch conforme indicado nas saídas brutas.

## Acurácia dos modelos causais

Retreino com os mesmos 51 datasets e split anterior por execução, mantendo as 12 execuções de teste fora do ajuste. A tabela usa as janelas preparadas reservadas, com representação causal. Ela não reutiliza as pontuações dos modelos de 34 entradas.

| Modelo | Pontuação média por classe | Precisão v2 por janela | Recall v2 por janela | Ruído/v1 chamado v2 |
| --- | ---: | ---: | ---: | ---: |
| xgboost | 0.695 | 0.9910 | 0.9977 | 703 / 558,480 |
| cnn | 0.645 | 0.9684 | 0.9972 | 2,513 / 558,480 |

**Estas não são métricas de uma política de bloqueio após poucos segundos.** O voto por fluxo salvo nas avaliações agrega as janelas ao longo da conexão, mesmo com previsões individuais causais. Um bloqueador precisa de limiar, número de observações e avaliação de falsos positivos versus tempo até decidir.

## Validação e limites

- Cinco testes de causalidade/paridade passaram, incluindo emissão por temporizador durante silêncio da rede. A auditoria do PCAP reservado comparou todas as 38.541 janelas geradas de 1.174.294 pacotes às entradas preparadas. A auditoria não é benchmark de RAM/tempo: abre referências separadamente.
- Fluxos usam IP/porta apenas para agrupamento. Endereços, portas e rótulos não entram nos modelos.
- Há timeout ocioso de 3.600 s e contadores de sessão por chave até o fim de cada arquivo. Memória/tabelas de sessão ainda precisam de endurecimento para execução indefinida.
- O parser é Python e suporta os mesmos enlaces/protocolos do extrator atual; fragmentos e tráfego não suportado são contabilizados. Reordenação TCP e accounting mantêm as limitações do contrato high-water.
- Uma passagem por workload/caso; não são intervalos de confiança entre execuções independentes. CPU, GPU, temperatura, cache de arquivos e outras tarefas do notebook influenciam os resultados.
- A seleção causal de 23 entradas é conservadora, não uma busca pelo melhor classificador online possível. Por exemplo, medidas parciais da abertura poderiam ser adicionadas com novo contrato/treino. A perda de pontuação não estabelece o limite de um observador adaptado.
- Este ensaio não captura tráfego de terceiros nem demonstra custo monetário ou implantação em escala de ISP.

Reprodução: `experiments/online-resources-20261125/README.md`. Artefatos: `artifacts/benchmarks/online-resources-20261125/`. Baseline de inferência offline: `docs/results-inference-resources-2026-11-25.md`.
