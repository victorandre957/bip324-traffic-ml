# Recursos de inferência — 25/11/2026

Na raiz `fellowship`, com o ambiente existente:

```bash
source .venv/bin/activate
python bip324-traffic-ml/experiments/inference-resources-20261125/run.py
```

`--case xgboost-cpu-1|xgboost-cpu-6|cnn-cpu-6|cnn-cuda-6` limita a execução.
Cada caso roda em processo isolado; os concluídos são preservados e pulados.
Novas saídas são publicadas atomicamente em
`artifacts/benchmarks/inference-resources-20261125/`.

## O que é medido

- Todos os 51 datasets únicos da mistura de 24/11, incluindo treino, teste e
  janelas ambíguas. Dez CSVs antigos das mesmas capturas mainnet são substituídos
  pelas suas versões auditadas, evitando duplicação.
- CSV → ordenação por fluxo → seleção das 34 entradas → contexto/normalização
  da CNN → inferência em lotes de 1.024 janelas. Processa um dataset de cada vez,
  construindo o contexto da CNN por lote, sem materializar toda a campanha na RAM.
- Modelos mistos congelados. Nenhum ajuste de pesos ou uso de labels como entrada.
  Treino e teste entram juntos apenas porque se mede custo, não acurácia.
- Tempo real, segundos de CPU do processo, núcleos médios ocupados, pico de RSS
  do processo e amostras de RSS a cada 50 ms. Um núcleo ocupado corresponde
  aproximadamente a 100% de CPU na convenção por processo; múltiplos núcleos
  podem produzir valores superiores a 100%.
- Na GPU: pico de memória alocada/reservada pelo PyTorch e amostras do uso de GPU,
  memória e potência via `nvidia-smi`. A utilização/potência são do dispositivo
  inteiro, não uma medição exclusiva do processo; outros usos podem interferir.
- Aquecimento e importação/modelo são contabilizados separadamente da classificação.
  Transferências CPU→GPU e retorno dos resultados entram no tempo da CNN.

O pico de RAM inclui Python, bibliotecas, CSV/DataFrame e entradas/modelo; não é
somente o tamanho dos pesos. A memória reservada de CUDA inclui o cache do alocador.
Os segundos de CPU referem-se ao processo principal, incluindo suas threads.

## Limites de interpretação

**Não mede PCAP bruto → fluxos/features**, escrita de todas as previsões em disco,
nem treinamento. Os PCAPs originais de parte das capturas já não estão disponíveis.
O volume em bytes é de **CSVs preparados**, não tráfego original no fio: não
converter esse valor em capacidade de inspeção de rede em Gbit/s.

Execuções sequenciais compartilham o cache de arquivos do sistema; não são ensaios
de leitura fria de disco. Há uma passagem completa por configuração, com tempos
por dataset para identificar a variabilidade; não são intervalos de confiança
entre repetições independentes. Processos externos, temperatura e escalonamento
do notebook podem afetar os tempos.

Os modelos continuam retrospectivos. Vazão de inferência alta não demonstra um
bloqueador online, nem estima sozinha hardware necessário para um ISP. Só distinguir
Bitcoin de ruído aqui mapeia as previsões multiclasse; não há modelo binário novo.

`results.json` contém contagens, fases, configuração, identidade do modelo/datasets,
histograma de classes e digest das previsões. `telemetry.csv` contém as amostras.
Essas saídas não substituem avaliações anteriores ou dados de treinamento.
