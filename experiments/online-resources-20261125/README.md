# Esteira causal e recursos — 25/11/2026

Este experimento responde à diferença entre inferência sobre CSV pronto e
**pacote → separação de fluxo → janela → modelo**, em uma única passagem.
Não gera capturas, não altera modelos antigos e não substitui avaliações anteriores.

## Modelos causais separados

Os modelos offline de 34 entradas usam contexto futuro e totais do fluxo completo.
Por isso não podem fornecer a mesma representação em tempo real. Aqui há retreino
com **23 entradas**: retiram-se os três leads, três totais do fluxo e cinco medidas
da abertura que dependem de completar sua observação. Idade/fases, janela atual,
ritmo de rajadas, lags e somas anteriores e indicador TCP/UDP permanecem.

A CNN recebe nove posições: a janela atual e os oito buckets anteriores de 250 ms;
posições ausentes recebem zeros após normalização. Mantém-se a máscara de adjacência
por linhas do treinador: lacunas podem também zerar posições anteriores à lacuna.
Nenhuma janela posterior à atual
entra no contexto. Usa-se a mesma arquitetura convolucional, treinando o alvo atual
nesse arranjo temporal. XGBoost mantém 400 rodadas/profundidade 5; CNN mantém 32
épocas/batch 1024/canais 96/seed 42. Mesmos 51 datasets únicos e split por execução
da rodada de 24/11: treino em 39, avaliação reservada em 12. Normalização/pesos usam
somente treino. Os rótulos não são entradas.

Esta seleção é uma primeira representação causal conservadora, não uma busca pelo
melhor observador online possível. Medidas parciais da abertura, por exemplo,
poderiam ser incorporadas com um novo contrato/treino. A perda de pontuação não
estabelece o limite de um atacante adaptado.

Checkpoints: `models/online-causal-20261125-{xgboost,cnn}`. Esquema
`causal-windows-v1`, distinto do contrato offline. A inferência offline padrão
não deve aceitar silenciosamente esses checkpoints.

```bash
source .venv/bin/activate
python bip324-traffic-ml/experiments/online-resources-20261125/train.py --device cuda
```

## Esteira de pacotes

`stream.py` mantém estado por conexão e pequenas filas de histórico, não uma lista
com todos os pacotes/janelas. Usa cabeçalhos IP/porta para separar conexões e
direções; esses valores não entram nos classificadores. Mede os mesmos bytes TCP
efetivos por high-water do contrato existente, incluindo suas limitações de
reordenação/retransmissão. Parser conta e exclui registros não suportados.

Janelas fecham a cada 250 ms desde o primeiro pacote observado. Temporizadores
fecham janelas e esvaziam lotes mesmo sem novo pacote. A espera de lote é no máximo
250 ms no relógio da captura; limite de 1.024 janelas. Um reorder buffer de 1 s
preserva o tratamento de timestamps do extrator existente, e esse atraso entra na
latência. Não se lê o fluxo completo antes de decidir.

Estado ocioso expira após 3.600 s. A sessão perde histórico após expirar, portanto
a equivalência com o preparo antigo não é garantida depois desse intervalo ocioso.
Há um contador compacto de sessões por chave observada, mantido até o fim de cada
PCAP; seu tamanho é registrado. Esta é uma implementação experimental, não uma
tabela de conexões endurecida para operação indefinida numa operadora.

## Replay e medições

O ensaio usa PCAPs existentes; não é captura live/NIC. `inventory()` busca somente
as fontes dos datasets canônicos. Há 40 PCAPs disponíveis (~14 GiB); 11 fontes
originais faltam. A lista de ausentes aparece em cada resultado.

```bash
# Valida as entradas incrementais contra o CSV de uma captura reservada completa.
python bip324-traffic-ml/experiments/online-resources-20261125/replay.py --mode audit --case xgboost-cpu-1

# Todos os PCAPs disponíveis, uma passagem de parsing compartilhada pelos modelos.
python bip324-traffic-ml/experiments/online-resources-20261125/replay.py --mode throughput --case paired-cpu-cuda

# Prefixo de 60 s do teste reservado ml-steady-v1-006, com ritmo original.
# Compara XGB CPU (1 thread), CNN CPU (1 e 6 threads) e CNN CUDA separadamente.
python bip324-traffic-ml/experiments/online-resources-20261125/replay.py --mode paced --case all
```

Cada caso fica em processo isolado e publica saídas novas atomicamente, pulando
resultados concluídos. `throughput` reproduz a ordem temporal tão rápido quanto
possível, permitindo medir capacidade sem esperar todas as horas das capturas.
No caso compartilhado, parsing/fluxos/features são calculados uma vez e cada
classificador é cronometrado separadamente. RAM/CPU totais são da esteira com ambos,
não custos isolados somáveis de dois processos.

`paced` sincroniza a chegada de pacotes/temporizadores ao relógio monotônico por
60 s de captura (mais reorder/drain). Mede atraso de decisão desde o fim da janela
e lag de ingestão em p50/p95/p99/máximo. É um teste de sustentação no ritmo dessa
captura, não no ritmo arbitrário de um link de ISP. Os bytes do arquivo inteiro
listados no modo paced identificam a fonte; não significam leitura integral do
arquivo no teste de 60 s. O reader pode ler adiante para ordenar 1 s de captura.

Resultados em `artifacts/benchmarks/online-resources-20261125/`, com RSS, CPU e
telemetria de GPU. Utilização/potência/memória do nvidia-smi são do dispositivo;
alocações/reservas PyTorch também são registradas. Não inferir custo monetário ou
Gbit/s da Internet a partir de bytes de CSV ou de um notebook.

## Correção e limites de avaliação

Cinco testes verificam paridade com o extrator batch, imutabilidade de uma janela
fechada ao receber pacotes futuros, contexto da CNN sem mistura de fluxo/futuro
e emissão por temporizador antes da chegada do próximo pacote:

```bash
python -m unittest discover -s bip324-traffic-ml/experiments/online-resources-20261125 -p test_stream.py -v
```

A auditoria de um PCAP reservado conferiu todas as 38.541 janelas (1.174.294 pacotes)
contra suas 23 colunas preparadas, sem divergências na tolerância registrada no código.
A auditoria não é usada como medição isolada de RAM/tempo, pois também carrega os
dados de referência. Não há inferência lendo esses dados no replay operacional.

Métricas multiclasse dos novos checkpoints são calculadas nos dados preparados
reservados, com representação causal. O voto por conexão ainda agrega suas janelas
ao longo do fluxo: **não é acurácia de bloquear imediatamente**. O replay mede
recursos/latência, sem abrir os rótulos. Decidir um bloqueio após N janelas, ajustar
limiares e medir seu dano colateral demanda avaliação específica da política.
