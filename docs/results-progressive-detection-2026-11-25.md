# Decisão progressiva Bitcoin v2 / não-v2 — 25/11/2026

Os modelos causais congelados continuam classificando janelas. A política acumula a média de `1 − P(other)` de **todas as janelas observadas do fluxo**, sem usar dados futuros. Não se reenvia a conexão inteira ao modelo nem se exige um detector prévio de handshake. Rótulos/logs só entram na avaliação.

Uma ida e volta é um par de sequências consecutivas de payload em direções opostas. ACKs sem payload e retransmissões TCP já contabilizadas não avançam o contador. Não são pares de mensagens/RPC. Como o modelo decide em janelas de 250 ms, a primeira previsão após uma etapa pode já conter várias trocas.

Os 12 runs reservados ao modelo foram separados **antes de calcular os scores desta rodada**: seis para escolher a política e seis para avaliar. O alvo de referência foi recall ≥95% e falsos bloqueios ≤0,1% dos não-v2. A busca usa calibração apenas; os resultados não são garantia para a Internet. Esses dados já foram examinados em avaliações anteriores dos modelos, portanto não constituem um benchmark externo novo.

A seleção maximiza recall dentro do limite de falsos positivos, depois prefere menor mediana de tempo. A política bloqueia na primeira passagem do limiar após as condições mínimas; caso contrário continua observando até 60 s e deixa sem bloqueio. Isso não declara como não-Bitcoin um fluxo sem evidência suficiente. O score do modelo não é probabilidade calibrada, nem as janelas são evidências independentes.

| Modelo | Limiar | Mínimo janelas / idas-voltas | Bitcoin v2 encontrados | Não-v2 bloqueados | Precisão dos bloqueios v2 | Tempo mediano / p95 / máximo (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| xgboost | 0.9 | 1 / 0 | 237 / 237 | 42 / 60047 (0.070%) | 84.95% | 1.50 / 1.75 / 25.00 |
| cnn | 0.8 | 1 / 3 | 226 / 237 | 16 / 60047 (0.027%) | 93.39% | 2.00 / 8.31 / 19.00 |

Os tempos começam no primeiro pacote observado, não necessariamente no SYN. Incluem fechamento da janela e o orçamento fixo de 1 s de reorder + 250 ms de lote, sem simular adicionalmente tempo de inferência ou atuação no firewall. Medem disponibilidade estimada da evidência na política, não um bloqueio real.

## O que foi bloqueado fora do alvo v2

- xgboost: 42 conexões de fundo em 60047; 0 conexões Bitcoin v1 em 0. V1 é Bitcoin, mas não é o alvo BIP324 deste modelo; não confundir esses casos com dano a aplicações não-Bitcoin.
- cnn: 16 conexões de fundo em 60047; 0 conexões Bitcoin v1 em 0. V1 é Bitcoin, mas não é o alvo BIP324 deste modelo; não confundir esses casos com dano a aplicações não-Bitcoin.

## Depois de 1, 2, 3… idas e voltas

Snapshots a score 0,9, na primeira janela disponível após cada número mínimo de trocas, com limite de 60 s. Os denominadores abaixo são **somente os que chegaram à etapa**. Conexões que não responderam ou não trocaram tanto payload ficam sem snapshot; não foram eliminadas dos denominadores da política principal. Esta tabela não seleciona o limiar no teste.

| Modelo | Trocas mínimas | V2 identificados / v2 que chegaram | Não-v2 chamados v2 / não-v2 que chegaram | Trocas reais medianas na previsão |
| --- | ---: | ---: | ---: | ---: |
| xgboost | 1 | 221 / 237 | 24 / 59278 | 1 |
| xgboost | 2 | 228 / 237 | 2 / 1806 | 2 |
| xgboost | 3 | 219 / 226 | 1 / 1707 | 3 |
| xgboost | 5 | 189 / 190 | 1 / 1601 | 5 |
| xgboost | 10 | 127 / 127 | 0 / 1352 | 10 |
| xgboost | 20 | 26 / 26 | 0 / 1033 | 20 |
| xgboost | 50 | 0 / 0 | 0 / 677 | 100 |
| cnn | 1 | 229 / 237 | 256 / 59278 | 1 |
| cnn | 2 | 228 / 237 | 98 / 1806 | 2 |
| cnn | 3 | 219 / 226 | 10 / 1707 | 3 |
| cnn | 5 | 185 / 190 | 2 / 1601 | 5 |
| cnn | 10 | 125 / 127 | 0 / 1352 | 10 |
| cnn | 20 | 26 / 26 | 0 / 1033 | 20 |
| cnn | 50 | 0 / 0 | 0 / 677 | 100 |

## Mesma política, mais tempo de observação

O limiar e os mínimos permanecem os escolhidos na calibração de 60 s. Nenhuma reseleção é feita nesta curva. Esperar mais pode aumentar tanto detecção quanto falsos bloqueios.

| Modelo | Limite de observação (s) | V2 encontrados | Não-v2 bloqueados |
| --- | ---: | ---: | ---: |
| xgboost | 5 | 234 / 237 | 42 / 60047 |
| xgboost | 10 | 234 / 237 | 42 / 60047 |
| xgboost | 30 | 237 / 237 | 42 / 60047 |
| xgboost | 60 | 237 / 237 | 42 / 60047 |
| xgboost | 120 | 237 / 237 | 42 / 60047 |
| xgboost | 300 | 237 / 237 | 42 / 60047 |
| cnn | 5 | 206 / 237 | 15 / 60047 |
| cnn | 10 | 218 / 237 | 15 / 60047 |
| cnn | 30 | 226 / 237 | 16 / 60047 |
| cnn | 60 | 226 / 237 | 16 / 60047 |
| cnn | 120 | 226 / 237 | 16 / 60047 |
| cnn | 300 | 226 / 237 | 16 / 60047 |

## Viabilidade e limites

A política é implementável com contagem, soma de scores, contador de direção e estado causal por conexão; não exige guardar todos os pacotes ou recalcular todo o prefixo. Poderia parar de classificar ao tomar uma decisão. Este ensaio é contrafactual: nenhum tráfego foi bloqueado. Um uso de produção ainda demanda política de expiração, calibração independente, teste de dano colateral e validação no tráfego-alvo.

Parâmetros e partições em `experiments/progressive-detection-20261125/plan.json`; artefatos em `artifacts/evaluation/progressive-detection-20261125/`. Nenhum dado, modelo anterior ou post foi alterado.
