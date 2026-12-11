# Dependência da abertura da conexão

Experimento de diagnóstico, separado do modelo de produção e dos dados originais.
Usa exatamente os datasets e o split congelado de `mainnet-timing-20261109`:
nenhuma captura nova, nenhum ajuste de hiperparâmetros pelo teste.

## O que os modelos atuais recebem

Ambos recebem 34 features. Cinco descrevem a abertura observada e são repetidas
em **todas** as janelas: entropia dos primeiros payloads, primeiro payload em cada
direção e tamanho dos dois primeiros voos. A fase `handshake` é apenas uma faixa
passiva de idade observada (`<1 s`); não é o resultado de detectar um handshake
criptográfico. Idade e estatísticas globais também permanecem disponíveis.

O XGBoost classifica cada linha independentemente, mas a linha contém resumos de
outras janelas e do fluxo. A CNN recebe a janela central e até quatro buckets
consecutivos de cada lado, incluindo essas mesmas features estáticas. Ela não
guarda estado entre predições. Nenhum dos dois recebe a predição anterior nem o
rótulo real de handshake como entrada. Contexto futuro/totais tornam ambos
retrospectivos, não detectores causais em tempo real.

## Condições

1. `full_frozen`: modelos atuais, 34 entradas, sem retreino.
2. `without_opening`: retreino sem as cinco features estáticas de abertura,
   mantendo 29 entradas e todos os exemplos originais. Ainda há caminhos indiretos
   via contexto, idade e totais; isso não significa ausência total de handshake.
3. `post_prefix`: corte passivo dos primeiros 30 segundos de **todos** os fluxos,
   incluindo ruído. Retreino com 22 entradas: exclui abertura, idade/fases e totais
   do fluxo original. Lags, leads, acumulados e primeiro intervalo de cada direção
   são reconstruídos após o corte. A CNN só monta contexto entre linhas retidas.

Nas três condições, a comparação principal usa **as mesmas janelas posteriores
ao corte** nos mesmos testes acelerado/mainnet. Atividades ambíguas não são alvos
de atividade, mas entram na avaliação de detecção quando o transporte é conhecido.
O voto por conexão é recalculado somente nessas janelas; não reutiliza votos de
handshake. Os nomes `run_id`, `flow_id` e buckets servem só para agrupar/alinhar.

O corte é escolhido antes das predições e não usa logs/rótulos. Os rótulos apenas
verificam que nenhum handshake conhecido sobreviveu; se sobreviver, a execução
falha em vez de remover silenciosamente esse exemplo por rótulo.

## Limitações identificadas antes do treino

O conjunto completo tem 2.494.946 janelas/440.510 fluxos. O corte retém 1.689.171
janelas/20.248 fluxos e nenhum dos 1.816 alvos de handshake. Muitos ruídos são
curtos: o teste estrito é de **fluxos persistentes**, não uma nova estimativa para
todo o tráfego original. Compare sempre com a baseline na mesma população.

**Todos os 371 alvos de `block` completo também estão no prefixo descartado.**
Não há exemplos dessa classe no treino/teste estrito. Isso impede concluir se
`block` completo continua reconhecível sem abertura com estes dados. `cmpctblock`,
`inv`, `getdata`, `tx` e Bitcoin v2 residual continuam presentes. Essa ausência
é publicada explicitamente; não é corrigida com alvos sintéticos.

O teste estrito também muda a população de treino e remove informações globais
além do handshake. Seu delta não é um efeito causal exclusivo do handshake. Já
manter desempenho nessa representação demonstra sinal nos dados posteriores
disponíveis para esses modelos. Uma queda não prova que modificar somente o
handshake no protocolo resolveria o problema. Não há padding/shaping neste teste.

Há um treino por condição/arquitetura, com seed 42. Não há intervalo de confiança
entre seeds nem ajuste de parâmetros no teste; pequenas diferenças de F1 não
estabelecem superioridade de uma representação.

É possível usar os dados preparados porque as estatísticas locais das janelas
estão disponíveis. Entropia inicial e contagem total de ACKs não podem ser
recalculadas de um recorte só a partir dessas tabelas: são excluídas, não
reaproveitadas como se fossem medidas do trecho novo. O corte não recria um PCAP.
Os buckets retidos mantêm a grade original de 250 ms; não há rebinning a partir
do primeiro pacote restante. Isso mede dependência das informações disponíveis
na representação atual, não o contrafactual físico de outra captura/handshake.

## Executar, a partir de fellowship

```bash
source .venv/bin/activate
python bip324-traffic-ml/experiments/handshake-dependence-20261121/run.py all \
  --device cuda --threads 6
```

O comando roda auditoria, baseline congelada e retreinos XGBoost/CNN nas duas
condições. CNN: 32 épocas, batch 1.024, canais 96, raio 4, seed 42. XGBoost:
400 árvores, profundidade 5, lr 0,05, seed 42. Normalização e pesos só usam treino.
As classes ausentes após o corte são informadas, sem inventar exemplos.

Para separar etapas, use `audit`, `baseline` ou `train`. `--architecture xgboost`
ou `cnn` e `--variant without_opening` ou `post_prefix` limitam os retreinos.
Repetir o comando pula os diretórios finalizados e confere a proveniência.
Para mudar épocas/corte ou repetir resultados, forneça outro `--output-dir`.

Saídas: `artifacts/evaluation/handshake-dependence-20261121/`. Cada condição e
arquitetura tem checkpoints **de diagnóstico**, matrizes por atividade, F1,
falsos positivos/negativos de detecção por janela/conexão e ruído por família.
Esses checkpoints têm representação diferente; não substituem os de produção.

Os resultados executados estão em
[results-handshake-2026-11-21.md](../../docs/results-handshake-2026-11-21.md).
Para gerar tabelas de uma nova execução, use `report.py --input-dir ... --output-dir ...`.

## Atividades precoces, incluindo blocos completos

A etapa `non-handshake` reutiliza os checkpoints existentes, sem treinar novamente,
para comparar `full_frozen` e `without_opening` em todos os alvos não rotulados
como handshake, incluindo os primeiros 30 segundos. Ela também é chamada no fim
de `all`. A seleção por rótulo define somente a população de avaliação; contexto
e features não são selecionados por rótulos. Isso permite estudar a remoção das
cinco features de abertura na classe `block`, mas **não** equivale a remover
fisicamente o handshake do contexto. Saídas em `non_handshake_targets/`.
