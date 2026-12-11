# Decisão progressiva Bitcoin v2 / não-v2

Este experimento usa os checkpoints causais de 23 entradas, congelados, sem novo
treino e sem alterações ao blog. Soma as saídas das sete atividades v2 (`1-P(other)`)
e acumula sua média ao longo do prefixo observado de cada fluxo. Não guarda nem
reenvia toda a conexão ao classificador; o acumulador requer soma e contagem.
O modelo individual continua usando sua janela/contexto causal.

```bash
source .venv/bin/activate
python bip324-traffic-ml/experiments/progressive-detection-20261125/run.py --device cpu
python bip324-traffic-ml/experiments/progressive-detection-20261125/report.py
python -m unittest discover -s bip324-traffic-ml/experiments/progressive-detection-20261125 -p test_policy.py -v
```

Cada conjunto de trocas/scores/políticas completo é preservado e pulado numa nova
execução. Não há acesso a mensagens decifradas. Os PCAPs são lidos para contar
sequências alternadas de payload, ignorando ACKs sem payload e retransmissões TCP
já contabilizadas. Duas sequências consecutivas em direções opostas contam uma
ida e volta; isso não estabelece correspondência entre pedidos e respostas de
aplicação. Até as primeiras 100 idas-voltas são registradas por fluxo.

O plano foi salvo antes dos scores: seis dos 12 runs não usados no treino do
modelo calibram o corte; os outros seis avaliam. São seis limiares, cinco mínimos
de janelas e seis mínimos de trocas. O objetivo de referência é recall ≥95% e
FPR ≤0,1% com prazo de 60 segundos. A busca maximiza recall dentro do FPR permitido,
depois prefere menor mediana de atraso. Não é uma procura pelo menor tempo absoluto
que cumpra 95% de recall, nem uma certificação de produção. Os modelos e esses runs
já foram estudados anteriormente; o teste é separado da escolha do limiar, não é
um benchmark externo inteiramente novo.

A política considera o primeiro prefixo que satisfaz as condições. Um bloqueio não
é desfeito quando scores posteriores caem. Quem não chega à evidência mínima ou
não passa o limiar permanece sem bloqueio; não é descartado dos denominadores.
Não se aplica um firewall real. A idade de decisão inclui 250 ms de janela, 1 s de
reorder e até 250 ms de lote; não inclui custo adicional de atuação/infêrencia.

Os snapshots após 1, 2, 3, 5… trocas usam somente quem chegou à etapa em até 60 s;
isso é informado separadamente da política, cujos denominadores incluem todos.
A janela de 250 ms pode conter mais trocas do que a etapa nominal. Scores são
saídas não calibradas do modelo, não probabilidade de certeza nem evidências
independentes. Mais espera não garante melhor decisão; a curva suplementar mantém
exatamente a mesma política para 5/10/30/60/120/300 segundos, sem reseleção no teste.

Resultados em `artifacts/evaluation/progressive-detection-20261125/`; relatório em
`docs/results-progressive-detection-2026-11-25.md`. As partições e o grid estão em
`plan.json`. Rótulos, logs e famílias de ruído só entram na avaliação. Portas/IPs
agrupam pacotes em fluxos, mas nunca são entradas dos modelos.
