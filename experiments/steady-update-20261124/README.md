# Atualização com atividade em conexões estabelecidas — 24/11/2026

## Protocolo

As 18 capturas novas foram preparadas com labels v4. Há 680 alvos `block`, todos
após os primeiros 30 s do fluxo observado; 898 alvos tardios de `transaction`.
`audit.json` registra contagens e identidade dos dados antes das predições.

O split é congelado em `plan.json`: sorteio de duas execuções inteiras por perfil
de tamanho, seed 20261124, antes de qualquer predição/treino. São 12 execuções novas
para treino e 6 para teste. Os seis testes antigos permanecem fora de todo treino.
Nenhuma janela de uma captura de teste é usada para normalização/pesos/treino.
Os testes não selecionam épocas, parâmetros ou variantes; resultados são exploratórios.

## Comparações

1. **previous_frozen:** modelos de 09/11, avaliados sem retreino.
2. **steady_only:** cada arquitetura treinada nas 12 capturas novas de treino.
3. **mixed_full:** mistura dos dados antigos e novos, com as 34 entradas passivas.
4. **mixed_post_prefix:** mistura com corte passivo de 30 s em todos os fluxos;
   22 entradas, sem abertura, idade/fases e totais originais. Reconstrói contexto.

As misturas abrangem **todos os 51 datasets únicos disponíveis neste protocolo**:
23 antigos acelerados/VM, 10 auditados com ritmo mainnet e 18 novos. A versão antiga
dos mesmos dez PCAPs mainnet em `data/` é excluída, usando sua revisão auditada:
não é um conjunto adicional. Isto evita duplicar capturas e conflitar rótulos.
Dados com IBD continuam no treino e na avaliação. "Todos os dados" significa
todos os domínios, mantendo os testes fora do ajuste; não treino e teste nas mesmas linhas.

XGB: 400 árvores, profundidade 5, lr 0,05. CNN: 32 épocas, batch 1.024, canais 96,
raio 4, lr 0,001. Seed de treino 42. Mesmas configurações anteriores, pesos de
classe e normalização ajustados somente no treino.

O teste tem coortes `previous_profiles`, `steady` e `combined`. Os modelos de
34 entradas recebem avaliação de todas as janelas e do subconjunto após 30 s.
O estrito é comparado **somente com o mesmo subconjunto após 30 s**, incluindo
os alvos tardios de block. F1 de atividade exclui ambiguidades; detecção usa todo
transporte conhecido, inclusive janelas com atividades misturadas. Votos por
conexão usam exclusivamente as janelas do respectivo recorte.

## Executar, na raiz fellowship

```bash
source .venv/bin/activate
python bip324-traffic-ml/experiments/steady-update-20261124/run.py all \
  --device cuda --threads 6
```

Etapas: `train`, `baseline`, `evaluate`, `explain`, `validate`. O comando pula saídas concluídas;
as novas são publicadas atomicamente, sem substituir artefatos anteriores. No treino,
`--variant steady_only|mixed_full|mixed_post_prefix` e `--architecture xgboost|cnn`
permitem limitar a execução. As explicações usam os modelos mistos de 34 entradas:
permutação de grupos no teste steady inteiro (3 repetições) e TreeSHAP do XGB.

Modelos de 34 entradas: `models/steady-update-20261124-{steady_only,mixed_full}-{xgboost,cnn}`.
Diagnósticos e avaliações: `artifacts/evaluation/steady-update-20261124/`.
Explicações: `artifacts/explanations/steady-update-20261124-*`.
`preservation-before.json` e `validation.json` verificam os 508 arquivos anteriores.

Resultados executados e interpretação em
[results-steady-2026-11-24.md](../../docs/results-steady-2026-11-24.md).
`report.py` gera as tabelas a partir dos artefatos concluídos, sem novo treino.

### Tempo relativo e figuras do blog

O complemento `explain_time.py` embaralha separadamente `seconds_from_flow_start`
e as três flags de fase nos modelos mistos congelados. Usa as mesmas 218.668
janelas do teste novo e três permutações, em todos os offsets do contexto da CNN.
Verifica que o baseline coincide com a análise por grupos já concluída e registra
hashes dos modelos/dados. Timestamp absoluto não é uma feature. As saídas ficam
em `artifacts/explanations/steady-update-20261124-{xgboost,cnn}-time/`.

```bash
python bip324-traffic-ml/experiments/steady-update-20261124/explain_time.py --device cuda --threads 6
python bip324-traffic-ml/experiments/steady-update-20261124/plot_blog.py
```

`plot_blog.py` exporta PNG/SVG a partir dos artefatos para o blog, sem treinar.
A página mantém seu caminho anterior para preservar links, com título de análise
final desta campanha. Suas tabelas principais usam o teste combinado; a importância
por permutação usa a população completa do teste novo. O recorte tardio usa sete
classes e os mesmos alvos para comparar representações, sem misturar denominadores.

## Limites

Não há alteração de tráfego no fio: remover features/observações não simula padding.
O recorte estrito altera população e classes de treino e mantém a grade original
de 250 ms; é retrospectivo, com contexto futuro. Capturas curtas de ruído podem
desaparecer. A mistura muda quantidade e domínios, não só presença de IBD.
O relay histórico do perfil novo é cobertura controlada, não frequência típica da
mainnet. A mesma topologia, Core e geradores de ruído limitam generalização.
Os testes antigos já foram explorados antes; o sorteio novo permite a comparação
reservada desta rodada, mas não transforma o laboratório em benchmark externo.
