"""Create held-out sequential-decision report. Never writes the personal blog."""
import json
from pathlib import Path
import pandas as pd
from run import ROOT,OUT,PLAN,CALIBRATION,flow_arrays,measure
from bip324_traffic_ml.artifacts import new_directory,write_json


def main():
 lines=['# Decisão progressiva Bitcoin v2 / não-v2 — 25/11/2026','',
 'Os modelos causais congelados continuam classificando janelas. A política acumula a média de `1 − P(other)` de **todas as janelas observadas do fluxo**, sem usar dados futuros. Não se reenvia a conexão inteira ao modelo nem se exige um detector prévio de handshake. Rótulos/logs só entram na avaliação.','',
 'Uma ida e volta é um par de sequências consecutivas de payload em direções opostas. ACKs sem payload e retransmissões TCP já contabilizadas não avançam o contador. Não são pares de mensagens/RPC. Como o modelo decide em janelas de 250 ms, a primeira previsão após uma etapa pode já conter várias trocas.','',
 'Os 12 runs reservados ao modelo foram separados **antes de calcular os scores desta rodada**: seis para escolher a política e seis para avaliar. O alvo de referência foi recall ≥95% e falsos bloqueios ≤0,1% dos não-v2. A busca usa calibração apenas; os resultados não são garantia para a Internet. Esses dados já foram examinados em avaliações anteriores dos modelos, portanto não constituem um benchmark externo novo.','',
 'A seleção maximiza recall dentro do limite de falsos positivos, depois prefere menor mediana de tempo. A política bloqueia na primeira passagem do limiar após as condições mínimas; caso contrário continua observando até 60 s e deixa sem bloqueio. Isso não declara como não-Bitcoin um fluxo sem evidência suficiente. O score do modelo não é probabilidade calibrada, nem as janelas são evidências independentes.','',
 '| Modelo | Limiar | Mínimo janelas / idas-voltas | Bitcoin v2 encontrados | Não-v2 bloqueados | Precisão dos bloqueios v2 | Tempo mediano / p95 / máximo (s) |',
 '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
 details={}
 for arch in ['xgboost','cnn']:
  summary=json.loads((OUT/'policies'/arch/'summary.json').read_text());chosen=summary['selected_on_calibration']
  items=flow_arrays(arch);evaluation=[f for f in items if f['run'] not in CALIBRATION]
  curves=[measure(evaluation,chosen['threshold'],chosen['min_windows'],chosen['min_roundtrips'],deadline=t) for t in [5,10,30,60,120,300]]
  current=next(x for x in curves if x['deadline_seconds']==60)
  for key in ['tp','fp','tn','fn']:assert current[key]==summary['evaluation'][key]
  dest=OUT/'policies'/arch/'supplement'
  if not dest.exists():
   with new_directory(dest) as target:write_json(target/'time_curve.json',curves)
  details[arch]={'selected':chosen,'evaluation':current,'curves':curves}
  lines.append(f'| {arch} | {chosen["threshold"]} | {chosen["min_windows"]} / {chosen["min_roundtrips"]} | {current["tp"]} / {current["tp"]+current["fn"]} | '
   f'{current["fp"]} / {current["fp"]+current["tn"]} ({current["fpr"]:.3%}) | {current["precision"]:.2%} | '
   f'{current["median_seconds"]:.2f} / {current["p95_seconds"]:.2f} / {current["max_seconds"]:.2f} |')
 lines += ['', 'Os tempos começam no primeiro pacote observado, não necessariamente no SYN. Incluem fechamento da janela e o orçamento fixo de 1 s de reorder + 250 ms de lote, sem simular adicionalmente tempo de inferência ou atuação no firewall. Medem disponibilidade estimada da evidência na política, não um bloqueio real.','',
 '## O que foi bloqueado fora do alvo v2','']
 for arch,d in details.items():
  x=d['evaluation']
  lines.append(f'- {arch}: {x["background_blocked"]} conexões de fundo em {x["background_negative_flows"]}; '
   f'{x["legacy_v1_blocked"]} conexões Bitcoin v1 em {x["legacy_v1_negative_flows"]}. V1 é Bitcoin, mas não é o alvo BIP324 deste modelo; não confundir esses casos com dano a aplicações não-Bitcoin.')
 lines += ['', '## Depois de 1, 2, 3… idas e voltas','',
 'Snapshots a score 0,9, na primeira janela disponível após cada número mínimo de trocas, com limite de 60 s. Os denominadores abaixo são **somente os que chegaram à etapa**. Conexões que não responderam ou não trocaram tanto payload ficam sem snapshot; não foram eliminadas dos denominadores da política principal. Esta tabela não seleciona o limiar no teste.','',
 '| Modelo | Trocas mínimas | V2 identificados / v2 que chegaram | Não-v2 chamados v2 / não-v2 que chegaram | Trocas reais medianas na previsão |',
 '| --- | ---: | ---: | ---: | ---: |']
 for arch in details:
  table=pd.read_csv(OUT/'policies'/arch/'exchange_snapshots.csv')
  for row in table[table.threshold.eq(.9)].to_dict(orient='records'):
   lines.append(f'| {arch} | {int(row["required_roundtrips"])} | {int(row["tp"])} / {int(row["bitcoin_reached"])} | {int(row["fp"])} / {int(row["background_reached"])} | {row["median_actual_roundtrips"]:.0f} |')
 lines += ['', '## Mesma política, mais tempo de observação','',
 'O limiar e os mínimos permanecem os escolhidos na calibração de 60 s. Nenhuma reseleção é feita nesta curva. Esperar mais pode aumentar tanto detecção quanto falsos bloqueios.','',
 '| Modelo | Limite de observação (s) | V2 encontrados | Não-v2 bloqueados |',
 '| --- | ---: | ---: | ---: |']
 for arch,d in details.items():
  for c in d['curves']:lines.append(f'| {arch} | {c["deadline_seconds"]} | {c["tp"]} / {c["tp"]+c["fn"]} | {c["fp"]} / {c["fp"]+c["tn"]} |')
 lines += ['', '## Viabilidade e limites','',
 'A política é implementável com contagem, soma de scores, contador de direção e estado causal por conexão; não exige guardar todos os pacotes ou recalcular todo o prefixo. Poderia parar de classificar ao tomar uma decisão. Este ensaio é contrafactual: nenhum tráfego foi bloqueado. Um uso de produção ainda demanda política de expiração, calibração independente, teste de dano colateral e validação no tráfego-alvo.','',
 'Parâmetros e partições em `experiments/progressive-detection-20261125/plan.json`; artefatos em `artifacts/evaluation/progressive-detection-20261125/`. Nenhum dado, modelo anterior ou post foi alterado.']
 p=ROOT/'docs/results-progressive-detection-2026-11-25.md'
 with p.open('x') as f:f.write('\n'.join(lines)+'\n')
 print(p)


if __name__=='__main__':main()
