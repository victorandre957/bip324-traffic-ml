"""Rebuild the dated report and figures from the completed, immutable experiment artifacts."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

root=Path(__file__).resolve().parents[2]
evalroot=root/'artifacts/evaluation/mainnet-update-20261109'
explainroot=root/'artifacts/explanations'
experiment=root/'experiments/mainnet-timing-20261109'
def read(path): return json.loads(path.read_text())
def metrics(tag,arch,cohort): return read(evalroot/tag/arch/cohort/'metrics.json')
def number(value): return f'{value:,}'.replace(',', '.')
labels={'other':'other','bitcoin_v2_other':'v2 sem atividade específica','handshake':'handshake','block':'block','compact_block':'cmpctblock','inventory':'inv','request':'getdata','transaction':'tx'}
groups={'current_window':'Janela atual','burst_timing':'Rajadas e intervalos','neighboring_windows':'Janelas vizinhas','connection_age':'Tempo observado','opening_exchange':'Primeiros payloads','whole_flow':'Fluxo completo','transport':'TCP / UDP'}
train=read(root/'models/mainnet-updated-20261109-xgboost/metrics.json')
comparison={tag:{arch:{cohort:metrics(tag,arch,cohort) for cohort in ['historical','mainnet','combined','mainnet-all-windows','mainnet-preexisting-v2']} for arch in ['xgboost','cnn']} for tag in ['previous','updated']}
comparison['ablations']={variant:{cohort:read(evalroot/'ablations'/variant/cohort/'metrics.json') for cohort in ['historical','mainnet','combined','mainnet-all-windows']} for variant in ['without_connection_history','without_size_and_volume']}
comparison['plan']=read(experiment/'plan.json')
(evalroot/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')

lines=['# Retreino e análise de sinais — 9 de novembro de 2026','',
'Os dois classificadores foram retreinados com dados acelerados e com ritmo de blocos semelhante à mainnet. A CNN usa a RTX 4080. A avaliação confirma reconhecimento de conexões já abertas antes do PCAP; tamanho, volume e contexto continuam úteis mesmo sem o handshake real.','',
'## Protocolo e correção dos rótulos','',
f'- Treino: **{number(train["training_flows"])} fluxos com alvos válidos**, {number(train["training_samples"])} janelas. Teste: **{number(train["test_flows"])} fluxos**, {number(train["test_samples"])} janelas com atividade não ambígua.',
'- As três últimas capturas do perfil novo (`ml-mainnet-v2-008` a `010`) foram reservadas antes das predições e do treino. As demais sete entram no treino. O teste acelerado `ml-v2-coverage-009,010,013` foi mantido.',
'- XGBoost: 400 árvores, profundidade 5, learning rate 0,05. CNN: 32 épocas, batch 1.024, nove posições de contexto. Seed 42, sem ajuste de parâmetros ou seleção de época pelo teste.',
'- Mesmas 34 entradas passivas dos PCAPs, sem IPs, portas, logs ou identidade de nó como features. A inferência continua sendo um único classificador multiclasse.',
'- A auditoria detectou conexões anteriores à captura sem confirmação de v2 e linhas válidas de log com prefixo `[*]` ignoradas. O preparo v4 reconhece o formato `transport: v2`, correlacionando nó/peer, endpoint remoto exato e mensagens durante um fluxo único. Esse contexto verifica o transporte para rotular; não inventa um handshake dentro do PCAP.',
'- Foram criados dez datasets auditados em diretório novo. Os 399 arquivos anteriores de dados, features e modelos foram preservados. As entradas passivas das 753.184 janelas novas são idênticas antes/depois da auditoria; somente rótulos e metadados de avaliação mudaram.','',
'## Atividade: comparação no mesmo teste','',
'Macro F1 abaixo usa as classes presentes em cada domínio. “Acelerado” e “ritmo mainnet” são conjuntos de teste; “anterior/atualizado” são versões de cada arquitetura.','',
'| Domínio de teste | Classes presentes | XGB anterior | XGB atualizado | CNN anterior | CNN atualizada |',
'| --- | ---: | ---: | ---: | ---: | ---: |']
for cohort,title in [('historical','Acelerado'),('mainnet','Ritmo mainnet do lab')]:
 vals=[metrics(tag,arch,cohort)['macro_f1_present_classes'] for tag,arch in [('previous','xgboost'),('updated','xgboost'),('previous','cnn'),('updated','cnn')]]
 lines.append(f'| {title} | {len(metrics("updated","xgboost",cohort)["classes_in_test"])} | '+' | '.join(f'{x:.3f}' for x in vals)+' |')
lines += ['', 'A melhora no perfil novo não é uniforme: o XGB recuou ligeiramente no teste acelerado. Na CNN, `getdata` ficou praticamente estável no perfil novo (0,440 → 0,437). Os modelos anteriores permanecem disponíveis.','',
'| Atividade no perfil novo | Janelas de teste | F1 XGB atualizado | F1 CNN atualizada |','| --- | ---: | ---: | ---: |']
for label in ['handshake','inventory','compact_block','request','transaction','bitcoin_v2_other']:
 x=metrics('updated','xgboost','mainnet')['per_class'][label];c=metrics('updated','cnn','mainnet')['per_class'][label]
 lines.append(f'| `{labels[label]}` | {number(int(x["support"]))} | {x["f1-score"]:.3f} | {c["f1-score"]:.3f} |')
lines += ['','Não houve `block` completo no teste de ritmo mainnet; essa classe continua no treino e no teste acelerado. Apenas 11 janelas de handshake e 57 de `cmpctblock` limitam conclusões sobre essas classes. Janelas com múltiplas atividades são excluídas da métrica de atividade, mantendo-se como contexto passivo da CNN.','',
'## Detecção no PCAP completo: janelas e conexões','',
'A avaliação de detecção foi ampliada: uma janela pode ter atividade ambígua e ainda ter transporte v2 confirmado. Essas janelas agora entram na contagem Bitcoin/ruído. As mesmas predições multiclasse são agrupadas; não existe outro modelo binário.','',
'| Teste novo, incluindo atividades misturadas | XGB atualizado | CNN atualizada |','| --- | ---: | ---: |']
x=metrics('updated','xgboost','mainnet-all-windows');c=metrics('updated','cnn','mainnet-all-windows')
lines += [f'| Janelas de ruído chamadas Bitcoin | {x["window_detection"]["false_positive"]} / {number(x["window_detection"]["negative_samples"])} | {c["window_detection"]["false_positive"]} / {number(c["window_detection"]["negative_samples"])} |',
f'| Janelas Bitcoin chamadas ruído | {x["window_detection"]["false_negative"]} / {number(x["window_detection"]["positive_samples"])} | {c["window_detection"]["false_negative"]} / {number(c["window_detection"]["positive_samples"])} |',
f'| Conexões Bitcoin encontradas, por voto majoritário | {x["flow_detection"]["true_positive"]} / {x["flow_detection"]["positive_samples"]} | {c["flow_detection"]["true_positive"]} / {c["flow_detection"]["positive_samples"]} |',
f'| Conexões de ruído chamadas Bitcoin, por voto majoritário | {x["flow_detection"]["false_positive"]} / {number(x["flow_detection"]["negative_samples"])} | {c["flow_detection"]["false_positive"]} / {number(c["flow_detection"]["negative_samples"])} |','',
f'Essa medição cobre {number(x["scored_windows"])} janelas e {number(x["flow_detection"]["flows"])} fluxos com payload; inclui {number(x["ambiguous_activity_windows_included"])} janelas sem atividade única. Fluxos sem payload não recebem atividade inventada. O resultado por conexão agrega todas as janelas conhecidas de cada fluxo, por isso tem denominadores diferentes do resultado por janela.','',
'O XGB teve dois falsos positivos de janela em HTTPS, três em obfs4-shaped e um em Tor. A CNN teve um em HTTPS e um em Tor. A CNN atualizada reduziu falsos positivos de janela de 8 para 2, mas aumentou perdas de janelas v2 de 13 para 19; o retreino não melhora todas as métricas simultaneamente.','',
'**Conexões já abertas:** são 15 conexões v2 nos três PCAPs de teste, todas encontradas pelos modelos anteriores e atualizados no voto majoritário. Abertura real e handshake ficaram fora do PCAP. Os valores de idade e primeiros payloads representam o início observado, não a idade verdadeira nem necessariamente o handshake.','',
'## Quais entradas têm mais efeito?','',
'A permutação foi calculada no **teste inteiro**, com três embaralhamentos por grupo e modelo congelado, inclusive em todas as nove posições da CNN. A amostra balanceada inicial distorcia o F1 de handshake do XGB: uma rara confusão com ruído recebia peso excessivo. Os resultados abaixo usam o censo completo, cuja predição de referência reproduz os scores do teste.','',
'| Grupo | Queda de macro F1 XGB | Queda de macro F1 CNN |','| --- | ---: | ---: |']
importance={}
for arch in ['xgboost','cnn']:
 p=explainroot/f'mainnet-update-20261109-{arch}-mainnet-permutation-full'
 importance[arch]=pd.read_csv(p/'permutation_importance.csv').set_index('group')
for group in ['current_window','whole_flow','burst_timing','neighboring_windows','opening_exchange','transport','connection_age']:
 a=importance['xgboost'].loc[group];b=importance['cnn'].loc[group]
 lines.append(f'| {groups[group]} | {a.macro_f1_drop_mean:.3f} ± {a.macro_f1_drop_std:.3f} | {b.macro_f1_drop_mean:.3f} ± {b.macro_f1_drop_std:.3f} |')
lines += ['', 'As quedas usam o macro F1 dos oito outputs do classificador, incluindo zero para `block` ausente, e não o F1 de sete classes da tabela anterior. O desvio-padrão mede os embaralhamentos, não incerteza sobre a Internet real. Grupos correlacionados e combinações artificiais impedem interpretação causal. As quedas não devem ser somadas.','',
'![Dependência dos grupos de entradas](images/mainnet-20261109-permutation.png)','',
'- **XGB:** tamanhos/contagens da janela e contexto das janelas próximas são fortes. Para `getdata`, o contexto vizinho foi o grupo mais sensível.',
'- **CNN:** volume/duração do fluxo completo, janela atual e ritmo das rajadas têm maior efeito. Em handshake, os primeiros payloads têm forte efeito, mas há somente 11 exemplos.',
'- **Idade:** tem efeito menor na permutação do teste novo do que os grupos acima. No TreeSHAP do XGB ainda aparece como maior contribuição média, 0,710 em margem bruta. Crédito atribuído a um modelo não equivale ao desempenho que ele perderia se a informação fosse removida e ele pudesse reaprender.',
'- As estatísticas do fluxo completo e o contexto futuro tornam os classificadores retrospectivos; estes números não medem um detector causal em tempo real.','',
'## Retreino sem grupos de entradas: diagnóstico de ocultação','',
'Foram treinados dois XGBoost adicionais com os mesmos dados, split e parâmetros. São atacantes de diagnóstico, com representação reduzida, não novos modelos de produção nem simulações de padding. A métrica de atividade usa as sete classes presentes; a detecção usa todas as janelas com transporte conhecido.','',
'| Entradas disponíveis ao XGB | Macro F1 de atividade | Bitcoin encontrado / 26 fluxos | Ruído chamado Bitcoin / 40.921 fluxos | Precisão dos fluxos chamados Bitcoin |','| --- | ---: | ---: | ---: | ---: |',
f'| Todas as 34 | {metrics("updated","xgboost","mainnet")["macro_f1_present_classes"]:.3f} | 26 | 0 | 1.000 |']
for variant,title in [('without_connection_history','Sem idade/fases, fluxo completo e primeiros payloads (22 entradas)'),('without_size_and_volume','Sem bytes, contagens, taxas em bytes e contexto de tamanho (11 entradas)')]:
 a=comparison['ablations'][variant]['mainnet'];b=comparison['ablations'][variant]['mainnet-all-windows']['flow_detection']
 lines.append(f'| {title} | {a["macro_f1_present_classes"]:.3f} | {b["true_positive"]} | {b["false_positive"]} | {b["precision"]:.3f} |')
lines += ['',
'Esconder apenas o histórico da conexão deixa um atacante capaz de recuperar quase toda a separação Bitcoin/ruído. Retirar medidas de tamanho e volume prejudica muito a classificação da atividade e sua precisão por conexão: 26 acertos entre 113 conexões apontadas como Bitcoin. Mesmo assim, todos os 26 fluxos Bitcoin continuam sendo encontrados. Portanto, esse ensaio indica maior confusão/custo e não demonstra anonimização.','',
'## O que testar para ocultar no tráfego','',
'1. **Shaping de bytes e contagens por rajada, nas duas direções**, incluindo os padrões de solicitação/resposta. Padding de um pacote isolado deixa contagens, taxas e janelas vizinhas disponíveis.',
'2. **Decoys válidos de BIP324 e temporização/batching com atraso limitado**, medidos depois da segmentação TCP. A BIP oferece o ignore bit para decoys; a política de uso fica fora da especificação. Não se deve acrescentar bytes arbitrários ao conteúdo de uma mensagem Bitcoin. [BIP324](https://bips.dev/324/).',
'3. Comparar **modelo congelado e atacante retreinado** sobre capturas modificadas, mantendo testes novos. Medir falsos positivos por família de ruído, recall, tipos de atividade, bytes extras e latência de propagação. A queda de um modelo congelado pode ser apenas mudança de distribuição.',
'4. Antes de concluir sobre a rede real, equilibrar mais o ciclo de vida das conexões de ruído e Bitcoin, variar perfis/topologias e testar recortes com features recalculadas. A dependência de estatísticas do fluxo inteiro pode refletir o laboratório.',
'', 'Nenhuma estratégia de shaping foi aplicada aos PCAPs deste relatório. Remover uma entrada do classificador não reproduz o efeito físico de padding. Os resultados continuam limitados a regtest, geradores de ruído controlados — obfs4-shaped não é obfs4 real — e apenas 26 conexões positivas no teste novo. As medições de atividade dependem do pareamento aproximado de logs por tempo.','',
'## Reproduzir e inspecionar','',
'- [Protocolo, comandos e diretórios](../experiments/mainnet-timing-20261109/README.md).',
'- [Split congelado](../experiments/mainnet-timing-20261109/plan.json) e [validação de preservação](../experiments/mainnet-timing-20261109/validation.json).',
'- Modelos atuais: `models/mainnet-updated-20261109-xgboost` e `models/mainnet-updated-20261109-cnn`.',
'- Comparações, predições, matrizes de confusão e diagnósticos: `artifacts/evaluation/mainnet-update-20261109`.',
'- Importâncias preferidas: `artifacts/explanations/mainnet-update-20261109-*-permutation-full`; TreeSHAP: `mainnet-update-20261109-xgboost-*-shap`.',
'- [Contrato de features e rótulos](methodology.md); [interpretação de SHAP/permutação](interpretability.md).',
'']
# Exact audited input population, rather than a handwritten count.
raw_windows=sum(read(p)['event_samples'] for p in (root/'data-mainnet-audited-20261109').glob('*/preparation_summary.json'))
text='\n'.join(lines).replace('753.184',number(raw_windows))
(root/'docs/results-2026-11-09.md').write_text(text)

fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
order=['connection_age','transport','opening_exchange','neighboring_windows','burst_timing','whole_flow','current_window']
y=np.arange(len(order))
for axis,cohort,title in zip(axes,['historical','mainnet'],['Teste acelerado','Teste com ritmo mainnet']):
 for arch,offset,color,title_arch in [('xgboost',-.18,'#0072B2','XGBoost'),('cnn',.18,'#D55E00','CNN temporal')]:
  df=pd.read_csv(explainroot/f'mainnet-update-20261109-{arch}-{cohort}-permutation-full/permutation_importance.csv').set_index('group').loc[order]
  axis.barh(y+offset,df.macro_f1_drop_mean,height=.34,xerr=df.macro_f1_drop_std,color=color,label=title_arch,capsize=2)
 axis.set_title(title);axis.axvline(0,color='#555',lw=.7);axis.set_xlabel('Queda absoluta de macro F1 (8 classes)')
 axis.set_xlim(0, .48);axis.xaxis.set_major_locator(MultipleLocator(.1));axis.xaxis.set_major_formatter(FormatStrFormatter('%.1f'));axis.grid(axis='x',alpha=.2);axis.set_axisbelow(True)
axes[0].set_yticks(y,[groups[g] for g in order]);axes[1].legend(loc='lower right')
fig.suptitle('Modelo congelado: permutação no teste inteiro (média ± DP, 3 embaralhamentos)')
fig.tight_layout()
images=root/'docs/images';images.mkdir(exist_ok=True)
fig.savefig(images/'mainnet-20261109-permutation.png',dpi=170,bbox_inches='tight')
fig.savefig(images/'mainnet-20261109-permutation.svg',bbox_inches='tight')
print('report',root/'docs/results-2026-11-09.md','raw_new_windows',raw_windows)
