# Retreino com atividade em conexões estabelecidas — 24/11/2026

A comparação inclui os dados antigos com IBD e os novos com cadeia pré-carregada e transferências históricas tardias. Mantém os modelos anteriores intactos e distingue aprendizado só no perfil novo, mistura de todos os domínios e mistura sem abertura.

## Leitura dos resultados

O modelo antigo identificava a maior parte das conexões como Bitcoin, mas classificava os blocos tardios principalmente como tx, getdata, cmpctblock ou v2 residual: F1 de block zero nas duas arquiteturas. O treino só com novos dados recupera essa classe no perfil novo, mas dá F1 zero para block no teste antigo. Isso revela uma lacuna de generalização entre contextos, não que o protocolo tenha mudado; tamanho, posição temporal, histórico de conexão e revisões do lab variam juntos.

A mistura representa os dois regimes e preserva melhor os testes antigos. No teste novo, block passa a 0,883/0,879 de F1 (XGB/CNN). No teste antigo, a mistura obtém 0,719/0,778 para block, contra zero no treino só com novos dados. Portanto, manter as situações com IBD é relevante para cobrir comportamentos distintos. Não é possível atribuir o ganho exclusivamente a IBD: também há mais dados e outros perfis.

Agora há evidência de classificação de block sem o prefixo observado: no recorte pareado, XGB cai de 0,883 para 0,751 e CNN de 0,881 para 0,777. As precisões estritas de block são 0,887/0,938 e recalls 0,651/0,664. Ou seja, resta sinal útil, mas perde-se cerca de um terço dos alvos de bloco: não é reconhecimento perfeito. Os testes envolvem 229 alvos, agrupados por fluxo/execução, não 229 observações independentes.

Os grupos mais sensíveis para block são tamanhos/contagens da janela e estatísticas do fluxo; na CNN, também o ritmo de rajadas. TreeSHAP do XGB coloca bytes da janela acima da idade observada. Isso é compatível com informação de volume e contexto disponível após a abertura; não é uma demonstração causal de quais transformações no fio resolveriam o fingerprint.

Ganhos não são uniformes. A CNN mista aumenta o macro F1 no perfil novo, mas passa de zero para cinco conexões de ruído chamadas Bitcoin, e o F1 de handshake recua de 0,873 para 0,759 (só 25 alvos). O XGB misto tem zero conexões de ruído chamadas Bitcoin nesse teste. No recorte estrito, ambos encontram 50/50 conexões Bitcoin; XGB confunde 0/1.276 ruídos e CNN 3/1.276. Esses denominadores limitados não estimam erro na Internet.

Os checkpoints de 34 entradas são os modelos de uso geral desta rodada. Os checkpoints de 22 entradas são diagnósticos para o trecho sem abertura; não substituem um classificador que também precisa reconhecer handshake e atividade inicial.

## Auditoria e split

- Novos dados: 680 janelas block; todas permanecem após 30 s, junto com 898 janelas tx.
- Os 540 re-fetches históricos foram confirmados no lab; não são 540 amostras independentes. Cada mensagem pode ocupar várias janelas e compartilhar janela com outras atividades.
- Sorteio fixado antes das predições: duas capturas completas por perfil, seed 20261124. 12 novas para treino, 6 para teste; os seis testes antigos permanecem reservados.
- Testes novos: `ml-steady-v1-006`, `ml-steady-v1-007`, `ml-steady-v1-010`, `ml-steady-v1-011`, `ml-steady-v1-014`, `ml-steady-v1-018`.
- Experimento: 51 datasets únicos, sem duplicar as versões antigas/auditadas dos mesmos PCAPs mainnet. A mistura usa 39 no ajuste e reserva 12 para testes. Todos os domínios participam; testes não entram no treino. Nenhum parâmetro/época é selecionado pelo teste.

## Atividade no teste novo, oito classes

| Treino | XGB macro F1 | CNN macro F1 |
| --- | ---: | ---: |
| Anterior congelado | 0.623 | 0.686 |
| Só dados novos | 0.787 | 0.796 |
| Antigos + novos | 0.793 | 0.807 |

| Atividade | Janelas | XGB anterior | XGB só novos | XGB misto | CNN anterior | CNN só novos | CNN mista |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| handshake | 25 | 0.656 | 0.880 | 0.815 | 0.873 | 0.898 | 0.759 |
| block | 229 | 0.000 | 0.853 | 0.883 | 0.000 | 0.874 | 0.879 |
| cmpctblock | 286 | 0.718 | 0.862 | 0.858 | 0.737 | 0.745 | 0.796 |
| inv | 10294 | 0.899 | 0.850 | 0.891 | 0.942 | 0.932 | 0.940 |
| getdata | 465 | 0.368 | 0.412 | 0.475 | 0.455 | 0.305 | 0.470 |
| tx | 335 | 0.714 | 0.877 | 0.849 | 0.778 | 0.837 | 0.890 |
| v2 residual | 3836 | 0.631 | 0.558 | 0.576 | 0.703 | 0.776 | 0.722 |
| other | 203198 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Generalização aos testes antigos

| Treino | XGB macro F1 | CNN macro F1 |
| --- | ---: | ---: |
| Anterior congelado | 0.756 | 0.796 |
| Só dados novos | 0.539 | 0.593 |
| Antigos + novos | 0.768 | 0.801 |

## Detecção no teste novo: mesmas predições multiclasse

Inclui atividades ambíguas com transporte conhecido. As contagens por conexão usam voto majoritário nas janelas avaliadas, sem um segundo modelo binário.

| Modelo | Treino | Bitcoin perdido / janelas v2 | Ruído chamado Bitcoin / janelas ruído | Conexões Bitcoin encontradas | Conexões ruído chamadas Bitcoin |
| --- | --- | ---: | ---: | ---: | ---: |
| xgboost | Anterior congelado | 129 / 28507 | 23 / 203198 | 55 / 55 | 2 / 41516 |
| xgboost | Só dados novos | 117 / 28507 | 4 / 203198 | 55 / 55 | 0 / 41516 |
| xgboost | Antigos + novos | 1 / 28507 | 22 / 203198 | 55 / 55 | 0 / 41516 |
| cnn | Anterior congelado | 32 / 28507 | 30 / 203198 | 55 / 55 | 0 / 41516 |
| cnn | Só dados novos | 98 / 28507 | 126 / 203198 | 54 / 55 | 0 / 41516 |
| cnn | Antigos + novos | 2 / 28507 | 82 / 203198 | 55 / 55 | 5 / 41516 |

## Dependência da abertura, agora incluindo block tardio

As mesmas janelas posteriores a 30 s são comparadas nos três casos. O modelo antigo e a mistura de 34 entradas retêm abertura/contexto original; o estrito é retreinado sem prefixo, idade/fases, abertura e totais originais, reconstruindo o contexto restante. O estrito não recebe alvos de handshake; o F1 usa as sete classes presentes no recorte.

| Modelo | Representação | Macro F1 | block F1 | getdata F1 | tx F1 | inv F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| xgboost | Anterior congelado | 0.616 | 0.000 | 0.362 | 0.700 | 0.899 |
| xgboost | Antigos + novos | 0.788 | 0.883 | 0.471 | 0.837 | 0.892 |
| xgboost | Mistura sem prefixo | 0.751 | 0.751 | 0.433 | 0.798 | 0.892 |
| cnn | Anterior congelado | 0.659 | 0.000 | 0.451 | 0.770 | 0.943 |
| cnn | Antigos + novos | 0.815 | 0.881 | 0.466 | 0.884 | 0.941 |
| cnn | Mistura sem prefixo | 0.768 | 0.777 | 0.443 | 0.850 | 0.933 |

| Modelo | Representação | Conexões Bitcoin encontradas | Ruído chamado Bitcoin |
| --- | --- | ---: | ---: |
| xgboost | Antigos + novos | 50 / 50 | 0 / 1276 |
| xgboost | Mistura sem prefixo | 50 / 50 | 0 / 1276 |
| cnn | Antigos + novos | 50 / 50 | 0 / 1276 |
| cnn | Mistura sem prefixo | 50 / 50 | 3 / 1276 |

## Quais grupos afetam os modelos mistos?

Permutação no teste steady completo, 3 repetições; cada grupo é embaralhado em todo o contexto da CNN. Queda absoluta de macro F1: não é causal, não soma entre grupos e não equivale a retirar features e retreinar.

| Grupo | Queda XGB | Queda CNN |
| --- | ---: | ---: |
| current_window | 0.462 ± 0.007 | 0.561 ± 0.003 |
| whole_flow | 0.318 ± 0.006 | 0.480 ± 0.005 |
| burst_timing | 0.201 ± 0.013 | 0.476 ± 0.006 |
| neighboring_windows | 0.268 ± 0.009 | 0.170 ± 0.009 |
| opening_exchange | 0.134 ± 0.006 | 0.259 ± 0.004 |
| connection_age | 0.067 ± 0.016 | 0.088 ± 0.005 |
| transport | 0.058 ± 0.003 | 0.150 ± 0.002 |

### Dependência específica de block

Três maiores quedas de F1 da classe block por arquitetura, na mesma permutação; os grupos se sobrepõem em informação e as quedas não são somáveis.

| Modelo | Grupo | Queda de F1 block |
| --- | --- | ---: |
| xgboost | current_window | 0.806 ± 0.005 |
| xgboost | whole_flow | 0.728 ± 0.015 |
| xgboost | opening_exchange | 0.306 ± 0.018 |
| cnn | current_window | 0.845 ± 0.005 |
| cnn | whole_flow | 0.801 ± 0.011 |
| cnn | burst_timing | 0.660 ± 0.012 |

### Atribuição individual do XGBoost misto

TreeSHAP em margem bruta, ponderação pela população; estes números não são quedas de F1.

| Entrada | SHAP absoluto médio |
| --- | ---: |
| bytes_total | 0.773 |
| payload_packet_count | 0.609 |
| seconds_from_flow_start | 0.510 |
| duration_seconds | 0.459 |
| bytes_total_lag_1 | 0.358 |

## Complemento: tempo e detecção no teste combinado

A permutação isolada do tempo decorrido reduz o macro F1 em **0,046 ± 0,009**
no XGB e **0,077 ± 0,008** na CNN. Embaralhar apenas as três flags de fase reduz
**0,004 ± 0,002** e **0,093 ± 0,007**, respectivamente. Mesmo teste novo completo,
três repetições; baselines verificados contra a análise por grupos. Timestamp
absoluto não é entrada. As medidas são correlacionadas, não aditivas e não causais.
Reprodução: `experiments/steady-update-20261124/explain_time.py`.

No teste combinado de todas as janelas, os mistos completos encontram **331/331**
conexões v2; chamam Bitcoin **2/114.180** conexões outras no XGB e **15/114.180**
na CNN. Nos mesmos alvos tardios pareados, os estritos encontram **207/207**
e confundem **2/4.409** e **31/4.409**, respectivamente. Recall de conexão igual
a 100% nesta amostra não equivale a precisão/acurácia perfeita. Nos modelos completos,
o macro F1 combinado é 0,787/0,811; nos alvos tardios, completo → estrito é
0,774 → 0,742 no XGB e 0,801 → 0,765 na CNN (sete classes presentes).

## Limites

- A mistura mantém casos de IBD reais para este lab. Sua comparação com só dados novos também muda quantidade, perfis e revisões de preparo: não isola causalmente o efeito de IBD.
- O prefix-free altera população/classes e mantém buckets de 250 ms, direção e contexto futuro. Não é mensagem isolada nem modificação física de um PCAP/handshake. Ruídos curtos podem desaparecer.
- Rótulos de atividade são aproximações por logs/tempo; os modelos não decifram mensagens. Transferências históricas são cobertura controlada, não frequência típica de relay da mainnet.
- Uma seed de treino por condição; sem teste de significância entre seeds. O ambiente continua regtest, com topologia/Core/geradores compartilhados e obfs4-shaped sintético.
- As métricas dos modelos de teste pertencem ao holdout. Não há treino final nas próprias linhas de teste nem atribuição de acurácia independente a um ajuste sobre todos os alvos.

## Reproduzir

Protocolo e comandos em `experiments/steady-update-20261124/README.md`; split em `plan.json`, contagens em `audit.json`, preservação em `validation.json`. Nenhum arquivo anterior é substituído.

Validação: 48 testes de código; 508 arquivos anteriores preservados; predições dos quatro checkpoints de 34 entradas reproduzidas sem divergências após reload; população tardia idêntica entre condições; baselines de permutação reproduzem as métricas integrais.
