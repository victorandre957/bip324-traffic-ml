# A abertura denuncia as atividades posteriores? — 21/11/2026

Os modelos atuais podem usar a abertura observada em predições posteriores: cinco features estáticas são repetidas em todas as janelas. Não recebem o resultado de uma classificação anterior de handshake. A CNN também recebe até quatro buckets de cada lado e não mantém estado entre predições. Não há um detector de handshake obrigatório antes do classificador.

A comparação mostra que a abertura não é a única fonte de sinal. Sem o prefixo e sem o histórico original, o macro F1 combinado foi de 0,752 para 0,737 no XGBoost e de 0,778 para 0,778 na CNN (arredondado). A CNN retém melhor o F1 de atividade nesse agregado, mas aumenta falsos positivos por conexão: 18/3.133 ruídos no caso estrito, contra 3/3.133 no modelo atual. O XGBoost estrito encontra 156/157 conexões Bitcoin e confunde 3/3.133 ruídos; a CNN encontra 157/157 e confunde 18/3.133.

Portanto, não é adequado direcionar a pesquisa de ocultação exclusivamente ao handshake. Há sinal nas atividades posteriores de inv, tx, cmpctblock e, com desempenho inferior, getdata. Isso não demonstra que toda mensagem isolada seja identificável. A hipótese de menor dependência da CNN é compatível com o F1 agregado desta comparação, mas não constitui uma regra da arquitetura nem melhora uniforme: o custo aparece nos erros contra ruído, e o caso estrito remove outras informações além do handshake.

## Desenho

Mesmos 33 datasets/split de 09/11, seis capturas de teste congeladas. Os originais não são reescritos. Mesmos hiperparâmetros/seeds, sem seleção por desempenho de teste. Comparação:

- Atual: modelos de 09/11, 34 features, congelados.
- Sem abertura: retreino de cada arquitetura com 29 features; remove entropia inicial, primeiros payloads e primeiros voos. Idade, totais e contexto ainda podem carregar informação da abertura.
- Estrito: remove os primeiros 30 s de todos os fluxos, inclusive ruído; retreina com 22 features, sem abertura, idade/fases ou totais do fluxo original. Recalcula lags/leads, acumulados e primeiro intervalo por direção. Contexto da CNN não cruza o corte.

Na comparação principal, todas as condições são avaliadas nas mesmas janelas com idade observada >=30 s, nos mesmos fluxos. Os 30 s são escolhidos passivamente; logs apenas auditam a ausência de handshake conhecido, sem escolher as linhas que permanecem. Não há shaping/padding.

## Atividade após 30 s

Macro F1 das seis classes presentes: other, v2 residual, inv, getdata, tx, cmpctblock. Não inclui classes ausentes. Atividades ambíguas ficam fora deste F1, mas entram na detecção.

| Modelo | Entradas | Acelerado | Ritmo mainnet | Combinado |
| --- | --- | ---: | ---: | ---: |
| xgboost | Atual, com abertura | 0.709 | 0.748 | 0.752 |
| xgboost | Sem 5 features de abertura | 0.705 | 0.753 | 0.753 |
| xgboost | Sem prefixo e histórico original | 0.702 | 0.714 | 0.737 |
| cnn | Atual, com abertura | 0.754 | 0.751 | 0.778 |
| cnn | Sem 5 features de abertura | 0.756 | 0.766 | 0.786 |
| cnn | Sem prefixo e histórico original | 0.744 | 0.755 | 0.778 |

## Atividades no teste combinado

| Atividade | Janelas | XGB atual | XGB sem abertura | XGB estrito | CNN atual | CNN sem abertura | CNN estrita |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| inv | 16,269 | 0.893 | 0.890 | 0.880 | 0.917 | 0.911 | 0.927 |
| getdata | 773 | 0.416 | 0.449 | 0.403 | 0.440 | 0.448 | 0.433 |
| tx | 731 | 0.804 | 0.812 | 0.803 | 0.820 | 0.844 | 0.822 |
| cmpctblock | 1,008 | 0.799 | 0.800 | 0.780 | 0.777 | 0.797 | 0.797 |
| v2 residual | 7,067 | 0.599 | 0.568 | 0.558 | 0.714 | 0.716 | 0.689 |
| other | 225,387 | 1.000 | 0.999 | 1.000 | 1.000 | 1.000 | 0.999 |

## Bitcoin versus ruído, sem outro modelo binário

Mesmas predições multiclasse agrupadas. Detecção inclui atividades ambíguas com transporte conhecido; voto por conexão usa somente janelas posteriores ao corte.

| Modelo | Entradas | Bitcoin perdido / janelas v2 | Ruído chamado Bitcoin / janelas ruído | Conexões v2 encontradas | Conexões ruído chamadas Bitcoin |
| --- | --- | ---: | ---: | ---: | ---: |
| xgboost | Atual, com abertura | 4 / 45,814 | 99 / 225,387 | 157 / 157 | 1 / 3133 |
| cnn | Atual, com abertura | 39 / 45,814 | 35 / 225,387 | 157 / 157 | 3 / 3133 |
| xgboost | Sem 5 features de abertura | 97 / 45,814 | 595 / 225,387 | 156 / 157 | 8 / 3133 |
| cnn | Sem 5 features de abertura | 41 / 45,814 | 45 / 225,387 | 156 / 157 | 2 / 3133 |
| xgboost | Sem prefixo e histórico original | 40 / 45,814 | 146 / 225,387 | 156 / 157 | 3 / 3133 |
| cnn | Sem prefixo e histórico original | 158 / 45,814 | 277 / 225,387 | 157 / 157 | 18 / 3133 |

## Blocos completos e atividades precoces

Todos os 371 alvos de block completo do conjunto original ocorrem antes do corte. O treino/teste estrito não contém essa classe: não permite concluir independência da abertura para block. A avaliação adicional abaixo compara o modelo atual com a remoção apenas das cinco features estáticas, em todos os alvos não rotulados como handshake, inclusive os precoces. Nesse recorte ainda pode existir handshake nas features/contexto restantes.

| Modelo | Atividade | Janelas | Atual F1 | Sem 5 features F1 |
| --- | --- | ---: | ---: | ---: |
| xgboost | block | 88 | 0.615 | 0.636 |
| xgboost | cmpctblock | 1057 | 0.796 | 0.797 |
| xgboost | inv | 16986 | 0.892 | 0.889 |
| xgboost | getdata | 830 | 0.422 | 0.452 |
| xgboost | tx | 770 | 0.801 | 0.809 |
| cnn | block | 88 | 0.805 | 0.790 |
| cnn | cmpctblock | 1057 | 0.767 | 0.794 |
| cnn | inv | 16986 | 0.915 | 0.909 |
| cnn | getdata | 830 | 0.447 | 0.457 |
| cnn | tx | 770 | 0.815 | 0.835 |

## Limites de interpretação

- População total: 2,494,946 janelas/440,510 fluxos; retida: 1,689,171 janelas/20,248 fluxos. Muitos ruídos curtos desaparecem. Estes números são sobre fluxos persistentes, não sobre todo o tráfego original. As três condições da comparação principal usam a mesma população retida; a avaliação adicional de atividades precoces é identificada separadamente.
- Bom desempenho no caso estrito demonstra sinal posterior disponível para os modelos. Uma queda não mede um efeito causal exclusivo do handshake: também mudam entradas globais, população e classes de treino. A fase chamada handshake no contrato original é idade, não confirmação criptográfica.
- Ambos usam metadados passivos; não leem o tipo cifrado de mensagem nem recebem IP/porta/log como entrada. Janelas podem conter mensagens misturadas. Os rótulos de atividade são aproximações por logs/tempo.
- O estrito ainda tem tamanhos, direção, intervalos e contexto futuro dentro do trecho retido; não é um classificador de mensagem isolada nem um teste de detecção online. Mantém a grade original de 250 ms: não recria/reagrega um PCAP a partir do primeiro pacote restante.
- Há apenas um treino por condição/arquitetura (seed 42), sem teste de significância entre seeds. Diferenças pequenas de F1 não estabelecem superioridade de uma condição.
- Os resultados não demonstram eficácia de alterar o handshake ou aplicar padding. Para block completo, é preciso obter transferências em conexões já estabelecidas e com abertura distante da atividade.

## Reprodução

[Receita e condições](../experiments/handshake-dependence-20261121/README.md). Artefatos em `artifacts/evaluation/handshake-dependence-20261121/`; relatório tabular em `artifacts/reports/handshake-dependence-20261121/`. Modelos de diagnóstico são separados dos de produção.

Validação: 47 testes passaram; 418 arquivos anteriores de dados/modelos mantiveram tamanho e mtime; 274.529 predições sobrepostas por condição/arquitetura foram reproduzidas sem divergências entre as avaliações principal e adicional.
