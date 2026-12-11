"""Publish a repository report from completed diagnostic artifacts, without fitting."""

import argparse
import json
from pathlib import Path

import pandas as pd

from bip324_traffic_ml.artifacts import new_directory, write_json

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input-dir", type=Path,
                    default=ROOT / "artifacts/evaluation/handshake-dependence-20261121")
parser.add_argument("--output-dir", type=Path,
                    default=ROOT / "artifacts/reports/handshake-dependence-20261121")
args = parser.parse_args()
conditions = ("full_frozen", "without_opening", "post_prefix")
architectures = ("xgboost", "cnn")
names = {"full_frozen": "Atual, com abertura", "without_opening": "Sem 5 features de abertura",
         "post_prefix": "Sem prefixo e histórico original"}
labels = {"inventory": "inv", "request": "getdata", "transaction": "tx",
          "compact_block": "cmpctblock", "block": "block",
          "bitcoin_v2_other": "v2 residual", "other": "other"}
rows = []
reports = {}
for condition in conditions:
    for architecture in architectures:
        directory = args.input_dir / condition / architecture
        for cohort in ("historical", "mainnet", "combined"):
            activity = json.loads((directory / cohort / "activity/metrics.json").read_text())
            detection = json.loads((directory / cohort / "detection/metrics.json").read_text())
            reports[(condition, architecture, cohort)] = activity
            rows.append({"condition": condition, "architecture": architecture, "cohort": cohort,
                         "activity_samples": activity["test_samples"],
                         "activity_macro_f1": activity["macro_f1_present_classes"],
                         **{f"window_{k}": v for k, v in detection["window_detection"].items()},
                         **{f"flow_{k}": v for k, v in detection["flow_detection"].items()}})
table = pd.DataFrame(rows)
audit = json.loads((args.input_dir / "audit/audit.json").read_text())
lines = [
    "# A abertura denuncia as atividades posteriores? — 21/11/2026", "",
    "Os modelos atuais podem usar a abertura observada em predições posteriores: cinco features "
    "estáticas são repetidas em todas as janelas. Não recebem o resultado de uma classificação "
    "anterior de handshake. A CNN também recebe até quatro buckets de cada lado e não mantém "
    "estado entre predições. Não há um detector de handshake obrigatório antes do classificador.", "",
    "## Desenho", "",
    "Mesmos 33 datasets/split de 09/11, seis capturas de teste congeladas. Os originais não são "
    "reescritos. Mesmos hiperparâmetros/seeds, sem seleção por desempenho de teste. Comparação:", "",
    "- Atual: modelos de 09/11, 34 features, congelados.",
    "- Sem abertura: retreino de cada arquitetura com 29 features; remove entropia inicial, "
    "primeiros payloads e primeiros voos. Idade, totais e contexto ainda podem carregar informação da abertura.",
    "- Estrito: remove os primeiros 30 s de todos os fluxos, inclusive ruído; retreina com 22 features, "
    "sem abertura, idade/fases ou totais do fluxo original. Recalcula lags/leads, acumulados e "
    "primeiro intervalo por direção. Contexto da CNN não cruza o corte.", "",
    "Na comparação principal, todas as condições são avaliadas nas mesmas janelas com idade observada >=30 s, "
    "nos mesmos fluxos. Os 30 s são escolhidos passivamente; logs apenas auditam a ausência "
    "de handshake conhecido, sem escolher as linhas que permanecem. Não há shaping/padding.", "",
    "## Atividade após 30 s", "",
    "Macro F1 das seis classes presentes: other, v2 residual, inv, getdata, tx, cmpctblock. "
    "Não inclui classes ausentes. Atividades ambíguas ficam fora deste F1, mas entram na detecção.", "",
    "| Modelo | Entradas | Acelerado | Ritmo mainnet | Combinado |",
    "| --- | --- | ---: | ---: | ---: |",
]
for architecture in architectures:
    for condition in conditions:
        metrics = [reports[(condition, architecture, cohort)]["macro_f1_present_classes"]
                   for cohort in ("historical", "mainnet", "combined")]
        lines.append(f"| {architecture} | {names[condition]} | " + " | ".join(f"{v:.3f}" for v in metrics) + " |")
lines += ["", "## Atividades no teste combinado", "",
          "| Atividade | Janelas | XGB atual | XGB sem abertura | XGB estrito | CNN atual | CNN sem abertura | CNN estrita |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
for label in ("inventory", "request", "transaction", "compact_block", "bitcoin_v2_other", "other"):
    base = reports[("full_frozen", "xgboost", "combined")]["per_class"][label]
    scores = [reports[(condition, architecture, "combined")]["per_class"][label]["f1-score"]
              for architecture in architectures for condition in conditions]
    lines.append(f"| {labels[label]} | {int(base['support']):,} | " + " | ".join(f"{v:.3f}" for v in scores) + " |")
lines += ["", "## Bitcoin versus ruído, sem outro modelo binário", "",
          "Mesmas predições multiclasse agrupadas. Detecção inclui atividades ambíguas com transporte "
          "conhecido; voto por conexão usa somente janelas posteriores ao corte.", "",
          "| Modelo | Entradas | Bitcoin perdido / janelas v2 | Ruído chamado Bitcoin / janelas ruído | Conexões v2 encontradas | Conexões ruído chamadas Bitcoin |",
          "| --- | --- | ---: | ---: | ---: | ---: |"]
for row in rows:
    if row["cohort"] != "combined":
        continue
    lines.append(f"| {row['architecture']} | {names[row['condition']]} | "
                 f"{row['window_false_negative']:,} / {row['window_positive_samples']:,} | "
                 f"{row['window_false_positive']:,} / {row['window_negative_samples']:,} | "
                 f"{row['flow_true_positive']} / {row['flow_positive_samples']} | "
                 f"{row['flow_false_positive']} / {row['flow_negative_samples']} |")
lines += ["", "## Blocos completos e atividades precoces", "",
          "Todos os 371 alvos de block completo do conjunto original ocorrem antes do corte. "
          "O treino/teste estrito não contém essa classe: não permite concluir independência da abertura "
          "para block. A avaliação adicional abaixo compara o modelo atual com a remoção apenas das "
          "cinco features estáticas, em todos os alvos não rotulados como handshake, inclusive os precoces. "
          "Nesse recorte ainda pode existir handshake nas features/contexto restantes.", "",
          "| Modelo | Atividade | Janelas | Atual F1 | Sem 5 features F1 |",
          "| --- | --- | ---: | ---: | ---: |"]
for architecture in architectures:
    for label in ("block", "compact_block", "inventory", "request", "transaction"):
        metrics = []
        for condition in conditions[:2]:
            p = args.input_dir / "non_handshake_targets" / condition / architecture / "combined/activity/metrics.json"
            metrics.append(json.loads(p.read_text())["per_class"][label])
        lines.append(f"| {architecture} | {labels[label]} | {int(metrics[0]['support'])} | "
                     f"{metrics[0]['f1-score']:.3f} | {metrics[1]['f1-score']:.3f} |")
lines += ["", "## Limites de interpretação", "",
          f"- População total: {audit['original']['windows']:,} janelas/{audit['original']['flows']:,} fluxos; "
          f"retida: {audit['retained']['windows']:,} janelas/{audit['retained']['flows']:,} fluxos. "
          "Muitos ruídos curtos desaparecem. Estes números são sobre fluxos persistentes, não sobre "
          "todo o tráfego original. A comparação principal usa a mesma população retida; a avaliação "
          "adicional de atividades precoces é identificada separadamente.",
          "- Bom desempenho no caso estrito demonstra sinal posterior disponível para os modelos. "
          "Uma queda não mede um efeito causal exclusivo do handshake: também mudam entradas globais, "
          "população e classes de treino. A fase chamada handshake no contrato original é idade, não confirmação criptográfica.",
          "- Ambos usam metadados passivos; não leem o tipo cifrado de mensagem nem recebem IP/porta/log como entrada. "
          "Janelas podem conter mensagens misturadas. Os rótulos de atividade são aproximações por logs/tempo.",
          "- O estrito ainda tem tamanhos, direção, intervalos e contexto futuro dentro do trecho retido; "
          "não é um classificador de mensagem isolada nem um teste de detecção online. Mantém a grade original "
          "de 250 ms: não recria/reagrega um PCAP a partir do primeiro pacote restante.",
          "- Há apenas um treino por condição/arquitetura (seed 42), sem teste de significância entre seeds. "
          "Diferenças pequenas de F1 não estabelecem superioridade de uma condição.",
          "- Os resultados não demonstram eficácia de alterar o handshake ou aplicar padding. Para block completo, "
          "é preciso obter transferências em conexões já estabelecidas e com abertura distante da atividade.", "",
          "## Reprodução", "",
          "[Receita e condições](../experiments/handshake-dependence-20261121/README.md). "
          "Artefatos em `artifacts/evaluation/handshake-dependence-20261121/`; relatório tabular em "
          "`artifacts/reports/handshake-dependence-20261121/`. Modelos de diagnóstico são separados dos de produção.", ""]
with new_directory(args.output_dir) as target:
    table.to_csv(target / "comparison.csv", index=False)
    (target / "report.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(target / "sources.json", {"input_dir": str(args.input_dir.resolve())})
print(args.output_dir / "report.md")
