"""Summarise completed frozen comparisons, without running inference or fitting."""
import json
from pathlib import Path

import pandas as pd

from bip324_traffic_ml.artifacts import new_directory, write_json

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EVAL = ROOT / "artifacts/evaluation/steady-update-20261124"
DEST = ROOT / "artifacts/reports/steady-update-20261124"
ARCH = ("xgboost", "cnn")
CONDITIONS = ("previous_frozen", "steady_only", "mixed_full")
NAMES = {"previous_frozen": "Anterior congelado", "steady_only": "Só dados novos",
         "mixed_full": "Antigos + novos", "mixed_post_prefix": "Mistura sem prefixo"}
LABELS = {"handshake": "handshake", "block": "block", "compact_block": "cmpctblock",
          "inventory": "inv", "request": "getdata", "transaction": "tx",
          "bitcoin_v2_other": "v2 residual", "other": "other"}


def read(condition, architecture, cohort="steady", late=False, task="activity"):
    path = EVAL / condition / architecture
    if condition != "mixed_post_prefix":
        path = path / ("post_30s" if late else "all_windows")
    return json.loads((path / cohort / task / "metrics.json").read_text())


audit = json.loads((HERE / "audit.json").read_text())
plan = json.loads((HERE / "plan.json").read_text())
all_scores = []
for condition in CONDITIONS + ("mixed_post_prefix",):
    for architecture in ARCH:
        for cohort in ("previous_profiles", "steady", "combined"):
            for late in ([True] if condition == "mixed_post_prefix" else [False, True]):
                a = read(condition, architecture, cohort, late)
                d = read(condition, architecture, cohort, late, "detection")
                all_scores.append({"condition": condition, "architecture": architecture,
                    "cohort": cohort, "scope": "post_30s" if late else "all_windows",
                    "activity_macro_f1": a["macro_f1_present_classes"],
                    "activity_samples": a["test_samples"],
                    **{f"window_{k}": v for k, v in d["window_detection"].items()},
                    **{f"flow_{k}": v for k, v in d["flow_detection"].items()}})

lines = ["# Retreino com atividade em conexões estabelecidas — 24/11/2026", "",
    "A comparação inclui os dados antigos com IBD e os novos com cadeia pré-carregada e "
    "transferências históricas tardias. Mantém os modelos anteriores intactos e distingue "
    "aprendizado só no perfil novo, mistura de todos os domínios e mistura sem abertura.", "",
    "## Auditoria e split", "",
    f"- Novos dados: {audit['new_activity_counts']['block']} janelas block; todas permanecem "
    f"após 30 s, junto com {audit['new_late_activity_counts']['transaction']} janelas tx.",
    "- Os 540 re-fetches históricos foram confirmados no lab; não são 540 amostras independentes. "
    "Cada mensagem pode ocupar várias janelas e compartilhar janela com outras atividades.",
    "- Sorteio fixado antes das predições: duas capturas completas por perfil, seed 20261124. "
    "12 novas para treino, 6 para teste; os seis testes antigos permanecem reservados.",
    "- Testes novos: " + ", ".join(f"`{r}`" for r in plan["steady_test_runs"]) + ".",
    "- Experimento: 51 datasets únicos, sem duplicar as versões antigas/auditadas dos mesmos "
    "PCAPs mainnet. A mistura usa 39 no ajuste e reserva 12 para testes. Todos os domínios "
    "participam; testes não entram no treino. Nenhum parâmetro/época é selecionado pelo teste.", "",
    "## Atividade no teste novo, oito classes", "",
    "| Treino | XGB macro F1 | CNN macro F1 |",
    "| --- | ---: | ---: |"]
for c in CONDITIONS:
    lines.append(f"| {NAMES[c]} | {read(c, 'xgboost')['macro_f1_present_classes']:.3f} | {read(c, 'cnn')['macro_f1_present_classes']:.3f} |")
lines += ["", "| Atividade | Janelas | XGB anterior | XGB só novos | XGB misto | CNN anterior | CNN só novos | CNN mista |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
for label in LABELS:
    base = read("previous_frozen", "xgboost")["per_class"][label]
    scores = [read(c, a)["per_class"][label]["f1-score"] for a in ARCH for c in CONDITIONS]
    lines.append(f"| {LABELS[label]} | {int(base['support'])} | " + " | ".join(f"{v:.3f}" for v in scores) + " |")
lines += ["", "## Generalização aos testes antigos", "",
          "| Treino | XGB macro F1 | CNN macro F1 |", "| --- | ---: | ---: |"]
for c in CONDITIONS:
    lines.append(f"| {NAMES[c]} | {read(c, 'xgboost', 'previous_profiles')['macro_f1_present_classes']:.3f} | "
                 f"{read(c, 'cnn', 'previous_profiles')['macro_f1_present_classes']:.3f} |")
lines += ["", "## Detecção no teste novo: mesmas predições multiclasse", "",
          "Inclui atividades ambíguas com transporte conhecido. As contagens por conexão usam "
          "voto majoritário nas janelas avaliadas, sem um segundo modelo binário.", "",
          "| Modelo | Treino | Bitcoin perdido / janelas v2 | Ruído chamado Bitcoin / janelas ruído | Conexões Bitcoin encontradas | Conexões ruído chamadas Bitcoin |",
          "| --- | --- | ---: | ---: | ---: | ---: |"]
for a in ARCH:
    for c in CONDITIONS:
        d = read(c, a, task="detection")
        w, f = d["window_detection"], d["flow_detection"]
        lines.append(f"| {a} | {NAMES[c]} | {w['false_negative']} / {w['positive_samples']} | "
                     f"{w['false_positive']} / {w['negative_samples']} | {f['true_positive']} / {f['positive_samples']} | "
                     f"{f['false_positive']} / {f['negative_samples']} |")
lines += ["", "## Dependência da abertura, agora incluindo block tardio", "",
          "As mesmas janelas posteriores a 30 s são comparadas nos três casos. O modelo antigo "
          "e a mistura de 34 entradas retêm abertura/contexto original; o estrito é retreinado "
          "sem prefixo, idade/fases, abertura e totais originais, reconstruindo o contexto restante. "
          "O estrito não recebe alvos de handshake; o F1 usa as sete classes presentes no recorte.", "",
          "| Modelo | Representação | Macro F1 | block F1 | getdata F1 | tx F1 | inv F1 |",
          "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
for a in ARCH:
    for c in ("previous_frozen", "mixed_full", "mixed_post_prefix"):
        v = read(c, a, late=True)
        scores = [v["macro_f1_present_classes"]] + [v["per_class"][l]["f1-score"]
                  for l in ("block", "request", "transaction", "inventory")]
        lines.append(f"| {a} | {NAMES[c]} | " + " | ".join(f"{x:.3f}" for x in scores) + " |")
lines += ["", "| Modelo | Representação | Conexões Bitcoin encontradas | Ruído chamado Bitcoin |",
          "| --- | --- | ---: | ---: |"]
for a in ARCH:
    for c in ("mixed_full", "mixed_post_prefix"):
        f = read(c, a, late=True, task="detection")["flow_detection"]
        lines.append(f"| {a} | {NAMES[c]} | {f['true_positive']} / {f['positive_samples']} | "
                     f"{f['false_positive']} / {f['negative_samples']} |")
lines += ["", "## Quais grupos afetam os modelos mistos?", "",
          "Permutação no teste steady completo, 3 repetições; cada grupo é embaralhado em todo "
          "o contexto da CNN. Queda absoluta de macro F1: não é causal, não soma entre grupos "
          "e não equivale a retirar features e retreinar.", "",
          "| Grupo | Queda XGB | Queda CNN |", "| --- | ---: | ---: |"]
explanations = {}
for a in ARCH:
    p = ROOT / "artifacts/explanations" / f"steady-update-20261124-{a}-permutation-full/permutation_summary.json"
    explanations[a] = {v["group"]: v for v in json.loads(p.read_text())["importance"]}
for group in ("current_window", "whole_flow", "burst_timing", "neighboring_windows", "opening_exchange", "connection_age", "transport"):
    values = [explanations[a][group] for a in ARCH]
    lines.append(f"| {group} | " + " | ".join(f"{v['macro_f1_drop_mean']:.3f} ± {v['macro_f1_drop_std']:.3f}" for v in values) + " |")
lines += ["", "### Dependência específica de block", "",
          "Três maiores quedas de F1 da classe block por arquitetura, na mesma permutação; "
          "os grupos se sobrepõem em informação e as quedas não são somáveis.", "",
          "| Modelo | Grupo | Queda de F1 block |", "| --- | --- | ---: |"]
for a in ARCH:
    p = ROOT / "artifacts/explanations" / f"steady-update-20261124-{a}-permutation-full/permutation_by_class.csv"
    data = pd.read_csv(p)
    top = data.loc[data["class"].eq("block")].nlargest(3, "f1_drop_mean")
    for row in top.itertuples(index=False):
        lines.append(f"| {a} | {row.group} | {row.f1_drop_mean:.3f} ± {row.f1_drop_std:.3f} |")
lines += ["", "### Atribuição individual do XGBoost misto", "",
          "TreeSHAP em margem bruta, ponderação pela população; estes números não são quedas de F1.", "",
          "| Entrada | SHAP absoluto médio |", "| --- | ---: |"]
shap = pd.read_csv(ROOT / "artifacts/explanations/steady-update-20261124-xgboost-shap/global_importance.csv")
for row in shap.head(5).itertuples(index=False):
    lines.append(f"| {row.feature} | {row.mean_abs_shap:.3f} |")
lines += ["", "## Limites", "",
    "- A mistura mantém casos de IBD reais para este lab. Sua comparação com só dados novos "
    "também muda quantidade, perfis e revisões de preparo: não isola causalmente o efeito de IBD.",
    "- O prefix-free altera população/classes e mantém buckets de 250 ms, direção e contexto futuro. "
    "Não é mensagem isolada nem modificação física de um PCAP/handshake. Ruídos curtos podem desaparecer.",
    "- Rótulos de atividade são aproximações por logs/tempo; os modelos não decifram mensagens. "
    "Transferências históricas são cobertura controlada, não frequência típica de relay da mainnet.",
    "- Uma seed de treino por condição; sem teste de significância entre seeds. O ambiente continua "
    "regtest, com topologia/Core/geradores compartilhados e obfs4-shaped sintético.",
    "- As métricas dos modelos de teste pertencem ao holdout. Não há treino final nas próprias "
    "linhas de teste nem atribuição de acurácia independente a um ajuste sobre todos os alvos.", "",
    "## Reproduzir", "",
    "Protocolo e comandos em `experiments/steady-update-20261124/README.md`; split em `plan.json`, "
    "contagens em `audit.json`, preservação em `validation.json`. Nenhum arquivo anterior é substituído.", ""]
with new_directory(DEST) as out:
    pd.DataFrame(all_scores).to_csv(out / "comparison.csv", index=False)
    (out / "report.md").write_text("\n".join(lines))
    write_json(out / "plan.json", plan)
print(DEST / "report.md")
