"""Render the measured benchmark, without fitting or predicting again."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/benchmarks/inference-resources-20261125"
CASES = ["xgboost-cpu-1", "xgboost-cpu-6", "cnn-cpu-6", "cnn-cuda-6"]


def main():
    results = [json.loads((BASE/case/"results.json").read_text()) for case in CASES]
    assert len({(r['datasets'],r['windows'],r['flows'],r['csv_bytes']) for r in results}) == 1
    assert results[0]['prediction_digest'] == results[1]['prediction_digest']
    head = results[0]
    rows = []
    for r in results:
        phase = r['phases']['classification']
        gpu = r['gpu_memory'] or {}
        rows.append({"case":r['case'], "windows":r['windows'], "flows":r['flows'],
            "overall_seconds":r['wall_seconds'], "classification_seconds":phase['wall_seconds'],
            "classification_windows_per_second":r['windows_per_second_classification'],
            "overall_windows_per_second":r['windows_per_second_prepared_pipeline'],
            "classification_cpu_cores":phase['mean_cpu_cores'],
            "classification_cpu_seconds_per_million":phase['cpu_seconds']/r['windows']*1e6,
            "peak_process_rss_mib":r['peak_process_rss_mib'],
            "cuda_allocated_mib":gpu.get('torch_peak_allocated_mib'),
            "cuda_reserved_mib":gpu.get('torch_peak_reserved_mib'),
            "sampled_gpu_util_mean":phase.get('sampled_gpu_util_mean_percent'),
            "sampled_gpu_util_peak":phase.get('sampled_gpu_util_peak_percent')})
    with (BASE/'comparison.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=["# Custo de inferência com todos os dados preparados — 25/11/2026", "",
        f"Foram processadas **{head['windows']:,} janelas**, em **{head['flows']:,} fluxos**, "
        f"nos {head['datasets']} datasets únicos: **{head['csv_bytes']/2**20:,.1f} MiB de CSVs**. "
        "Todos os casos recebem exatamente a mesma população, incluindo janelas ambíguas. "
        "O uso de dados de treino neste ensaio serve apenas para medir recursos; não se calcula acurácia.", "",
        f"Hardware: {head['cpu_model']}; {head['logical_cpus']} CPUs lógicas. "
        f"GPU: {results[-1]['gpu_memory']['device']}. Memória física do host: "
        f"{int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemTotal:')))/2**20:.1f} GiB.","",
        "## Tempo e vazão medidos", "",
        "A classificação inclui lotes de 1.024, o cálculo dos escores, decisão de classe e, na CNN CUDA, "
        "transferências CPU/GPU. A coluna total também inclui imports, carga/aquecimento do modelo, "
        "leitura/ordenação dos CSVs e preparação das entradas. Não inclui decodificação de PCAPs "
        "nem extração das medidas a partir dos pacotes.","",
        "| Caso | Classificação (s) | Total (s) | Janelas/s, classificação | Janelas/s, total |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append(f"| {r['case']} | {r['classification_seconds']:.2f} | {r['overall_seconds']:.2f} | "
                     f"{r['classification_windows_per_second']:,.0f} | {r['overall_windows_per_second']:,.0f} |")
    lines += ["", "## CPU, RAM e VRAM", "",
        "Núcleos médios são segundos de CPU do processo divididos pelo tempo real da classificação: "
        "1,0 corresponde aproximadamente a um núcleo ocupado. RAM é o pico de RSS do processo inteiro, "
        "incluindo Python, bibliotecas, CSVs, entradas e modelo; não somente os pesos. "
        "VRAM é o pico do alocador PyTorch depois do aquecimento; a memória reservada inclui cache.", "",
        "| Caso | Núcleos médios na classificação | CPU s / milhão de janelas | Pico RAM (MiB) | Pico VRAM alocada / reservada (MiB) |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        gpu=(f"{r['cuda_allocated_mib']:.1f} / {r['cuda_reserved_mib']:.1f}" if r['cuda_allocated_mib'] is not None else '—')
        lines.append(f"| {r['case']} | {r['classification_cpu_cores']:.2f} | {r['classification_cpu_seconds_per_million']:.1f} | {r['peak_process_rss_mib']:.1f} | {gpu} |")
    gpu = rows[-1]
    with (BASE/CASES[-1]/'telemetry.csv').open() as f:
        gpu_samples = [row for row in csv.DictReader(f) if row['device_memory_mib']]
    device_peak = max(float(row['device_memory_mib']) for row in gpu_samples)
    lines += ["",f"A utilização amostrada da GPU durante a classificação teve média "
        f"**{gpu['sampled_gpu_util_mean']:.1f}%** e máximo **{gpu['sampled_gpu_util_peak']:.0f}%**. "
        "São leituras do dispositivo inteiro via nvidia-smi, não uso exclusivo por processo. "
        "Há amostras de RAM a cada 50 ms e de GPU aproximadamente a cada 0,5 s mais o tempo da consulta; "
        f"a série está em telemetry.csv. O pico amostrado de memória usada do dispositivo inteiro "
        f"foi **{device_peak:.0f} MiB**, incluindo contexto CUDA e possíveis usos externos, "
        "além das alocações rastreadas pelo PyTorch.", "", "## Custo por etapa", "",
        "| Caso | Imports/modelo/aquecimento (s) | Leitura/ordenação (s) | Entradas/contexto (s) | Classificação (s) |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for r in results:
        times=[r['phases'][k]['wall_seconds'] for k in ['imports_model_warmup','csv_read_sort','features_context','classification']]
        lines.append('| '+r['case']+' | '+' | '.join(f'{t:.2f}' for t in times)+' |')
    xgb=results[0]['model_details'];cnn=results[2]['model_details']
    lines += ["", "## Modelos e verificações", "",
        f"O XGBoost tem **{xgb['boosting_rounds']} rodadas de boosting e {xgb['trees']:,} árvores** "
        "(saídas multiclasse), não apenas uma árvore por rodada. "
        f"A CNN tem **{cnn['parameters']:,} parâmetros**. Os checkpoints ocupam "
        f"{results[0]['model_source']['bytes']/2**20:.2f} MiB e {results[2]['model_source']['bytes']/2**20:.2f} MiB, respectivamente.","",
        "Os digests das previsões XGBoost de 1 e 6 threads coincidem. "
        f"Os digests CNN CPU/GPU {'coincidem' if results[2]['prediction_digest']==results[3]['prediction_digest'] else 'diferem; diferenças numéricas entre backends podem afetar decisões próximas do empate'}. "
        "Cada caso verifica a identidade do checkpoint e dos datasets antes/depois. "
        "As previsões são agregadas, sem sobrescrever modelos, dados ou avaliações anteriores.","",
        "## O que isto permite concluir", "",
        "Estes números medem o custo local de classificar entradas já extraídas. "
        "A GPU não é requisito para inferência: os casos CPU efetivamente percorrem toda a população. "
        "Os resultados não medem Gbit/s de inspeção, custo de captura/extração, "
        "rastreio de conexões em escala de operadora ou latência para decidir um bloqueio. "
        "Bytes de CSV não são bytes originais da rede e as janelas de diferentes fluxos sobrepõem-se no tempo.","",
        "É uma passagem completa por configuração, com tempos por dataset registrados, "
        "não uma repetição de benchmarks independentes. O cache de arquivos pode favorecer casos posteriores; "
        "carga externa, temperatura e gerenciamento de energia do notebook também influenciam. "
        "Os fluxos são processados um dataset por vez, limitando RAM; este pico não representa guardar toda a campanha simultaneamente. "
        "Os modelos continuam retrospectivos, com contexto futuro e estatísticas de fluxo completo.","",
        "Comandos, escopo e coleta em `experiments/inference-resources-20261125/README.md`. "
        "Resultados brutos em `artifacts/benchmarks/inference-resources-20261125/`."]
    path=ROOT/'docs/results-inference-resources-2026-11-25.md'
    with path.open('x') as f:
        f.write('\n'.join(lines)+'\n')
    print(path)


if __name__=='__main__':
    main()
