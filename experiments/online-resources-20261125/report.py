"""Summarize causal accuracy, shared packet replay and real-time paced probes."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'artifacts/benchmarks/online-resources-20261125'


def load(path):return json.loads(path.read_text())


def main():
    full=load(BASE/'throughput/paired-cpu-cuda/results.json')
    sources=full['sources']
    wall=sum(s['wall_seconds'] for s in sources)
    cpu=sum(s['cpu_seconds'] for s in sources)
    packets=sum(s['packets'] for s in sources)
    windows=sum(s['windows'] for s in sources)
    size=sum(s['pcap_file_bytes'] for s in sources)
    duration=sum(s['capture_span_seconds'] for s in sources)
    with (BASE/'throughput/paired-cpu-cuda/telemetry.csv').open() as stream:
        gpu_samples=[row for row in csv.DictReader(stream) if row['gpu_util_percent']]
    gpu_mean=sum(float(row['gpu_util_percent']) for row in gpu_samples)/len(gpu_samples)
    gpu_peak=max(float(row['gpu_util_percent']) for row in gpu_samples)
    gpu_memory=max(float(row['device_memory_mib']) for row in gpu_samples)
    lines=['# Pacotes até classificação: esteira causal — 25/11/2026','',
        '## O que mudou','',
        'Este ensaio **decodifica o PCAP misturado, separa fluxos, fecha janelas e executa os modelos na mesma passagem**. '
        'Não lê CSVs de features durante o replay. Usa modelos retreinados com 23 entradas causais, '
        'sem leads, totais do fluxo completo ou resumos finais da abertura. '
        'A CNN recebe a janela atual e os oito buckets anteriores; os pesos e modelos offline foram preservados.','',
        'Há dois ensaios: replay acelerado de todos os PCAPs originais disponíveis e um prefixo de 60 s '
        'reproduzido no ritmo original para cada configuração isolada. São reproduções de arquivos existentes, não novas simulações ou captura live.','',
        '## Todos os PCAPs disponíveis, esteira compartilhada','',
        f'**{len(sources)} PCAPs**, **{size/2**30:.2f} GiB**, **{packets:,} pacotes TCP/UDP** '
        f'e **{windows:,} janelas**. As capturas somam {duration/3600:.2f} horas. '
        f'Faltam os PCAPs originais de {len(full["sources_missing_raw_pcaps"])} dos 51 datasets preparados; '
        'eles não foram reconstruídos nem substituídos por CSV neste ensaio. O benchmark offline anterior percorreu os 51 datasets.','',
        'Parsing, separação e medidas são compartilhados, seguidos por XGBoost na CPU (uma thread) e CNN na GPU. '
        'O tempo total inclui as duas classificações, serializadas para cada lote. O pico de RAM abaixo é do processo combinado.','',
        '| Medida | Resultado |','| --- | ---: |',
        f'| Tempo da esteira, excluindo carga/aquecimento | {wall:.2f} s |',
        f'| CPU consumida | {cpu:.2f} s |',
        f'| Núcleos médios | {cpu/wall:.2f} |',
        f'| Pacotes TCP/UDP por segundo de processamento | {packets/wall:,.0f} |',
        f'| Janelas classificadas por segundo da esteira | {windows/wall:,.0f} |',
        f'| Velocidade relativa à duração das capturas | {duration/wall:.1f}× |',
        f'| Pico de RSS do processo | {full["peak_process_rss_mib"]:.1f} MiB |',
        f'| Pico PyTorch alocado / reservado na GPU | {full["torch_peak_allocated_mib"]:.1f} / {full["torch_peak_reserved_mib"]:.1f} MiB |',
        f'| Maior quantidade de estados de fluxo simultâneos num PCAP | {max(s["peak_active_flows"] for s in sources):,} |','',
        '| Classificador no replay compartilhado | Tempo de inferência | CPU consumida |','| --- | ---: | ---: |']
    for name,m in full['classifier_times'].items():
        lines.append(f'| {name} | {m["wall_seconds"]:.2f} s | {m["cpu_seconds"]:.2f} s |')
    lines += ['', f'A GPU teve utilização amostrada média de **{gpu_mean:.2f}%**, pico de **{gpu_peak:.0f}%** '
        f'e pico de memória do dispositivo de **{gpu_memory:.0f} MiB**. Estes valores são do dispositivo inteiro, '
        'incluindo contexto CUDA e possíveis outros usos; diferem das alocações do PyTorch na tabela.',
        '', 'O volume em GiB identifica arquivos PCAP completos, incluindo seus cabeçalhos. '
        'Não é um ensaio de porta Ethernet, perdas de NIC ou vazão sustentada de uma operadora. '
        'A velocidade relativa usa durações somadas de workloads distintos; não equivale a essa quantidade de links simultâneos.','',
        '## Replay no ritmo original: 60 segundos','',
        'Cada configuração roda em processo separado no prefixo do mesmo PCAP reservado (`ml-steady-v1-006`). '
        'O parser e os modelos trabalham durante a chegada simulada dos pacotes, com deadlines de fechamento e lote. '
        'O reorder buffer acrescenta 1 s e a espera máxima por lote é 250 ms. '
        'Latência é medida do fim da janela ao término da previsão, sem usar o fim da conexão.','',
        '| Caso | Pacotes | Janelas | Núcleos médios durante replay | Pico RAM (MiB) | Latência p50 / p99 / máxima (s) | Lag de ingestão p99 (s) |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for case in ['xgboost-cpu-1','cnn-cpu-1','cnn-cpu-6','cnn-cuda-6']:
        d=load(BASE/'paced'/case/'results.json');s=d['sources'][0]
        latency=s['decision_latency_from_window_end_seconds'];lag=s['sampled_input_lag_seconds']
        lines.append(f'| {case} | {s["packets"]:,} | {s["windows"]:,} | {s["cpu_seconds"]/s["wall_seconds"]:.3f} | {d["peak_process_rss_mib"]:.1f} | '
            f'{latency["0.5"]:.3f} / {latency["0.99"]:.3f} / {latency["1.0"]:.3f} | {lag["0.99"]:.4f} |')
    lines += ['', 'O lag é amostrado a cada 64 pacotes. A sustentação vale para o ritmo observado neste prefixo, '
        'não para qualquer taxa de chegada. Pico de RAM inclui importações/modelo e aquecimento. '
        'Medições de GPU são do dispositivo ou do alocador PyTorch conforme indicado nas saídas brutas.','',
        '## Acurácia dos modelos causais','',
        'Retreino com os mesmos 51 datasets e split anterior por execução, mantendo as 12 execuções de teste fora do ajuste. '
        'A tabela usa as janelas preparadas reservadas, com representação causal. '
        'Ela não reutiliza as pontuações dos modelos de 34 entradas.','',
        '| Modelo | Pontuação média por classe | Precisão v2 por janela | Recall v2 por janela | Ruído/v1 chamado v2 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for arch in ['xgboost','cnn']:
        p=ROOT/'models'/f'online-causal-20261125-{arch}'/'evaluation/combined'
        a=load(p/'activity/metrics.json');d=load(p/'detection/metrics.json')['window_detection']
        lines.append(f'| {arch} | {a["macro_f1_present_classes"]:.3f} | {d["precision"]:.4f} | {d["recall"]:.4f} | {d["false_positive"]:,} / {d["negative_samples"]:,} |')
    lines += ['', '**Estas não são métricas de uma política de bloqueio após poucos segundos.** '
        'O voto por fluxo salvo nas avaliações agrega as janelas ao longo da conexão, mesmo com previsões individuais causais. '
        'Um bloqueador precisa de limiar, número de observações e avaliação de falsos positivos versus tempo até decidir.','',
        '## Validação e limites','',
        '- Cinco testes de causalidade/paridade passaram, incluindo emissão por temporizador durante silêncio da rede. A auditoria do PCAP reservado comparou todas as 38.541 janelas '
        'geradas de 1.174.294 pacotes às entradas preparadas. A auditoria não é benchmark de RAM/tempo: abre referências separadamente.',
        '- Fluxos usam IP/porta apenas para agrupamento. Endereços, portas e rótulos não entram nos modelos.',
        '- Há timeout ocioso de 3.600 s e contadores de sessão por chave até o fim de cada arquivo. '
        'Memória/tabelas de sessão ainda precisam de endurecimento para execução indefinida.',
        '- O parser é Python e suporta os mesmos enlaces/protocolos do extrator atual; fragmentos e tráfego não suportado são contabilizados. '
        'Reordenação TCP e accounting mantêm as limitações do contrato high-water.',
        '- Uma passagem por workload/caso; não são intervalos de confiança entre execuções independentes. '
        'CPU, GPU, temperatura, cache de arquivos e outras tarefas do notebook influenciam os resultados.',
        '- A seleção causal de 23 entradas é conservadora, não uma busca pelo melhor classificador online possível. '
        'Por exemplo, medidas parciais da abertura poderiam ser adicionadas com novo contrato/treino. '
        'A perda de pontuação não estabelece o limite de um observador adaptado.',
        '- Este ensaio não captura tráfego de terceiros nem demonstra custo monetário ou implantação em escala de ISP.','',
        'Reprodução: `experiments/online-resources-20261125/README.md`. '
        'Artefatos: `artifacts/benchmarks/online-resources-20261125/`. '
        'Baseline de inferência offline: `docs/results-inference-resources-2026-11-25.md`.']
    output=ROOT/'docs/results-online-resources-2026-11-25.md'
    with output.open('x') as f:f.write('\n'.join(lines)+'\n')
    print(output)


if __name__=='__main__':main()
