"""Build the cache-only BGE v2 results notebook."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf


HERE = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()


def md(value: str) -> None:
    nb.cells.append(nbf.v4.new_markdown_cell(value.strip()))


def code(value: str) -> None:
    nb.cells.append(nbf.v4.new_code_cell(value.strip()))


md("""
# BGE v2 — resultados do dataset ampliado

Este notebook lê **somente artefatos em cache** do namespace `bge_new_dataset/v1`.
Ele reúne a preparação dos dados, a escolha do transformer, os três finalistas,
a ablação de fontes, heads/atenção, explicabilidade canônica, saturação, janelas
do piloto e o andamento da comparação contextual completa. Não treina, codifica
nem submete jobs. Tabelas parciais são identificadas como tal; arquivos ausentes
não são tratados como resultados negativos.

**Leitura:** execute as células em ordem. No headnode, use o ambiente com
`pandas`, `pyarrow`, `matplotlib` e `IPython`. No Windows, o notebook usa o
snapshot de `deliverables` quando a raiz completa não está presente. Defina
`HORUS_BGE_V2_ROOT` para apontar para outro namespace do mesmo dataset.
""")

code(r"""
import hashlib, json, os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import pyarrow.parquet as pq
from IPython.display import display, Markdown

pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', 70)

def find_repo():
    for base in (Path.cwd(), *Path.cwd().parents):
        if (base / 'backend' / 'notebooks').is_dir():
            return base
    return Path.home() / 'HorusEmbbedingPlusML'

REPO = find_repo()
full = REPO / 'backend/experiment_results/bge_new_dataset/v1'
snapshot = REPO / 'deliverables/bge_v2_cache_snapshot_2026-12-08'
override = os.environ.get('HORUS_BGE_V2_ROOT')
RUN_ROOT = Path(override).expanduser().resolve() if override else (full if full.exists() else snapshot)
if not RUN_ROOT.exists():
    RUN_ROOT = Path.home() / 'HorusEmbbedingPlusML/backend/experiment_results/bge_new_dataset/v1'
RESULTS = RUN_ROOT / 'results'
PILOT = RESULTS / 'bge_v2/window_pilot/v1'
pilot_snapshot = REPO / 'deliverables/bge_window_pilot_snapshot_2026-12-08/aggregates'
PILOT_AGG = PILOT / 'aggregates' if (PILOT / 'aggregates').exists() else pilot_snapshot
IS_SNAPSHOT = RUN_ROOT == snapshot

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}

def read_csv(path):
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

def read_parquet(path, columns=None, filters=None):
    return pd.read_parquet(path, columns=columns, filters=filters) if path.is_file() else pd.DataFrame()

def show(name, frame, rows=30):
    display(Markdown(f'**{name}** — {len(frame):,} linhas; {len(frame.columns)} colunas'))
    if frame.empty:
        print('Artefato ausente ou vazio nesta raiz.')
    else:
        display(frame.head(rows))

print('Raiz:', RUN_ROOT)
print('Modo:', 'snapshot local' if IS_SNAPSHOT else 'namespace completo')
print('Agregados do piloto:', PILOT_AGG)
""")

md("""
## 1. Inventário e cobertura

O estado do piloto é lido do `progress.json`. A comparação contextual completa
mostra shards concluídos quando o namespace inteiro está disponível. No snapshot
local, essa etapa aparece como **não espelhada**, sem inferir seu estado atual.
""")
code(r"""
SEARCH = RESULTS / 'transformer/search/bge'
FINALISTS = RESULTS / 'transformer/finalists/bge'
ABLATION = RESULTS / 'bge_v2/source_ablation/v1'
HEADS = RESULTS / 'transformer/studies/explainability'
HIER = RESULTS / 'transformer/studies/hierarchical_explainability'
CONTEXT = HIER / 'context_blocks'
pilot_progress = read_json(PILOT_AGG / 'progress.json')
hier_manifest = read_json(HIER / 'manifest.json')
ablation_complete = read_json(ABLATION / 'aggregates/complete.json')
context_shards = sum(1 for _ in (CONTEXT / 'explanations').rglob('complete.json')) if not IS_SNAPSHOT else None
inventory = pd.DataFrame([
    ['Dados e split', (RUN_ROOT/'dataset_manifest.json').is_file(), '41.913 treino + 5.257 externos; 70/10/20 interno'],
    ['Busca BGE', (SEARCH/'summary.json').is_file(), 'arquitetura, capacidade, otimizador'],
    ['Finalistas BGE', (FINALISTS/'summary.json').is_file(), 'seeds 42/52/62, teste interno e externo'],
    ['Ablação de fontes', ablation_complete.get('status') == 'complete', f"{ablation_complete.get('completed_tasks', '?')}/96 tarefas"],
    ['Heads e atenção', (HEADS/'manifest.json').is_file(), 'ablação, estabilidade, oclusão de turnos'],
    ['Hierárquico canônico', bool(hier_manifest.get('complete')), 'mensagens, spans, fidelidade, saturação'],
    ['Piloto de janelas: macro', pilot_progress.get('macro_completed') == pilot_progress.get('macro_total') == 64,
     f"{pilot_progress.get('macro_completed', '?')}/{pilot_progress.get('macro_total', '?')} shards"],
    ['Piloto de janelas: palavras', pilot_progress.get('micro_completed') == pilot_progress.get('micro_total') == 16,
     f"{pilot_progress.get('micro_completed', '?')}/{pilot_progress.get('micro_total', '?')} no último agregado"],
    ['Contextual completo', context_shards == 896 if context_shards is not None else None,
     f'{context_shards}/896 shards' if context_shards is not None else 'não espelhado no snapshot local'],
], columns=['estudo', 'completo_no_cache', 'cobertura'])
display(inventory)
if context_shards is not None:
    shard_rows = []
    for marker in (CONTEXT/'explanations').glob('*/*/*/shard-*/complete.json'):
        rep, mode, split = marker.relative_to(CONTEXT/'explanations').parts[:3]
        shard_rows.append({'representation': rep, 'model_mode': mode, 'split': split})
    context_progress = (pd.DataFrame(shard_rows).groupby(
        ['representation','model_mode','split']).size().rename('shards_completos')
        .reset_index()) if shard_rows else pd.DataFrame()
    show('Array contextual completo: shards por representação, modo e split', context_progress, 100)
    print('São 32 shards esperados por combinação. Combinações parciais não representam a população inteira.')
""")

md("""
## 2. Dataset e protocolo

Usamos embeddings BGE de 1.024 dimensões já presentes nos JSONs finais. O
`train.json` alimenta o split estratificado aleatório de seed 42; `validation.json`
é exclusivamente validação externa. A distribuição por fonte e classe é exibida
sem substituir metadados ausentes por inferências.
""")
code(r"""
data_manifest = read_json(RUN_ROOT/'dataset_manifest.json')
dataset_rows = []
source_rows = []
for split, item in data_manifest.items():
    dataset_rows.append({'split': split, 'registros': item.get('records'),
                         'mensagens': item.get('messages'), 'dimensão': item.get('dimension'),
                         'sha256_origem': item.get('source_sha256')})
    for source, n in item.get('counts', {}).get('dataset_origin', {}).items():
        source_rows.append({'split': split, 'fonte': source, 'n': n})
show('Dataset final', pd.DataFrame(dataset_rows))
source_distribution = pd.DataFrame(source_rows)
show('Fontes do dataset', source_distribution, 100)
split_manifest = read_json(RESULTS/'protocol/transformer_split_manifest.json')
split_counts = pd.DataFrame([{'partição': k, 'n': len(split_manifest.get(k, []))}
                             for k in ('train_ids', 'internal_validation_ids', 'test_ids')])
show('Split interno fixo', split_counts)
if not source_distribution.empty:
    source_distribution.pivot(index='fonte', columns='split', values='n').fillna(0).plot.bar(figsize=(11, 4))
    plt.title('Contagem observada por fonte'); plt.ylabel('Conversas'); plt.tight_layout(); plt.show()
""")

md("""
## 3. Busca da arquitetura e finalistas

Seleção por **F1 macro na validação interna**. Os finalistas repetem a mesma
configuração nas seeds 42, 52 e 62; as métricas externas não participam da escolha.
`TP/TN/FP/FN`, precisão, recall, F1 e PR-AUC estão na tabela por seed e split.
""")
code(r"""
search_summary = read_json(SEARCH/'summary.json')
candidate_rows = []
for stage in search_summary.get('stages', []):
    for candidate in stage.get('candidates', []):
        cfg = candidate.get('config', {})
        candidate_rows.append({'etapa': stage.get('name'), 'run_id': candidate.get('run_id'),
            'f1_val_interna': candidate.get('internal_val_f1_macro'),
            'pr_auc_val_interna': candidate.get('internal_val_pr_auc'),
            'recall_scam_val_interna': candidate.get('internal_val_recall_scam'),
            **{k: cfg.get(k) for k in ('num_heads','num_layers','hidden_dim','dropout','optimizer','lr','batch_size')}})
search_candidates = pd.DataFrame(candidate_rows)
show('Todas as candidatas da busca', search_candidates, 100)
winner = search_summary.get('winner', {})
show('Configuração vencedora', pd.DataFrame([{**winner.get('config', {}),
    'f1_val_interna': winner.get('internal_val_f1_macro'), 'run_id': winner.get('run_id')}]))
finalist_summary = read_json(FINALISTS/'summary.json')
finalist_rows = []
for entry in finalist_summary.get('seeds', []):
    for split in ('test', 'validation'):
        if split in entry:
            finalist_rows.append({'seed': entry['seed'], 'split': 'teste_interno' if split == 'test' else 'validacao_externa',
                                  'run_id': entry.get('run_id'), **entry[split]})
finalist_metrics = pd.DataFrame(finalist_rows)
show('Finalistas: todas as métricas por seed e split', finalist_metrics, 100)
if not finalist_metrics.empty:
    finalist_metrics.pivot(index='seed', columns='split', values='f1_macro').plot.bar(figsize=(8, 4))
    plt.title('F1 macro dos finalistas'); plt.ylim(0, 1); plt.tight_layout(); plt.show()
""")

md("""
## 4. Ablação das fontes

Oito exclusões (sete fontes e TeleAntiFraud + Fraud-R1), três seeds e três
controles aleatórios equivalentes por classe. O estudo é **diagnóstico**: a
validação externa não decide o checkpoint da API. Valores indefinidos em recortes
de uma classe permanecem ausentes.
""")
code(r"""
abl_agg = ABLATION/'aggregates'
ablation_metrics = read_csv(abl_agg/'metrics.csv')
ablation_by_seed = read_csv(abl_agg/'comparison_by_seed.csv')
ablation_summary = read_csv(abl_agg/'comparison_summary.csv')
show('Ablação: métricas por tarefa, seed, split e fonte', ablation_metrics)
show('Ablação: diferenças pareadas por seed', ablation_by_seed)
show('Ablação: resumo versus finalista e controles', ablation_summary)
if not ablation_summary.empty:
    view = ablation_summary[(ablation_summary.split == 'validation') &
                            (ablation_summary.cohort_source == 'all')]
    if not view.empty and 'f1_macro_adjusted_gain_mean' in view:
        view = view.sort_values('f1_macro_adjusted_gain_mean')
        view.plot.barh(x='excluded_sources', y='f1_macro_adjusted_gain_mean', legend=False, figsize=(9, 5))
        plt.axvline(0, color='black', linewidth=1)
        plt.title('F1 macro externo: exclusão menos controle equivalente')
        plt.tight_layout(); plt.show()
""")

md("""
## 5. Heads, atenção e oclusão de turnos

Atenção descreve conexões; **ablação e oclusão** estimam impacto na decisão.
Cada tabela abaixo mantém seeds, splits, heads e sinais originais do cache.
""")
code(r"""
head_tables = {}
for name in ('head_summary','head_ablation','head_stability','head_class_comparison',
             'attention_occlusion_correlation','turn_occlusion','head_top_connections'):
    head_tables[name] = read_csv(HEADS/f'{name}.csv')
    show(name, head_tables[name], 20)
""")

md("""
## 6. Explicabilidade hierárquica canônica e saturação

Os agregados abrangem oclusão de mensagem, trechos de palavras, controles
aleatórios, *comprehensiveness*, *sufficiency*, estabilidade entre seeds,
`k95`, `k_joint`, redundância e curvas de saturação. O status é derivado do
manifesto; cada tabela é lida do namespace novo.
""")
code(r"""
hier_agg = HIER/'aggregates'
hier_csv = {}
for name in ('coverage','fidelity_curves','saturation_summary',
             'stability_summary','random_control_summary'):
    hier_csv[name] = read_csv(hier_agg/f'{name}.csv')
    show(name, hier_csv[name], 30)
hier_parquet = {}
for name in ('category_summary','metric_distributions','saturation_curves',
             'saturation_fraction_curves'):
    path = hier_agg/f'{name}.parquet'
    if path.exists():
        meta = pq.ParquetFile(path).metadata
        display(Markdown(f'**{name}** — {meta.num_rows:,} linhas; arquivo: `{path}`'))
        hier_parquet[name] = read_parquet(path)
        display(hier_parquet[name].head(20))
    else:
        hier_parquet[name] = pd.DataFrame()
""")

md("""
## 7. Piloto de janelas — validação externa completa

Quatro representações nos **mesmos IDs**: janelas cronológicas sobrepostas 4/8,
e blocos por interlocutor 4/8. Os blocos por interlocutor podem reunir falas
intercaladas. A amostra do teste interno tem 2.105 casos; a validação externa
inclui os 5.257 casos. O estudo de palavras é separado e usa apenas a seed 42.
""")
code(r"""
pilot_csv = {}
for name in ('observed_metadata','classification_metrics','source_class_metrics',
             'cohort_metrics','canonical_agreement','paired_comparison'):
    pilot_csv[name] = read_csv(PILOT_AGG/f'{name}.csv')
    show(name, pilot_csv[name], 30)
pilot_classification = pilot_csv['classification_metrics']
if not pilot_classification.empty:
    external = pilot_classification[(pilot_classification.split == 'validation') &
        (pilot_classification.dataset_origin == 'ALL')]
    metrics = ['support','support_ham','support_scam','f1_macro','f1_scam',
               'precision_scam','recall_scam','pr_auc','TN','FP','FN','TP']
    show('Validação externa — 5.257 por representação e seed',
         external[['representation','seed'] + metrics].sort_values(['representation','seed']), 100)
    external.pivot(index='representation', columns='seed', values='f1_macro').plot.bar(figsize=(10, 4))
    plt.title('Piloto: F1 macro externo por representação e seed')
    plt.ylim(0, 1); plt.tight_layout(); plt.show()
""")

md("""
## 8. Piloto — fidelidade, cobertura, estabilidade e recortes

As tabelas incluem `comprehensiveness`, `sufficiency`, Top-k, mensagens únicas,
redundância, controles e estabilidade (concordância, Jaccard Top-6, Spearman,
Kendall). Os recortes preservam suporte e TP/TN/FP/FN; `Unknown` aparece quando
está no metadado. Para examinar tudo, filtre os DataFrames abaixo por `split`,
`seed`, `representation`, `metric`, `ranking_policy` ou `dataset_origin`.
""")
code(r"""
pilot_summaries = {}
for name in ('metric_summary','category_summary','quantity_points','stability'):
    path = PILOT_AGG/f'{name}.parquet'
    pilot_summaries[name] = read_parquet(path)
    show(name, pilot_summaries[name], 25)
for name in ('predictions','unit_effects','fidelity','span_effects','random_controls'):
    path = PILOT_AGG/f'{name}.parquet'
    if path.exists():
        meta = pq.ParquetFile(path).metadata
        print(f'{name}: {meta.num_rows:,} linhas; {path.stat().st_size/1024**2:.1f} MiB; {path}')
    else:
        print(f'{name}: ainda ausente')
""")

md("""
## 9. Consulta por conversa e comparação completa

Informe um ID do cache para ver as quatro representações e três seeds na mesma
conversa. A leitura por ID usa filtro Parquet; o arquivo inteiro de predições
não é carregado. A comparação pareada com o array contextual completo só é
mostrada quando seus artefatos existirem.
""")
code(r"""
pred_path = PILOT_AGG/'predictions.parquet'
def conversation(sample_id):
    if not pred_path.exists():
        print('Predições não disponíveis'); return pd.DataFrame()
    rows = read_parquet(pred_path, filters=[('sample_id', '==', str(sample_id))])
    columns = [c for c in ('sample_id','split','dataset_origin','label','representation',
               'seed','predicted_label','baseline_probability_scam','prediction_category',
               'category','subcategory','scenario') if c in rows]
    show(f'Conversa {sample_id}', rows[columns].sort_values(['representation','seed']) if not rows.empty else rows, 100)
    return rows

sample_id = None  # Exemplo: 'KorCCVi:0'; substitua pelo ID desejado e execute.
if sample_id:
    conversation(sample_id)

full_comparison = PILOT/'full_comparison'
if full_comparison.exists():
    for name in ('paired_equality','population_metrics','weighted_comparison','retrained_separate'):
        show(name, read_parquet(full_comparison/f'{name}.parquet'), 30)
else:
    print('Comparação pareada com o array contextual completo: ainda indisponível nesta raiz.')
""")

md("""
## 10. Transferência do modelo v1 para a validação nova

Os três finalistas BGE treinados **antes da ampliação** são avaliados congelados
nos mesmos 5.257 IDs externos usados pelos finalistas atuais. Esta seção só
aparece quando as três tarefas e o agregado validado por checksums existirem.
Mostra classificação geral, por fonte e por metadado, além de casos em que um
modelo acertou e o outro errou. O limiar permanece 0,5, sem calibração na
validação externa.
""")
code(r"""
TRANSFER = RESULTS/'bge_v2/v1_transfer/v1'
transfer_manifest = read_json(TRANSFER/'manifest.json')
transfer_complete = read_json(TRANSFER/'aggregates/complete.json')
transfer_tasks = {seed: (TRANSFER/'tasks'/f'seed-{seed}'/'complete.json').is_file()
                  for seed in (42, 52, 62)}
print('Manifesto:', 'disponível' if transfer_manifest else 'ausente')
print('Seeds concluídas:', transfer_tasks)
print('Agregado:', transfer_complete.get('status', 'indisponível'))
if transfer_complete.get('status') == 'complete':
    if not all(transfer_tasks.values()) or transfer_complete.get('validation_count_per_seed') != 5257:
        raise ValueError('Cobertura incompleta no estudo de transferência')
    for name, digest in transfer_complete.get('checksums', {}).items():
        path = TRANSFER/'aggregates'/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Checksum inválido no estudo de transferência: {name}')
    transfer_metrics = read_csv(TRANSFER/'aggregates/metrics.csv')
    transfer_paired = read_csv(TRANSFER/'aggregates/paired_comparison.csv')
    show('Modelo v1 versus novo: métricas por seed e recorte', transfer_metrics, 50)
    show('Modelo v1 versus novo: diferenças pareadas', transfer_paired, 50)
    overall = transfer_metrics[(transfer_metrics.cohort_field == 'ALL') &
                               (transfer_metrics.cohort_value == 'ALL')]
    show('Validação externa completa: comparação direta', overall, 20)
    if not overall.empty:
        overall.pivot(index='seed', columns='model_version', values='f1_macro').plot.bar(figsize=(8, 4))
        plt.title('Modelo v1 congelado versus finalista novo — mesmos 5.257 IDs')
        plt.ylim(0, 1); plt.tight_layout(); plt.show()
else:
    print('Estudo ainda sem agregado completo; nenhum resultado parcial é tratado como conclusão.')
""")

md("""
## 11. Referência dos artefatos e interpretação

| Estudo | Unidade / população | Métricas principais |
|---|---|---|
| Busca e finalistas | conversa; interno e externo | F1 macro/Scam, precisão, recall, PR-AUC, ROC-AUC, confusão |
| Ablação de fontes | conversa; 8 exclusões e controles | as mesmas métricas, diferenças pareadas e por fonte |
| Heads | head/turno | queda de F1/recall/precisão, variação de FP/FN, correlação atenção–oclusão |
| Hierárquico canônico | mensagem e trechos | efeito de oclusão, Top-k, fidelidade, controles, estabilidade, `k95`, `k_joint`, redundância |
| Piloto contextual | bloco/janela e conversa | classificação, concordância canônica, efeito por bloco, fidelidade, estabilidade, recortes |
| Piloto micro | palavras/1–2 gramas; seed 42 | efeitos de trechos e controles aleatórios; **amostral** |
| Array contextual completo | 7 representações × 2 modos × 2 splits | comparação congelado/retreinado quando os agregados estiverem completos |
| Transferência v1 → dataset novo | conversa; três checkpoints antigos congelados | F1, precisão, recall, PR-AUC, confusão e diferenças pareadas por ID, fonte e metadado |

Uma representação pode mudar a predição sem que o checkpoint tenha mudado.
Compare a mesma seed e o mesmo ID. Os resultados externos são diagnósticos;
o checkpoint operacional da API não é alterado por este notebook.
""")

nb.metadata = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python'},
}
target = HERE / 'bge_v2.ipynb'
nbf.write(nb, target)
print(target)
