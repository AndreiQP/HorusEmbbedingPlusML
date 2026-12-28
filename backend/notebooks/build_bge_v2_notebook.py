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
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyarrow.parquet as pq
import seaborn as sns
from IPython.display import display, Markdown

pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', 70)
sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams['figure.dpi'] = 90
REP_ORDER = ['chronological_window_4','speaker_block_4',
             'chronological_window_8','speaker_block_8']
REP_LABEL = {'chronological_window_4':'Deslizante 4',
             'speaker_block_4':'Interlocutor 4',
             'chronological_window_8':'Deslizante 8',
             'speaker_block_8':'Interlocutor 8'}
REP_COLOR = {'chronological_window_4':'#2563eb','speaker_block_4':'#f97316',
             'chronological_window_8':'#1e40af','speaker_block_8':'#c2410c'}
SPLIT_LABEL = {'test_internal':'Teste interno (amostra)','validation':'Validação externa (completa)'}

def finish(fig):
    fig.tight_layout()
    plt.show()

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
## 11. Painel visual — modelos, fontes e heads

Cada gráfico usa apenas as linhas disponíveis no cache novo. Barras de erro da
ablação são o desvio entre as três seeds, não um intervalo de confiança da
população. Recortes com uma classe só ficam fora dos gráficos de F1 macro.
""")
code(r"""
if not finalist_metrics.empty:
    view = finalist_metrics.copy()
    view['split_label'] = view.split.map({'teste_interno':'Teste interno',
                                          'validacao_externa':'Validação externa'})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (metric, title) in zip(axes.flat, [('f1_macro','F1 macro'),('pr_auc','PR-AUC'),
                                                ('precision_scam','Precisão Scam'),
                                                ('recall_scam','Recall Scam')]):
        sns.barplot(data=view, x='seed', y=metric, hue='split_label', ax=ax,
                    palette={'Teste interno':'#93c5fd','Validação externa':'#1d4ed8'})
        ax.set(title=title, xlabel='Seed', ylabel='Valor', ylim=(0, 1))
    fig.suptitle('Finalistas BGE: generalização para a validação externa', y=1.02)
    finish(fig)

if not ablation_summary.empty:
    view = ablation_summary[(ablation_summary.split == 'validation') &
                            (ablation_summary.cohort_source == 'all')].copy()
    if not view.empty:
        view = view.sort_values('f1_macro_adjusted_gain_mean')
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        axes[0].barh(view.excluded_sources, view.f1_macro_adjusted_gain_mean,
                     xerr=view.f1_macro_adjusted_gain_std.fillna(0), color='#2563eb')
        axes[0].axvline(0, color='black', linewidth=1)
        axes[0].set(xlabel='Δ F1 macro: exclusão − controle',
                    title='Efeito da fonte além do tamanho retirado')
        for _, row in view.iterrows():
            axes[1].plot([row.f1_macro_control_mean_mean, row.f1_macro_ablation_mean],
                         [row.excluded_sources]*2, color='#94a3b8', linewidth=2)
        axes[1].scatter(view.f1_macro_control_mean_mean, view.excluded_sources,
                        label='Controle equivalente', color='#64748b', s=55)
        axes[1].scatter(view.f1_macro_ablation_mean, view.excluded_sources,
                        label='Fonte removida', color='#f97316', s=55)
        axes[1].set(xlabel='F1 macro externo (média das seeds)', title='Exclusão versus controle')
        axes[1].legend(loc='lower right')
        finish(fig)

head_ablation = head_tables.get('head_ablation', pd.DataFrame())
head_correlation = head_tables.get('attention_occlusion_correlation', pd.DataFrame())
if not head_ablation.empty:
    view = head_ablation[head_ablation.split.eq('validation')].copy()
    if not view.empty:
        view['head_id'] = 'L'+view.layer.astype(str)+'·H'+view['head'].astype(str)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.barplot(data=view, x='head_id', y='f1_macro_drop', hue='seed', ax=axes[0])
        axes[0].axhline(0, color='black', linewidth=1)
        axes[0].set(title='Queda de F1 macro ao ablar o head', xlabel='Head', ylabel='Δ F1 macro')
        if not head_correlation.empty:
            corr = head_correlation[head_correlation.split.eq('validation')].copy()
            corr['head_id'] = 'L'+corr.layer.astype(str)+'·H'+corr['head'].astype(str)
            mean_corr = corr.groupby('head_id').attention_occlusion_correlation.mean()
            sns.barplot(x=mean_corr.index, y=mean_corr.values, color='#0f766e', ax=axes[1])
            axes[1].axhline(0, color='black', linewidth=1)
            axes[1].set(title='Atenção × impacto da oclusão', xlabel='Head', ylabel='Correlação média')
        else:
            axes[1].axis('off')
        for ax in axes: ax.tick_params(axis='x', rotation=30)
        finish(fig)
""")

md("""
## 12. Painel visual — explicabilidade canônica

Estas curvas repetem as leituras do estudo original: queda da confiança ao
remover evidências, distância da predição ao manter somente evidências,
quantidade necessária para 95% da saturação e especificidade frente a controles.
""")
code(r"""
canonical_fidelity = hier_csv.get('fidelity_curves', pd.DataFrame())
if not canonical_fidelity.empty:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, title in [(axes[0],'comprehensiveness','Comprehensiveness'),
                              (axes[1],'sufficiency_distance','Sufficiency distance')]:
        view = canonical_fidelity[(canonical_fidelity.metric == metric) &
                                  (canonical_fidelity.aggregation == 'population') &
                                  canonical_fidelity.top_k.le(10)]
        for split, group in view.groupby('split'):
            group = group.sort_values('top_k')
            ax.plot(group.top_k, group['mean'], marker='o', label=SPLIT_LABEL.get(split, split))
            ax.fill_between(group.top_k, group.ci95_low, group.ci95_high, alpha=.12)
        ax.set(xlabel='Top-k mensagens', ylabel='Média', title=title)
        ax.legend(fontsize=8)
    finish(fig)

canonical_points = read_parquet(hier_agg/'saturation_points.parquet')
canonical_random = hier_csv.get('random_control_summary', pd.DataFrame())
if not canonical_points.empty:
    reached = canonical_points[canonical_points.status.eq('reached')]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=reached, x='split', y='k95', showfliers=False, ax=axes[0],
                order=['test_internal','validation'], color='#60a5fa')
    axes[0].set(title='Mensagens até 95% da saturação (k95)', xlabel='Split', ylabel='k95')
    sns.boxplot(data=reached, x='split', y='k95_fraction_total', showfliers=False,
                ax=axes[1], order=['test_internal','validation'], color='#fb923c')
    axes[1].set(title='Fração da conversa até k95', xlabel='Split', ylabel='Fração')
    finish(fig)
if not canonical_random.empty:
    view = canonical_random[(canonical_random.aggregation == 'population') &
                            canonical_random.metric.isin(['selected_abs_delta_logit','control_mean'])]
    if not view.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=view, x='split', y='mean', hue='metric', ax=ax)
        ax.set(title='Trechos selecionados versus controles aleatórios',
               xlabel='Split', ylabel='Impacto absoluto médio no logit')
        finish(fig)
""")

md("""
## 13. Painel visual — desempenho e erros do piloto

O controle **Canônico (mensagens)** é o finalista treinado e avaliado com
mensagens individuais. Todas as barras deste painel usam os **mesmos 5.257 IDs
externos**, o mesmo limiar de 0,5 e as seeds 42/52/62. O piloto usa os
checkpoints canônicos congelados com blocos recodificados; o controle usa as
mensagens originais. As diferenças abaixo são `representação − canônico` na
mesma seed. O teste interno do piloto é uma amostra de 2.105 IDs e não entra
nesta comparação com os 8.383 IDs do teste interno canônico.

Barras de classe por fonte mostram suporte observado, não cotas impostas ao
sorteio. Os mapas por fonte incluem o controle quando o agregado validado do
estudo de transferência estiver disponível.
""")
code(r"""
if not pilot_classification.empty:
    window_scores = pilot_classification[(pilot_classification.dataset_origin.eq('ALL')) &
                                         (pilot_classification.split.eq('validation'))].copy()
    canonical_scores = finalist_metrics[finalist_metrics.split.eq('validacao_externa')].copy()
    score_order = list(REP_ORDER)
    score_labels = dict(REP_LABEL)
    if not canonical_scores.empty:
        if (set(canonical_scores.seed) != set(window_scores.seed) or
            not ((canonical_scores[['TN','FP','FN','TP']].sum(axis=1) == 5257).all()) or
            not window_scores.support.eq(5257).all()):
            raise ValueError('Controle canônico e piloto não cobrem as mesmas seeds e 5.257 IDs externos')
        transfer_predictions_path = TRANSFER/'aggregates/predictions.parquet'
        pilot_predictions_path = PILOT_AGG/'predictions.parquet'
        if transfer_predictions_path.exists() and pilot_predictions_path.exists():
            control_ids = set(read_parquet(transfer_predictions_path, columns=['id'],
                filters=[('seed','==',42)]).id.astype(str))
            pilot_ids = set(read_parquet(pilot_predictions_path, columns=['sample_id'],
                filters=[('split','==','validation'),('representation','==','speaker_block_4'),
                         ('seed','==',42)]).sample_id.astype(str))
            if len(control_ids) != 5257 or control_ids != pilot_ids:
                raise ValueError('IDs externos do controle e do piloto estão desalinhados')
        canonical_scores['representation'] = 'canonical_message'
        canonical_scores['split'] = 'validation'
        canonical_scores['support'] = 5257
        score_order = ['canonical_message', *REP_ORDER]
        score_labels['canonical_message'] = 'Canônico (mensagens)'
        scores = pd.concat([canonical_scores, window_scores], ignore_index=True)
    else:
        scores = window_scores
        print('Controle canônico ausente: gráficos de diferença indisponíveis nesta raiz.')
    scores['representation_label'] = scores.representation.map(score_labels)
    seed_palette = {42:'#93c5fd',52:'#3b82f6',62:'#1e3a8a'}
    fig, axes = plt.subplots(2, 2, figsize=(17, 9))
    for ax, (metric, title) in zip(axes.flat, [('f1_macro','F1 macro'),('pr_auc','PR-AUC'),
                                                ('precision_scam','Precisão Scam'),
                                                ('recall_scam','Recall Scam')]):
        sns.barplot(data=scores, x='representation_label', y=metric, hue='seed', ax=ax,
                    order=[score_labels[r] for r in score_order], palette=seed_palette)
        ax.set(title=title, xlabel='', ylabel='Valor', ylim=(0, 1))
        ax.tick_params(axis='x', rotation=25)
    fig.suptitle('Controle canônico e piloto congelado — validação externa completa', y=1.02)
    finish(fig)

    if 'canonical_message' in score_order:
        baseline = scores[scores.representation.eq('canonical_message')][
            ['seed','f1_macro','pr_auc','precision_scam','recall_scam','FP','FN']]
        deltas = window_scores.merge(baseline, on='seed', suffixes=('', '_canonical'), validate='many_to_one')
        for metric in ('f1_macro','pr_auc','precision_scam','recall_scam','FP','FN'):
            deltas[f'delta_{metric}'] = deltas[metric] - deltas[f'{metric}_canonical']
        deltas['representation_label'] = deltas.representation.map(score_labels)
        show('Mudança frente ao canônico, por representação e seed',
             deltas[['representation_label','seed','delta_f1_macro','delta_pr_auc',
                     'delta_precision_scam','delta_recall_scam','delta_FP','delta_FN']]
             .sort_values(['representation_label','seed']), 100)
        fig, axes = plt.subplots(2, 2, figsize=(16, 9))
        for ax, (metric, title) in zip(axes.flat, [('f1_macro','Δ F1 macro'),
                                                    ('pr_auc','Δ PR-AUC'),
                                                    ('precision_scam','Δ precisão Scam'),
                                                    ('recall_scam','Δ recall Scam')]):
            sns.barplot(data=deltas, x='representation_label', y=f'delta_{metric}',
                        hue='seed', ax=ax, order=[score_labels[r] for r in REP_ORDER],
                        palette=seed_palette)
            ax.axhline(0, color='black', linewidth=1)
            ax.set(title=title, xlabel='', ylabel='Representação − canônico')
            ax.tick_params(axis='x', rotation=20)
        fig.suptitle('Mudança de desempenho frente às mensagens individuais — mesmos IDs e seeds', y=1.02)
        finish(fig)

        fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
        for ax, metric, title in [(axes[0],'FP','Δ falsos positivos'),
                                  (axes[1],'FN','Δ falsos negativos')]:
            sns.barplot(data=deltas, x='representation_label', y=f'delta_{metric}',
                        hue='seed', ax=ax, order=[score_labels[r] for r in REP_ORDER],
                        palette=seed_palette)
            ax.axhline(0, color='black', linewidth=1)
            ax.set(title=title, xlabel='', ylabel='Representação − canônico (conversas)')
            ax.tick_params(axis='x', rotation=20)
        finish(fig)

    view = scores[(scores.split == 'validation') & (scores.seed == 42)]
    if not view.empty:
        confusion = view.set_index('representation').reindex(score_order)[['TN','FP','FN','TP']]
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        confusion.rename(index=score_labels).plot.bar(stacked=True, ax=axes[0],
            color=['#16a34a','#ef4444','#f59e0b','#2563eb'])
        axes[0].set(title='Matriz de decisão por representação — seed 42',
                    xlabel='', ylabel='Conversas')
        axes[0].tick_params(axis='x', rotation=25)
        composition = pilot_csv['source_class_metrics']
        composition = composition[(composition.split == 'validation') &
                                  (composition.representation == 'speaker_block_4') &
                                  (composition.seed == 42)]
        if not composition.empty:
            support = composition.pivot(index='dataset_origin', columns='label', values='support').fillna(0)
            support.rename(columns={0:'Ham',1:'Scam'}).plot.barh(stacked=True, ax=axes[1],
                                                        color=['#16a34a','#ef4444'])
            axes[1].set(title='Composição real da validação por fonte',
                        xlabel='Conversas', ylabel='Fonte')
        else:
            axes[1].axis('off')
        finish(fig)

    classes = pilot_csv['source_class_metrics']
    classes = classes[(classes.split == 'validation') & (classes.seed == 42)].copy()
    transfer_sources = (transfer_metrics[(transfer_metrics.seed.eq(42)) &
        (transfer_metrics.model_version.eq('new_finalist')) &
        (transfer_metrics.cohort_field.eq('dataset_origin'))]
        if 'transfer_metrics' in globals() else pd.DataFrame())
    if not transfer_sources.empty:
        canonical_classes = []
        for row in transfer_sources.itertuples(index=False):
            if row.ham:
                canonical_classes.append({'dataset_origin':row.cohort_value,
                    'representation':'canonical_message','label':0,
                    'support':row.ham,'class_recall':row.TN / row.ham})
            if row.scam:
                canonical_classes.append({'dataset_origin':row.cohort_value,
                    'representation':'canonical_message','label':1,
                    'support':row.scam,'class_recall':row.recall_scam})
        classes = pd.concat([classes, pd.DataFrame(canonical_classes)], ignore_index=True)
    if not classes.empty:
        fig, axes = plt.subplots(1, 2, figsize=(17, 5), sharey=True)
        for ax, label, title in [(axes[0],0,'Recall Ham (especificidade)'),
                                 (axes[1],1,'Recall Scam (sensibilidade)')]:
            part = classes[classes.label.eq(label)].copy()
            pivot = part.pivot(index='dataset_origin', columns='representation', values='class_recall')
            pivot = pivot.reindex(columns=score_order).rename(columns=score_labels)
            sns.heatmap(pivot, annot=True, fmt='.2f', vmin=0, vmax=1, cmap='YlGnBu', ax=ax,
                        cbar=ax is axes[1])
            ax.set(title=f'{title} — seed 42', xlabel='Representação', ylabel='Fonte')
            ax.tick_params(axis='x', rotation=25)
        finish(fig)
        if 'canonical_message' in classes.representation.unique():
            fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
            for ax, label, title in [(axes[0],0,'Δ recall Ham'),(axes[1],1,'Δ recall Scam')]:
                pivot = classes[classes.label.eq(label)].pivot(
                    index='dataset_origin', columns='representation', values='class_recall')
                baseline_by_source = pivot['canonical_message']
                change = pivot.reindex(columns=REP_ORDER).sub(baseline_by_source, axis=0)
                change = change.rename(columns=score_labels)
                sns.heatmap(change, annot=True, fmt='+.2f', center=0, vmin=-1, vmax=1,
                            cmap='RdBu', ax=ax, cbar=ax is axes[1])
                ax.set(title=f'{title} frente ao canônico — seed 42',
                       xlabel='Representação', ylabel='Fonte')
                ax.tick_params(axis='x', rotation=25)
            finish(fig)
""")

md("""
## 14. Painel visual — fidelidade, evidência e estabilidade do piloto

Mesmas famílias gráficas de `bge_explainability`: concordância com o canônico,
curvas Top-k, distribuições de fidelidade por TP/TN/FP/FN, `k95`/`k_joint`,
redundância e estabilidade entre seeds. Para manter o notebook responsivo, as
curvas mostram Top-1 a Top-10 e as caixas usam uma seed/Top-k indicados; nenhum
ID da população externa é amostrado para esses gráficos.
""")
code(r"""
agreement = pilot_csv['canonical_agreement']
if not agreement.empty:
    view = agreement[agreement.seed.eq(42)].copy()
    view['representation_label'] = view.representation.map(REP_LABEL)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, metric, title in [(axes[0],'prediction_agreement','Concordância da classe'),
                              (axes[1],'mean_abs_logit_shift','Deslocamento absoluto do logit')]:
        sns.barplot(data=view, x='representation_label', y=metric, hue='split', ax=ax,
                    order=[REP_LABEL[r] for r in REP_ORDER], palette='Set2')
        ax.set(title=f'{title} versus canônico — seed 42', xlabel='', ylabel='Média')
        ax.tick_params(axis='x', rotation=20)
    axes[0].set_ylim(0, 1)
    finish(fig)

summary = pilot_summaries['metric_summary']
if not summary.empty:
    view = summary[(summary.split == 'validation') & (summary.seed == 42) &
                   (summary.model_mode == 'frozen_probe') &
                   (summary.ranking_policy == 'decision_supporting') &
                   (summary.population == 'all_available') & summary.top_k.le(10)]
    specs = [('comprehensiveness_logit_aligned','Comprehensiveness', 'Queda alinhada do logit'),
             ('sufficiency_distance_logit','Sufficiency distance','Distância do logit'),
             ('coverage_fraction','Cobertura por mensagens únicas','Fração da conversa'),
             ('redundancy_gap_logit','Redundancy gap','Logit')]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, (metric, title, ylabel) in zip(axes.flat, specs):
        for rep in REP_ORDER:
            group = view[(view.metric == metric) & (view.representation == rep)].sort_values('top_k')
            if group.empty: continue
            ax.plot(group.top_k, group['mean'], marker='o', markersize=3,
                    label=REP_LABEL[rep], color=REP_COLOR[rep])
            ax.fill_between(group.top_k, group.ci95_low, group.ci95_high,
                            color=REP_COLOR[rep], alpha=.10)
        ax.set(title=title, xlabel='Top-k blocos', ylabel=ylabel)
        ax.legend(fontsize=8)
    fig.suptitle('Fidelidade na validação externa completa — seed 42', y=1.02)
    finish(fig)

fidelity_path = PILOT_AGG/'fidelity.parquet'
if fidelity_path.exists():
    fidelity_box = read_parquet(fidelity_path,
        columns=['split','representation','prediction_category','comprehensiveness_logit_aligned',
                 'sufficiency_distance_logit'],
        filters=[('split','==','validation'),('seed','==',42),('model_mode','==','frozen_probe'),
                 ('ranking_policy','==','decision_supporting'),('top_k','==',6)])
    if not fidelity_box.empty:
        fidelity_box['representation_label'] = fidelity_box.representation.map(REP_LABEL)
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        for ax, metric, title in [(axes[0],'comprehensiveness_logit_aligned','Comprehensiveness'),
                                  (axes[1],'sufficiency_distance_logit','Sufficiency distance')]:
            sns.boxplot(data=fidelity_box, x='representation_label', y=metric,
                        hue='prediction_category', showfliers=False, ax=ax,
                        order=[REP_LABEL[r] for r in REP_ORDER], hue_order=['TP','TN','FP','FN'])
            ax.set(title=f'{title} por TP/TN/FP/FN — Top-6', xlabel='', ylabel='Logit')
            ax.tick_params(axis='x', rotation=20)
        finish(fig)
""")

code(r"""
points = pilot_summaries['quantity_points']
if not points.empty:
    reached = points[(points.status == 'reached') & (points.seed == 42) &
                     (points.model_mode == 'frozen_probe') &
                     (points.ranking_policy == 'decision_supporting')].copy()
    reached['representation_label'] = reached.representation.map(REP_LABEL)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for col, point_type in enumerate(('k95','k_joint')):
        part = reached[reached.point_type.eq(point_type)]
        for row, metric, title in [(0,'unique_messages','Mensagens originais únicas'),
                                   (1,'fraction','Fração da conversa')]:
            sns.boxplot(data=part, x='representation_label', y=metric, hue='split',
                        showfliers=False, ax=axes[row, col],
                        order=[REP_LABEL[r] for r in REP_ORDER])
            axes[row, col].set(title=f'{point_type}: {title}', xlabel='', ylabel=title)
            axes[row, col].tick_params(axis='x', rotation=20)
    finish(fig)

stability = pilot_summaries['stability']
if not stability.empty:
    view = stability[(stability.split == 'validation') &
                     (stability.model_mode == 'frozen_probe')].copy()
    view['representation_label'] = view.representation.map(REP_LABEL)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, (metric, title) in zip(axes.flat,
        [('prediction_agreement','Concordância da classe'),
         ('top_k_jaccard','Jaccard Top-6'),
         ('rank_spearman','Spearman do ranking'),
         ('rank_kendall','Kendall do ranking')]):
        sns.boxplot(data=view, x='representation_label', y=metric,
                    hue='compared_seed', showfliers=False, ax=ax,
                    order=[REP_LABEL[r] for r in REP_ORDER])
        ax.set(title=title, xlabel='', ylabel='Valor')
        ax.tick_params(axis='x', rotation=20)
    fig.suptitle('Estabilidade entre seeds — validação externa completa', y=1.02)
    finish(fig)

paired_pilot = pilot_csv['paired_comparison']
if not paired_pilot.empty:
    view = paired_pilot.copy()
    view['comparison'] = view.window_size.astype(str)+' mensagens · seed '+view.seed.astype(str)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, metric, title in [(axes[0],'prediction_disagreement','Discordância entre técnicas'),
                              (axes[1],'accuracy_delta_speaker_minus_sliding',
                               'Δ acurácia: interlocutor − deslizante')]:
        sns.barplot(data=view, x='comparison', y=metric, hue='split', ax=ax)
        ax.set(title=title, xlabel='', ylabel='Fração')
        ax.tick_params(axis='x', rotation=40)
        if metric.startswith('accuracy_delta'): ax.axhline(0, color='black', linewidth=1)
    finish(fig)

controls = read_parquet(PILOT_AGG/'random_controls.parquet')
if not controls.empty:
    controls['selected_minus_random'] = (controls.selected_abs_delta_logit -
                                          controls.control_abs_delta_logit)
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(data=controls, x='representation', y='selected_minus_random',
                hue='split', showfliers=False, ax=ax)
    ax.axhline(0, color='black', linewidth=1)
    ax.set(title='Palavras diagnósticas: trecho selecionado − controle aleatório',
           xlabel='Representação', ylabel='Diferença de impacto absoluto')
    ax.tick_params(axis='x', rotation=20)
    finish(fig)
else:
    print('Gráfico de palavras do piloto indisponível até a agregação micro; o estudo canônico acima já tem controles.')
""")

md("""
## 15. Painel visual — modelo v1 versus modelo novo

Todas as barras comparam **a mesma seed e os mesmos 5.257 IDs**. O modelo v1
continua congelado e usa o limiar original 0,5. O gráfico por fonte distingue
Ham de Scam; grupos de uma classe só não recebem F1 macro artificial.
""")
code(r"""
if transfer_complete.get('status') == 'complete':
    overall = transfer_metrics[(transfer_metrics.cohort_field == 'ALL') &
                               (transfer_metrics.cohort_value == 'ALL')].copy()
    overall['model_label'] = overall.model_version.map({'v1_frozen':'Modelo v1',
                                                         'new_finalist':'Modelo novo'})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, metric, title in zip(axes.flat,
        ['f1_macro','pr_auc','precision_scam','recall_scam'],
        ['F1 macro','PR-AUC','Precisão Scam','Recall Scam']):
        sns.barplot(data=overall, x='seed', y=metric, hue='model_label', ax=ax,
                    palette={'Modelo v1':'#f97316','Modelo novo':'#2563eb'})
        ax.set(title=title, xlabel='Seed', ylabel='Valor', ylim=(0, 1))
    fig.suptitle('Transferência v1 → validação nova completa', y=1.02)
    finish(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, metric, title in [(axes[0],'FP','Ham classificados como Scam'),
                              (axes[1],'FN','Scam classificados como Ham')]:
        sns.barplot(data=overall, x='seed', y=metric, hue='model_label', ax=ax,
                    palette={'Modelo v1':'#f97316','Modelo novo':'#2563eb'})
        ax.set(title=title, xlabel='Seed', ylabel='Erros')
    fig.suptitle('Tipos de erro nos mesmos 5.257 casos', y=1.02)
    finish(fig)

    source = transfer_metrics[transfer_metrics.cohort_field.eq('dataset_origin')].copy()
    if not source.empty:
        source['recall_ham'] = source.TN / source.ham.replace(0, np.nan)
        source['recall_scam_observed'] = source.TP / source.scam.replace(0, np.nan)
        source['model_label'] = source.model_version.map({'v1_frozen':'Modelo v1',
                                                          'new_finalist':'Modelo novo'})
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
        for ax, metric, title in [(axes[0],'recall_ham','Recall Ham / especificidade'),
                                  (axes[1],'recall_scam_observed','Recall Scam')]:
            pivot = source.pivot_table(index='cohort_value', columns='model_label',
                                       values=metric, aggfunc='mean').reindex(
                                           columns=['Modelo v1','Modelo novo'])
            sns.heatmap(pivot, annot=True, fmt='.2f', vmin=0, vmax=1,
                        cmap='YlGnBu', ax=ax, cbar=ax is axes[1])
            ax.set(title=title, xlabel='', ylabel='Fonte')
        fig.suptitle('Acerto por fonte e classe — média das três seeds', y=1.02)
        finish(fig)

    length = transfer_metrics[transfer_metrics.cohort_field.eq('length_bucket')].copy()
    if not length.empty:
        order = ['1-4','5-8','9-16','17-32','33-100','>100']
        length['cohort_value'] = pd.Categorical(length.cohort_value,
                                                categories=order, ordered=True)
        mean = length.groupby(['cohort_value','model_version'], observed=True, as_index=False).agg(
            f1_macro=('f1_macro','mean'), pr_auc=('pr_auc','mean'), support=('n','first'))
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
        for ax, metric, title in [(axes[0],'f1_macro','F1 macro'),
                                  (axes[1],'pr_auc','PR-AUC')]:
            sns.lineplot(data=mean, x='cohort_value', y=metric,
                         hue='model_version', marker='o', ax=ax,
                         palette={'v1_frozen':'#f97316','new_finalist':'#2563eb'})
            ax.set(title=f'{title} por comprimento da conversa',
                   xlabel='Número de mensagens originais', ylabel=title, ylim=(0, 1))
            ax.tick_params(axis='x', rotation=20)
        fig.suptitle('Ambos os modelos usam somente as últimas 100 mensagens', y=1.02)
        finish(fig)

    paired_source = transfer_paired[transfer_paired.cohort_field.eq('dataset_origin')]
    if not paired_source.empty:
        wins = paired_source.groupby('cohort_value', as_index=False).agg(
            novo_corrigiu=('old_wrong_new_correct','mean'),
            v1_corrigiu=('old_correct_new_wrong','mean'))
        wins = wins.sort_values('novo_corrigiu')
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(wins.cohort_value, wins.novo_corrigiu, label='Novo acertou, v1 errou',
                color='#2563eb')
        ax.barh(wins.cohort_value, -wins.v1_corrigiu, label='V1 acertou, novo errou',
                color='#f97316')
        ax.axvline(0, color='black', linewidth=1)
        ax.set(title='Mudanças pareadas por fonte — média das seeds',
               xlabel='Casos por seed', ylabel='Fonte')
        ax.legend()
        finish(fig)
else:
    print('Gráficos v1 × novo aguardam o agregado completo.')
""")

md("""
## 16. Cinco checkpoints retreinados — métricas completas e fontes

Comparação dos cinco checkpoints solicitados, treinados com embeddings da
representação correspondente. A tabela geral inclui validação interna, teste
interno completo (8.383 conversas) e validação externa completa (5.257).
As tabelas por `dataset_origin` usam somente os dois últimos splits e preservam
suportes, TN/FP/FN/TP e todos os indicadores calculáveis. As fontes são
diferentes entre os splits. `NaN` significa métrica **indefinida**, sobretudo
quando a fonte contém apenas Ham ou apenas Scam; não significa zero.

O notebook lê predições e metadados do namespace `bge_new_dataset/v1` no
headnode. O snapshot compacto em `deliverables` permite reproduzir esta seção
no Windows sem tocar nos Parquets antigos de `backend/datasets`.
""")
code(r"""
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             average_precision_score, roc_auc_score)

SELECTED_MODELS = [
    ('chronological_window_4', 62, 'Deslizante 4 · seed 62'),
    ('chronological_window_5', 42, 'Deslizante 5 · seed 42'),
    ('chronological_window_6', 62, 'Deslizante 6 · seed 62'),
    ('chronological_window_8', 62, 'Deslizante 8 · seed 62'),
    ('speaker_block_4', 62, 'Interlocutor 4 · seed 62'),
]
SELECTED_ORDER = [label for _, _, label in SELECTED_MODELS]
SELECTED_SNAPSHOT = REPO/'deliverables/bge_selected_models_snapshot_2026-12-10'
SELECTED_META_SNAPSHOT = REPO/'deliverables/bge_selected_models_metadata_2026-12-10.csv'
selected_archive = REPO/'deliverables/bge_selected_models_snapshot_2026-12-10.zip'
if selected_archive.is_file():
    import atexit, shutil, tempfile, zipfile
    selected_temp = Path(tempfile.mkdtemp(prefix='bge_selected_models_'))
    with zipfile.ZipFile(selected_archive) as archive:
        archive.extractall(selected_temp)
    atexit.register(shutil.rmtree, selected_temp, ignore_errors=True)
    SELECTED_SNAPSHOT = selected_temp/'bge_selected_models_snapshot_2026-12-10'
    SELECTED_META_SNAPSHOT = selected_temp/'bge_selected_models_metadata_2026-12-10.csv'
META_COLUMNS = ['id','label','dataset_origin','category','subcategory','scenario',
                'semantic_origin','origin','quality_status','n_messages']
METRIC_COLUMNS = ['accuracy','f1_macro','f1_scam','precision_macro','recall_macro',
                  'precision_scam','recall_scam','pr_auc','roc_auc','TN','FP','FN','TP']
COUNT_BY_SPLIT = {'test_internal':8383,'validation':5257}

def selected_paths(rep, seed, split=None):
    live = CONTEXT/'models'/rep/f'seed-{seed}'
    filename = 'metrics.json' if split is None else f'predictions_{split}.parquet'
    if (live/filename).is_file():
        return live/filename
    suffix = 'metrics.json' if split is None else f'{split}.parquet'
    return SELECTED_SNAPSHOT/f'{rep}_seed-{seed}_{suffix}'

required = [selected_paths(rep, seed, split)
            for rep, seed, _ in SELECTED_MODELS
            for split in (None,'test_internal','validation')]
missing = [path for path in required if not path.is_file()]
live_meta = RUN_ROOT/'datasets'
source_files = {
    'test_internal':live_meta/'dataset_train/processed/messages_transformer/bge_chunks.parquet',
    'validation':live_meta/'dataset_validation/processed/messages_transformer/bge_chunks.parquet',
}
selected_metadata = pd.DataFrame()
selected_overall = pd.DataFrame()
selected_cohorts = pd.DataFrame()
selected_predictions = pd.DataFrame()
if missing:
    print('Checkpoint(s) ou predições ausentes; seção parcial:', [str(p) for p in missing])
elif all(path.is_file() for path in source_files.values()):
    test_ids = set(map(str, split_manifest.get('test_ids', [])))
    train_meta = pd.read_parquet(source_files['test_internal'], columns=META_COLUMNS)
    train_meta = train_meta[train_meta.id.astype(str).isin(test_ids)].copy()
    train_meta['split'] = 'test_internal'
    external_meta = pd.read_parquet(source_files['validation'], columns=META_COLUMNS)
    external_meta['split'] = 'validation'
    selected_metadata = pd.concat([train_meta, external_meta], ignore_index=True)
    print('Proveniência: Parquets do dataset novo no headnode.')
elif SELECTED_META_SNAPSHOT.is_file():
    selected_metadata = pd.read_csv(SELECTED_META_SNAPSHOT, encoding='utf-8-sig')
    print('Proveniência: snapshot compacto do dataset novo no Windows.')
else:
    print('Metadados do dataset novo indisponíveis; seção parcial.')

def selected_cohort_metrics(group):
    y = group.label.to_numpy(int)
    prediction = group.predicted_label.to_numpy(int)
    probability = group.probability_scam.to_numpy(float)
    tn = int(((y == 0) & (prediction == 0)).sum())
    fp = int(((y == 0) & (prediction == 1)).sum())
    fn = int(((y == 1) & (prediction == 0)).sum())
    tp = int(((y == 1) & (prediction == 1)).sum())
    both_classes = (tn + fp > 0) and (tp + fn > 0)
    return {
        'support':len(group), 'support_ham':tn + fp, 'support_scam':tp + fn,
        'TN':tn, 'FP':fp, 'FN':fn, 'TP':tp,
        'accuracy':float((prediction == y).mean()),
        'f1_macro':float(f1_score(y,prediction,average='macro')) if both_classes else np.nan,
        'f1_scam':float(f1_score(y,prediction,pos_label=1)) if tp + fn else np.nan,
        'precision_macro':float(precision_score(y,prediction,average='macro',zero_division=0)) if both_classes else np.nan,
        'recall_macro':float(recall_score(y,prediction,average='macro',zero_division=0)) if both_classes else np.nan,
        'precision_scam':tp / (tp + fp) if tp + fp else np.nan,
        'recall_scam':tp / (tp + fn) if tp + fn else np.nan,
        'recall_ham':tn / (tn + fp) if tn + fp else np.nan,
        'pr_auc':float(average_precision_score(y,probability)) if both_classes else np.nan,
        'roc_auc':float(roc_auc_score(y,probability)) if both_classes else np.nan,
        'single_class':not both_classes,
    }

if not selected_metadata.empty and not missing:
    selected_metadata['id'] = selected_metadata.id.astype(str)
    for split, expected in COUNT_BY_SPLIT.items():
        part = selected_metadata[selected_metadata.split.eq(split)]
        if len(part) != expected or part.id.nunique() != expected or not part.label.isin((0,1)).all():
            raise ValueError(f'Metadados inválidos em {split}: {len(part)} registros')
    overall_rows, cohort_rows, prediction_frames = [], [], []
    for rep, seed, label in SELECTED_MODELS:
        record = read_json(selected_paths(rep, seed))
        metrics = record.get('metrics', {})
        if set(('internal_validation','test_internal','validation')) - set(metrics):
            raise ValueError(f'Métricas incompletas: {label}')
        for split in ('internal_validation','test_internal','validation'):
            stored = metrics[split]
            row = {'model':label,'representation':rep,'seed':seed,'split':split,
                   'support':sum(int(stored[name]) for name in ('TN','FP','FN','TP')),
                   'support_ham':int(stored['TN'])+int(stored['FP']),
                   'support_scam':int(stored['TP'])+int(stored['FN']),
                   'best_epoch':record.get('best_epoch'),
                   'stopped_epoch':record.get('stopped_epoch')}
            row.update({name:stored.get(name) for name in METRIC_COLUMNS})
            overall_rows.append(row)
        for split in COUNT_BY_SPLIT:
            predictions = read_parquet(selected_paths(rep, seed, split),
                columns=['sample_id','label','predicted_label','probability_scam'])
            predictions['sample_id'] = predictions.sample_id.astype(str)
            metadata = (selected_metadata[selected_metadata.split.eq(split)]
                .rename(columns={'id':'sample_id','label':'label_metadata'})
                .drop(columns='split'))
            joined = predictions.merge(metadata, on='sample_id', validate='one_to_one')
            if (len(joined) != COUNT_BY_SPLIT[split] or
                predictions.sample_id.nunique() != COUNT_BY_SPLIT[split] or
                not joined.label.eq(joined.label_metadata).all()):
                raise ValueError(f'IDs, rótulos ou cobertura desalinhados: {label}/{split}')
            check = selected_cohort_metrics(joined)
            stored = metrics[split]
            for key in METRIC_COLUMNS:
                if key in ('TN','FP','FN','TP'):
                    if check[key] != int(stored[key]):
                        raise ValueError(f'Confusão divergente: {label}/{split}/{key}')
                elif pd.notna(check[key]) and stored.get(key) is not None:
                    if abs(check[key] - float(stored[key])) > 0.00011:
                        raise ValueError(f'Métrica divergente: {label}/{split}/{key}')
            joined['model'] = label
            joined['split'] = split
            prediction_frames.append(joined)
            for source, part in joined.groupby('dataset_origin',dropna=False):
                cohort_rows.append({'model':label,'representation':rep,'seed':seed,
                    'split':split,'dataset_origin':str(source),
                    **selected_cohort_metrics(part)})
    selected_overall = pd.DataFrame(overall_rows)
    selected_cohorts = pd.DataFrame(cohort_rows)
    selected_predictions = pd.concat(prediction_frames,ignore_index=True)
    if len(selected_cohorts) != 5 * (7 + 5):
        raise ValueError('Fontes internas ou externas ausentes dos recortes')
    for split, expected in COUNT_BY_SPLIT.items():
        for model, group in selected_cohorts[selected_cohorts.split.eq(split)].groupby('model'):
            if group.support.sum() != expected:
                raise ValueError(f'Suporte por fonte incompleto: {model}/{split}')
    show('Métricas completas dos cinco checkpoints por split',
         selected_overall[['model','split','support','support_ham','support_scam',
             *METRIC_COLUMNS,'best_epoch','stopped_epoch']]
         .round(4).sort_values(['model','split']),100)
    for split, title in [('test_internal','Teste interno completo'),
                         ('validation','Validação externa completa')]:
        show(f'{title}: todas as métricas por dataset_origin',
             selected_cohorts[selected_cohorts.split.eq(split)][
                 ['model','dataset_origin','support','support_ham','support_scam',
                  'accuracy','f1_macro','f1_scam','precision_macro','recall_macro',
                  'precision_scam','recall_scam','recall_ham','pr_auc','roc_auc',
                  'TN','FP','FN','TP','single_class']]
             .round(4).sort_values(['dataset_origin','model']),100)
""")

md("""
## 17. Painel visual — cinco modelos retreinados e datasets

Os gráficos comparam apenas checkpoints **retreinados** nas representações
indicadas. Nas comparações por fonte, a cor representa taxa e cada célula exibe
seu suporte; células vazias indicam classe ausente. As fontes internas e externas
são mostradas separadamente. As diferenças frente ao vanilla usam a **mesma
seed e o mesmo split** e se referem à população completa, não à amostra do piloto.
""")
code(r"""
if not selected_overall.empty:
    view = selected_overall[selected_overall.split.isin(('test_internal','validation'))].copy()
    view['split_label'] = view.split.map({'test_internal':'Teste interno',
                                          'validation':'Validação externa'})
    fig, axes = plt.subplots(2, 2, figsize=(17, 9))
    for ax, (metric, title) in zip(axes.flat,
        [('f1_macro','F1 macro'),('f1_scam','F1 Scam'),
         ('pr_auc','PR-AUC'),('recall_scam','Recall Scam')]):
        sns.barplot(data=view,x='model',y=metric,hue='split_label',ax=ax,
                    order=SELECTED_ORDER,palette=['#93c5fd','#1d4ed8'])
        ax.set(title=title,xlabel='',ylabel='Valor',ylim=(0,1))
        ax.legend(title='Conjunto')
        ax.tick_params(axis='x',rotation=25)
    fig.suptitle('Cinco modelos retreinados — desempenho interno e externo',y=1.02)
    finish(fig)

    external = view[view.split.eq('validation')].set_index('model').reindex(SELECTED_ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    external[['TN','FP','FN','TP']].plot.bar(stacked=True,ax=axes[0],
        color=['#16a34a','#ef4444','#f59e0b','#2563eb'])
    axes[0].set(title='Confusão nos mesmos 5.257 IDs externos',xlabel='',ylabel='Conversas')
    external[['FP','FN']].plot.bar(ax=axes[1],color=['#ef4444','#f59e0b'])
    axes[1].set(title='Erros por tipo: falsos alarmes e golpes perdidos',
                xlabel='',ylabel='Conversas')
    for ax in axes: ax.tick_params(axis='x',rotation=25)
    finish(fig)

    baseline_rows = []
    for seed in sorted(set(view.seed)):
        entry = next((item for item in finalist_summary.get('seeds',[])
                      if item['seed'] == seed),None)
        if entry:
            for split, source in [('test_internal','test'),('validation','validation')]:
                baseline_rows.append({'seed':seed,'split':split,
                    **{key:entry[source].get(key) for key in
                       ('f1_macro','pr_auc','precision_scam','recall_scam','FP','FN')}})
    baseline = pd.DataFrame(baseline_rows)
    if not baseline.empty:
        matched = view.merge(baseline,on=['seed','split'],suffixes=('','_vanilla'),
                             validate='many_to_one')
        for metric in ('f1_macro','pr_auc','precision_scam','recall_scam','FP','FN'):
            matched[f'delta_{metric}'] = matched[metric] - matched[f'{metric}_vanilla']
        show('Diferenças para o vanilla da mesma seed',
             matched[['model','split','delta_f1_macro','delta_pr_auc',
                      'delta_precision_scam','delta_recall_scam','delta_FP','delta_FN']]
             .round(4).sort_values(['split','model']),100)
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        for ax, metric, title in [(axes[0],'delta_f1_macro','Δ F1 macro'),
                                  (axes[1],'delta_pr_auc','Δ PR-AUC')]:
            sns.barplot(data=matched,x='model',y=metric,hue='split_label',ax=ax,
                        order=SELECTED_ORDER,palette=['#93c5fd','#1d4ed8'])
            ax.axhline(0,color='black',linewidth=1)
            ax.set(title=f'{title} frente ao vanilla da mesma seed',xlabel='',ylabel='Diferença')
            ax.legend(title='Conjunto')
            ax.tick_params(axis='x',rotation=25)
        finish(fig)

if not selected_cohorts.empty:
    for split, title in [('test_internal','Teste interno'),
                         ('validation','Validação externa')]:
        part = selected_cohorts[selected_cohorts.split.eq(split)]
        fig, axes = plt.subplots(1, 2, figsize=(18, max(5,len(part.dataset_origin.unique())*.65)),
                                 sharey=False)
        for ax, metric, support, heading in [
            (axes[0],'recall_ham','support_ham','Recall Ham / especificidade'),
            (axes[1],'recall_scam','support_scam','Recall Scam / sensibilidade')]:
            values = part.pivot(index='dataset_origin',columns='model',values=metric)
            counts = part.pivot(index='dataset_origin',columns='model',values=support)
            values = values.reindex(columns=SELECTED_ORDER).dropna(how='all')
            counts = counts.reindex(index=values.index,columns=values.columns)
            annotations = values.copy().astype(object)
            for source in values.index:
                for model in values.columns:
                    value = values.loc[source,model]
                    annotations.loc[source,model] = (f'{value:.2f}\n(n={int(counts.loc[source,model])})'
                        if pd.notna(value) else '')
            sns.heatmap(values,annot=annotations,fmt='',vmin=0,vmax=1,cmap='YlGnBu',
                        ax=ax,cbar=ax is axes[1])
            ax.set(title=f'{heading} — {title}',xlabel='',ylabel='Fonte')
            ax.tick_params(axis='x',rotation=25)
        finish(fig)

        mixed = part[~part.single_class]
        if not mixed.empty:
            fig, axes = plt.subplots(1, 2, figsize=(18, max(4,len(mixed.dataset_origin.unique())*.7)))
            for ax, metric, heading in [(axes[0],'f1_macro','F1 macro'),
                                        (axes[1],'pr_auc','PR-AUC')]:
                pivot = mixed.pivot(index='dataset_origin',columns='model',values=metric)
                pivot = pivot.reindex(columns=SELECTED_ORDER)
                sns.heatmap(pivot,annot=True,fmt='.2f',vmin=0,vmax=1,cmap='YlGnBu',
                            ax=ax,cbar=ax is axes[1])
                ax.set(title=f'{heading} por fonte com duas classes — {title}',
                       xlabel='',ylabel='Fonte')
                ax.tick_params(axis='x',rotation=25)
            finish(fig)

        fig, axes = plt.subplots(1, 2, figsize=(18, max(5,len(part.dataset_origin.unique())*.65)))
        for ax, metric, heading in [(axes[0],'FP','Ham classificados como Scam'),
                                    (axes[1],'FN','Scam classificados como Ham')]:
            pivot = part.pivot(index='dataset_origin',columns='model',values=metric)
            pivot = pivot.reindex(columns=SELECTED_ORDER)
            sns.heatmap(pivot,annot=True,fmt='d',cmap='OrRd',ax=ax,cbar=ax is axes[1])
            ax.set(title=f'{heading} — {title}',xlabel='',ylabel='Fonte')
            ax.tick_params(axis='x',rotation=25)
        finish(fig)
""")

md("""
## 18. Referência dos artefatos e interpretação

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
| Cinco checkpoints retreinados | conversa; teste interno e validação externa completos | todas as métricas, TP/TN/FP/FN por `dataset_origin`, diferença para vanilla da mesma seed |

Uma representação pode mudar a predição sem que o checkpoint tenha mudado.
Compare a mesma seed e o mesmo ID. Os resultados externos são diagnósticos;
o checkpoint operacional da API não é alterado por este notebook.
""")

md("""
## 19. Expansão sintética: 11 representações × 3 seeds

Treino novo com **51.913 conversas**, sem misturar os checkpoints anteriores.
Cada representação usa o mesmo split interno estratificado (seed 42); as seeds
42, 52 e 62 alteram a inicialização do treinamento. A validação externa mantém
os **5.257 IDs completos**. As tabelas abaixo só aparecem quando a agregação
confirma as 33 combinações. PR-AUC e ROC-AUC são indefinidas em fontes de uma
só classe.
""")

code(r"""
EXPANSION_ROOT = Path(os.environ.get(
    'HORUS_BGE_EXPANSION_ROOT', REPO / 'backend/experiment_results/bge_expansion_v1'
)).expanduser()
EXPANSION_AGG = EXPANSION_ROOT / 'results/expansion_study/aggregates'
expansion_complete = read_json(EXPANSION_AGG / 'complete.json')
if expansion_complete:
    for name, key in [('overall.csv','overall_sha256'), ('by_source.csv','by_source_sha256')]:
        path = EXPANSION_AGG / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        if actual != expansion_complete.get(key):
            raise ValueError(f'Cache da expansão divergente: {path}')
expansion_overall = read_csv(EXPANSION_AGG / 'overall.csv') if expansion_complete else pd.DataFrame()
expansion_source = read_csv(EXPANSION_AGG / 'by_source.csv') if expansion_complete else pd.DataFrame()
if not expansion_complete:
    display(Markdown('**Expansão em andamento:** a agregação completa ainda não está disponível.'))
else:
    assert expansion_complete['models'] == 33
    assert len(expansion_overall) == 66  # teste interno e externo por modelo
    external = expansion_overall[expansion_overall.split.eq('validation')].copy()
    assert len(external) == 33 and external.support.eq(5257).all()
    columns = ['representation','seed','support','accuracy','f1_macro','f1_scam',
               'precision_scam','recall_scam','pr_auc','TP','TN','FP','FN']
    display(external[columns].sort_values(['representation','seed']).reset_index(drop=True))
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.pointplot(data=external, x='representation', y='f1_macro', hue='seed',
                  dodge=.35, markers='o', ax=ax)
    ax.set(title='F1 macro externo: 11 representações e três seeds',
           xlabel='', ylabel='F1 macro')
    ax.tick_params(axis='x', rotation=35)
    finish(fig)
    internal = expansion_overall[expansion_overall.split.eq('test_internal')]
    display(internal[columns].sort_values(['representation','seed']).reset_index(drop=True))
""")

code(r"""
if expansion_complete:
    source_external = expansion_source[expansion_source.split.eq('validation')].copy()
    source_internal = expansion_source[expansion_source.split.eq('test_internal')].copy()
    source_columns = ['representation','seed','dataset_origin','support','ham','scam',
                      'accuracy','f1_macro','precision_scam','recall_scam','pr_auc',
                      'TP','TN','FP','FN']
    display(Markdown('### Validação externa por dataset'))
    display(source_external[source_columns].sort_values(
        ['representation','seed','dataset_origin']).reset_index(drop=True))
    display(Markdown('### Teste interno por dataset'))
    display(source_internal[source_columns].sort_values(
        ['representation','seed','dataset_origin']).reset_index(drop=True))
    for metric, title in [('accuracy','Acurácia'), ('recall_scam','Recall Scam')]:
        view = source_external.pivot_table(index='dataset_origin',
                   columns=['representation','seed'], values=metric)
        fig, ax = plt.subplots(figsize=(16, max(4, .5*len(view))))
        sns.heatmap(view, annot=True, fmt='.2f', cmap='Blues', vmin=0, vmax=1, ax=ax)
        ax.set(title=f'{title} por dataset na validação externa', xlabel='', ylabel='Dataset')
        finish(fig)
    if 'selected_overall' in globals() and not selected_overall.empty:
        old = selected_overall[selected_overall.split.eq('validation')][
            ['representation','seed','f1_macro','accuracy','recall_scam']]
        new = expansion_overall[expansion_overall.split.eq('validation')][
            ['representation','seed','f1_macro','accuracy','recall_scam']]
        paired = new.merge(old, on=['representation','seed'], suffixes=('_novo','_anterior'))
        for metric in ('f1_macro','accuracy','recall_scam'):
            paired[f'delta_{metric}'] = paired[f'{metric}_novo'] - paired[f'{metric}_anterior']
        display(Markdown('### Comparação externa com os checkpoints contextuais anteriores'))
        display(paired.round(4))
        display(Markdown('O teste interno mudou com os 10.000 novos registros; esta diferença usa apenas a validação externa, que conserva os mesmos IDs.'))
""")

nb.metadata = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python'},
}
target = HERE / 'bge_v2.ipynb'
nbf.write(nb, target)
print(target)
