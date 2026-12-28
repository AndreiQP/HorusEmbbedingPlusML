# BGE com o dataset final do HorusDatasetPreparation

## Expansão sintética: 51.913 conversas e 11 representações

O namespace `backend/experiment_results/bge_expansion_v1` usa o candidato
`~/HorusDatasetPreparation/data/generated_expansion_v1/final/`. O treino inclui
51.913 conversas; os mesmos 5.257 IDs externos permanecem para avaliação.
As representações são mensagens individuais, janelas cronológicas sobrepostas
de 4–8 mensagens e blocos de 4–8 falas por interlocutor. Cada uma é treinada
nas seeds 42, 52 e 62, com o split interno fixo de seed 42 e a configuração
vencedora de `bge_new_dataset/v1`. Os resultados antigos não são alterados.

Os caches contextuais são divididos em 16 shards de treino e quatro externos,
com hash por shard e agregação que verifica todos os IDs. O cache canônico lê
os vetores por mensagem do dataset; os outros dez codificam os blocos com BGE.
Após o treino, a agregação exige 5.257 predições externas distintas por modelo
e publica métricas gerais e por `dataset_origin`, com suporte, Ham/Scam,
acurácia, F1, precisão, recall, PR-AUC e TP/TN/FP/FN. O notebook `bge_v2.ipynb`
lê esse cache quando `complete.json` existir.

No **headnode**, depois que os embeddings expandidos forem auditados e
`assemble-expansion` produzir os dois JSONs finais, e depois de atualizar o
código versionado do Windows no cluster:

```bash
cd ~/HorusEmbbedingPlusML
bash backend/slurm/bge_v2/submit_expansion_study.sh --dry-run
bash backend/slurm/bge_v2/submit_expansion_study.sh --submit
```

O launcher agenda preparação CPU, cache canônico CPU, caches contextuais GPU,
agregação de caches CPU, 33 treinos GPU e avaliação CPU. Usa até quatro L40S
simultâneas nesta campanha, exclui `dl-01`, grava logs em `logs/%x-%j.{out,err}`
e envia e-mails `BEGIN,END,FAIL`. O array anterior continua independente.
Quando a preparação já estiver agendada, o smoke GPU pode depender dela. Ele
codifica um shard de treino e outro externo de `chronological_window_4`, treina
uma época em amostras de ambas as classes e verifica inferência e hashes. O job
`run_expansion_followup.sbatch`, dependente por `afterany`, só submete a pipeline
completa se o smoke terminar com `COMPLETED` e o marcador, o dataset e os
checksums conferirem. Se falhar, o followup termina com erro sem deixar arrays
com dependências impossíveis na fila.

Esta execução usa **todos** os 41.913 registros de `train.json` e os 5.257 de
`validation.json`. A conversão lê os JSONs em fluxo e copia os embeddings por
mensagem já existentes. Ela rejeita ID duplicado, rótulo fora de Ham/Scam,
mensagem sem vetor, dimensão diferente de 1.024, valor não finito e contagem
desalinhada. A origem nunca é alterada. Os resultados antigos permanecem fora
de `backend/experiment_results/bge_new_dataset/<run-name>`.

O split de treino usa o sorteio por registro com seed 42, estratificado apenas
por rótulo: 70% treino, 10% validação interna e 20% teste interno. Os 5.257
registros de validação externa não entram na seleção. O manifesto salva os IDs
e o hash do conjunto ID/rótulo; `dataset_audit.json` salva hashes dos JSONs,
proporções por metadados e pais relacionados que atravessam partições. Não há
filtro por `origin`, qualidade, fonte ou categoria.

## Execução no headnode

Depois de atualizar o código local no Windows, o usuário decide quando fazer
commit/push, pull no headnode e submissão. Nenhum comando abaixo deve ser
executado no Windows, bifrost ou Abaporu.

```bash
# headnode, dentro de ~/HorusEmbbedingPlusML
bash backend/slurm/bge_v2/submit.sh --dry-run --run-name v1
bash backend/slurm/bge_v2/submit.sh --prepare --run-name v1
```

A preparação CPU usa `env_py_3_12`, lê
`~/HorusDatasetPreparation/data/final/{train,validation}.json` e produz Parquet,
manifestos e auditoria. Espere o job de auditoria terminar com `COMPLETED`
antes de continuar. Consulte `logs/` e os manifestos no novo
namespace. Se apenas um split terminou, a preparação reutiliza esse Parquet
somente após verificar hashes e contagens. Saída parcial ou divergente exige
inspeção; use outro `--run-name` para uma nova origem ou execução.

Todos os jobs CPU/GPU gravam `logs/%x-%j.out` e `logs/%x-%j.err` e enviam
notificações de início, fim e falha para `a169194@dac.unicamp.br`.

```bash
# headnode; submetido explicitamente pelo usuário
bash backend/slurm/bge_v2/submit.sh --smoke --run-name v1
```

O smoke GPU em `env_gpu_final` extrai uma pequena amostra dos vetores prontos,
faz três treinos de uma época, inferência, codificação de contexto/neutralização,
heads/oclusão, um shard hierárquico e de saturação, e shards de contexto canônico
e retreinado. O relatório `smoke/complete.json` só aparece após verificar os
Parquets, checksums e agregados de smoke. Confira o conteúdo e os logs antes
da execução completa.

```bash
# headnode; somente após revisar o smoke
bash backend/slurm/bge_v2/submit.sh --submit --run-name v1 --max-parallel 8 --shards 32
```

`--submit` agenda, com dependências `afterok`, as 12 arquiteturas, 18 capacidades
e 3 otimizadores; coleta cada etapa por F1 macro da validação interna; repete
o vencedor nas seeds 42, 52 e 62; prepara o manifesto BGE; executa heads,
oclusão, explicabilidade hierárquica, saturação, caches contextuais, seis
representações retreinadas, janelas 4–8 e agregações. A execução mantém no
máximo 8 jobs GPU simultâneos por etapa por padrão; `--max-parallel` ajusta
esse limite. Todas as etapas GPU usam `env_gpu_final` e uma L40S por job.
Use `--exclude-node dl-01` em `--smoke` e `--submit` enquanto o erro ECC dessa
máquina não for resolvido. O preflight GPU registra nó, dispositivo, contadores
ECC e executa uma multiplicação de matrizes antes da etapa principal.

Os resultados agregados ficam em:

- `results/transformer/finalists/bge/summary.json`
- `results/transformer/studies/explainability/`
- `results/transformer/studies/hierarchical_explainability/`
- `results/transformer/studies/hierarchical_explainability/context_blocks/`
- `results/bge_v2/cohorts/` para recortes por fonte, origem, qualidade e categoria

Somente unidades textuais novas da explicabilidade (blocos, janelas, baselines
e perturbações) passam pelo BGE. A representação `canonical_message` usa os
vetores por mensagem do dataset. A API de produção continua apontando para o
checkpoint atual.

## Piloto congelado de janelas 4/8

O piloto independente usa os checkpoints canônicos BGE nas seeds 42, 52 e 62.
As janelas cronológicas 4/8 são sobrepostas (passo 1). Os blocos
`speaker_block_4/8` juntam 4 ou 8 falas de um mesmo interlocutor, mesmo que
outra pessoa fale entre elas; o último bloco pode ser parcial. O limite é de
100 mensagens finais por conversa. A validação externa usa os 5.257 IDs; o
teste interno usa 2.105 IDs fixos (TeleAntiFraud 400, generated 400, Fraud-R1
200, Rockenzo 400, ai-agentic 277, Scam-and-non-scam 224 e MultiWOZ 204),
sorteados por fonte com seed 42, sem cotas por classe ou cenário.

O prepare CPU verifica os hashes dos caches existentes, a origem, o limite de
mensagens e os checkpoints. O cache GPU novo codifica somente
`speaker_block_8`; as três outras representações reutilizam os caches do novo
dataset. As explicações são congeladas, com predição, oclusão e fidelidade em
todas as conversas. A análise de palavras da seed 42 usa uma amostra
diagnóstica de até cinco acertos e cinco erros por fonte e classe. O notebook
`backend/notebooks/bge_explainability.ipynb` lê os agregados do piloto mesmo
quando parciais. `complete.json` só é criado após conferir 5.257 IDs externos
distintos por representação e seed, os shards micro e os checksums.

Comandos abaixo são **exclusivamente para o headnode**, depois de commit/push
no Windows e pull autorizados. Nenhum deles foi submetido nesta preparação.

```bash
# headnode, em ~/HorusEmbbedingPlusML; cada etapa é uma decisão do usuário
bash backend/slurm/bge_v2/submit_window_pilot.sh --dry-run --run-name v1
bash backend/slurm/bge_v2/submit_window_pilot.sh --prepare --run-name v1
# Conferir logs e manifest.json antes do smoke.
bash backend/slurm/bge_v2/submit_window_pilot.sh --smoke --run-name v1
# Conferir smoke/complete.json com status passed antes do array.
bash backend/slurm/bge_v2/submit_window_pilot.sh --submit --run-name v1 --max-parallel 4 --shards 8 --exclude-node dl-01
# Após as explicações macro, para o diagnóstico de palavras:
bash backend/slurm/bge_v2/submit_window_pilot.sh --submit-micro --run-name v1 --max-parallel 4 --exclude-node dl-01
# A coleta CPU ocorre depois dos arrays e pode ser relançada separadamente.
bash backend/slurm/bge_v2/submit_window_pilot.sh --collect --run-name v1
# Somente depois do piloto e do array completo:
bash backend/slurm/bge_v2/submit_window_pilot.sh --compare-full --run-name v1
```

O CPU usa `env_py_3_12` e o GPU `env_gpu_final`; os dois caminhos de Python
foram encontrados no headnode. Os jobs usam `logs/%x-%j.{out,err}` e e-mail
`BEGIN,END,FAIL` para `a169194@dac.unicamp.br`. O máximo do piloto é 4 L40S,
com `dl-01` excluído. O launcher não altera o array principal. A redução
temporária da concorrência do array principal de 8 para 4, e sua restauração,
ficam para uma autorização Slurm específica após o smoke.

Se o smoke ficar pendente por prioridade, `run_window_pilot_followup.sbatch`
pode ser agendado com dependência `afterany` do smoke. Ele só lança o piloto
após validar o marcador de sucesso. Se o smoke ou a etapa macro falhar,
restaura a concorrência do array principal para 8. Se passar, agenda também
a análise diagnóstica de palavras e a restauração após a última coleta.
Os jobs auxiliares usam os mesmos logs e notificações por e-mail.

Os resultados ficam em
`backend/experiment_results/bge_new_dataset/v1/results/bge_v2/window_pilot/v1`.
Cada shard tem `complete.json` e checksums. A agregação parcial lista índices
pendentes em `aggregates/progress.json`. A comparação final verifica a
proveniência dos shards congelados e compara por ID, split, seed, representação,
política de ranking e modo; o retreinado aparece em arquivo separado.

## Diagnóstico da influência das fontes de treino

O estudo independente em `results/bge_v2/source_ablation/v1` retreina a configuração
BGE finalista após retirar, somente do treino, cada uma das sete fontes
`dataset_origin` e a dupla TeleAntiFraud + Fraud-R1. Para cada exclusão, três
retiradas aleatórias com as mesmas contagens de Ham/Scam servem como controle.
São 96 tarefas GPU nas seeds 42, 52 e 62; validação interna, teste interno e os
5.257 exemplos de validação externa permanecem fixos. Os embeddings originais
prontos são reutilizados. O estudo é diagnóstico e não altera o modelo da API.

```bash
# headnode, após commit/push no Windows e pull autorizado no headnode
bash backend/slurm/bge_v2/submit_source_ablation.sh --dry-run --run-name v1
bash backend/slurm/bge_v2/submit_source_ablation.sh --prepare --run-name v1
# conferir o job de preparação e o manifesto antes de continuar
bash backend/slurm/bge_v2/submit_source_ablation.sh --smoke --run-name v1
# conferir smoke/complete.json e os logs antes do array completo
bash backend/slurm/bge_v2/submit_source_ablation.sh --submit --run-name v1 --max-parallel 8
```

`--submit` agenda somente as tarefas sem `complete.json` válido e liga a coleta
CPU ao novo array. Uma tarefa pronta só é reutilizada após verificar todos os
checksums. Se um arquivo concluído divergir, a retomada para com erro, sem
sobrescrevê-lo. Cada tarefa salva máscara, checkpoint, histórico, métricas e
predições identificadas por amostra. A agregação gera `metrics.csv`,
`comparison_by_seed.csv` e `comparison_summary.csv`, com checksums próprios.
O notebook `backend/notebooks/bge_explainability.ipynb` lê esse cache e mostra
progresso parcial quando a agregação ainda não estiver completa. Os jobs seguem
os mesmos logs e e-mails da pipeline principal; `dl-01` permanece excluído.

## Transferência dos finalistas v1 para a validação nova

`machine_learning.bge_v2.v1_transfer` congela os três checkpoints BGE de
`backend/experiment_results/transformer/finalists/bge/summary.json` (dataset
anterior à ampliação) e infere sobre **todos os 5.257 registros** do Parquet de
validação de `bge_new_dataset/v1`. Reutiliza os embeddings por mensagem, as
últimas 100 mensagens e o limiar 0,5; não retreina nem calibra. Compara cada
seed antiga à mesma seed do finalista novo nos mesmos IDs e rótulos.

O manifesto registra os hashes do dataset, dos checkpoints antigos, dos
finalistas novos e das predições novas. Cada seed salva predições por ID,
métricas e `complete.json` por último. O agregado gera `metrics.csv` (geral,
por fonte, metadados e faixas de comprimento), `paired_comparison.csv` e `predictions.parquet` em
`results/bge_v2/v1_transfer/v1/aggregates`. Métricas sem ambas as classes
são indefinidas, e o notebook `bge_v2.ipynb` só mostra o agregado como completo
quando há `complete.json`.

Depois de versionar no Windows e fazer pull no headnode, os comandos são:

```bash
# headnode: preparação CPU, depois conferir logs e manifesto
ROOT="$HOME/HorusEmbbedingPlusML"
NEW="$ROOT/backend/experiment_results/bge_new_dataset/v1"
OLD="$ROOT/backend/experiment_results"
cd "$ROOT"
sbatch --export=ALL,HORUS_PROJECT_ROOT="$ROOT",HORUS_BGE_V2_ROOT="$NEW",HORUS_OLD_RESULTS="$OLD",HORUS_TRANSFER_ACTION=prepare \
  backend/slurm/bge_v2/run_v1_transfer_cpu.sbatch

# headnode: smoke curto em GPU, somente após a preparação COMPLETED (0:0)
sbatch --export=ALL,HORUS_PROJECT_ROOT="$ROOT",HORUS_BGE_V2_ROOT="$NEW",HORUS_OLD_RESULTS="$OLD",HORUS_TRANSFER_ACTION=smoke,HORUS_TRANSFER_SEED=42 \
  backend/slurm/bge_v2/run_v1_transfer_gpu.sbatch

# headnode: após smoke/seed-42/complete.json e inspeção dos logs
array_id=$(sbatch --parsable --array=0-2%2 \
  --export=ALL,HORUS_PROJECT_ROOT="$ROOT",HORUS_BGE_V2_ROOT="$NEW",HORUS_OLD_RESULTS="$OLD",HORUS_TRANSFER_ACTION=task \
  backend/slurm/bge_v2/run_v1_transfer_gpu.sbatch)
sbatch --dependency="afterok:$array_id" \
  --export=ALL,HORUS_PROJECT_ROOT="$ROOT",HORUS_BGE_V2_ROOT="$NEW",HORUS_OLD_RESULTS="$OLD",HORUS_TRANSFER_ACTION=aggregate \
  backend/slurm/bge_v2/run_v1_transfer_cpu.sbatch
```

Os jobs GPU continuam excluindo `dl-01` até que as três placas do nó sejam
validadas. Todos têm logs em `logs/%x-%j.{out,err}` e notificações `BEGIN,END,FAIL`.
Se a fila GPU estiver longa, o mesmo `run_v1_transfer_cpu.sbatch` aceita
`HORUS_TRANSFER_ACTION=smoke` ou `task` e `HORUS_TRANSFER_SEED=42` (ou o array
`0-2`); nesse caso use `sbatch --time=04:00:00` para cada tarefa completa.
Essa alternativa usa `env_py_3_12`, cuja disponibilidade de PyTorch, NumPy,
pandas, PyArrow e scikit-learn foi conferida no headnode. O código e os comandos acima
**não submetem jobs automaticamente**.
