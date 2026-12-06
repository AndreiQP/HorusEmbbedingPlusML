# BGE com o dataset final do HorusDatasetPreparation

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
