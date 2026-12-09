# Relatório de explicabilidade BGE v2 — dataset ampliado

**Data de leitura:** 9 de dezembro de 2026. **Escopo:** caches de `bge_new_dataset/v1`, snapshot local de 8 de dezembro, agregados do piloto e métricas dos checkpoints contextuais no headnode. Não houve novo treino ou submissão de job para este relatório.

## 1. Resumo executivo

O estudo distingue três perguntas: (1) o classificador **acerta** na validação externa? (2) quais entradas **alteram sua decisão**? (3) uma seleção pequena de entradas **reproduz a decisão**? Uma explicação pode responder bem às duas últimas perguntas e ainda explicar uma decisão errada. Por isso, os gráficos de fidelidade não substituem F1, recall Scam e análise de erros.

Os três finalistas canônicos foram treinados com sequências de embeddings BGE de **mensagens separadas**. No teste interno, F1 macro foi 0,978/0,958/0,961 nas seeds 42/52/62; nos 5.257 exemplos externos caiu para **0,694/0,553/0,694**. A seed 52 apresentou 2.186 falsos positivos e recall Scam 0,896, enquanto a seed 42 teve 300 falsos positivos e recall Scam 0,428. Essa variação é estrutural para a interpretação dos estudos: uma explicação está ligada ao checkpoint e à classe que ele previu.

No piloto congelado, o mesmo classificador treinado em mensagens recebeu quatro representações: janelas cronológicas **sobrepostas** de 4 e 8 mensagens, e blocos de 4 e 8 falas **por interlocutor**. Em cada bloco por interlocutor, falas da outra pessoa podem ocorrer entre as falas agrupadas. O teste externo usou todos os 5.257 IDs e as três seeds; o teste interno usou 2.105 IDs sorteados por fonte. O piloto macro está completo (64/64 shards). A análise de palavras do piloto ainda não estava agregada (0/16) no estado consultado.

O sinal mais forte de fidelidade foi o dos blocos por interlocutor, especialmente tamanho 8. Na seed 42 e Top-4, sua remoção produziu queda média alinhada de **9,707 logits**, contra **2,688** nas janelas deslizantes de 8. Isso **não** prova que a representação é melhor: os blocos têm extensão e cobertura distintas, e o conjunto de conversas elegíveis muda com Top-k. No Top-10, a curva de interlocutor 8 contém só **906** conversas, ante **3.468** para deslizante 4. O F1 macro externo congelado de interlocutor 8 foi apenas **0,574/0,559/0,594** nas três seeds.

Há checkpoints contextuais **retreinados** para interlocutor 4 e janelas cronológicas 4–8, três seeds cada. A melhor média externa de F1 macro entre esses grupos foi **0,689** em janela 6, mas a faixa entre seeds foi **0,585–0,762**. Portanto, o retreino melhora algumas combinações sem resolver a instabilidade. Não há checkpoint retreinado de interlocutor 8 neste conjunto. A explicação contextual exaustiva ainda não pode ser tratada como resultado populacional: no headnode havia **145/896** marcadores `complete.json` em 9/12; esses marcadores não foram auditados por checksum neste levantamento.

## 2. Protocolo, representações e critérios

Os 41.913 registros de `train.json` tiveram split aleatório estratificado por Ham/Scam, seed 42, em 70/10/20. Os 5.257 registros de `validation.json` ficaram reservados para avaliação externa. O modelo finalista contextual usa embeddings BGE de 1.024 dimensões, duas camadas, duas heads, dimensão oculta 128, dropout 0,1, Adam, taxa 1e-6 e batch 16. A escolha de configuração foi feita pela validação interna, não pela externa.

O estudo tem as seguintes camadas:

1. **Heads e atenção:** mapas de atenção, ablação de uma head e oclusão de turnos. Atenção descreve a conexão que o modelo atribui; ablação e oclusão testam impacto na saída.
2. **Explicação canônica:** substituição de uma mensagem por texto neutro com o identificador do interlocutor, nova codificação BGE desse texto, medição da mudança da decisão; depois perturbação de trechos de palavras dentro de mensagens selecionadas e controles aleatórios.
3. **Fidelidade e saturação:** ordenar unidades por suporte à classe prevista (`decision_supporting`), retirar as Top-k em conjunto (*comprehensiveness*) ou manter apenas elas (*sufficiency*). A política alternativa por influência absoluta também é armazenada. `k95` é o primeiro k que alcança 95% da maior queda conjunta observada **na própria conversa**; `k_joint` também exige proximidade do melhor valor de sufficiency.
4. **Piloto contextual congelado:** recodificação BGE dos blocos e das versões neutras quando necessária; uso dos checkpoints treinados com mensagens separadas, sem novo treino. Compara-se cronologia sobreposta com agrupamento por interlocutor, tamanhos 4 e 8.
5. **Contextual retreinado:** treino de um novo classificador contextual em caches da representação correspondente, preservando o split por conversa. Os checkpoints já geraram métricas externas; a oclusão e agregação exaustivas seguem parciais.

Na oclusão, o valor `delta_logit` é o logit original menos o logit após neutralizar a unidade. Para Ham, o sinal é invertido de modo que **positivo** sempre signifique suporte à classe prevista. `comprehensiveness_logit_aligned` é a queda conjunta desse suporte; **maior** indica que a remoção pesa mais. `sufficiency_distance_logit` é a distância absoluta entre a decisão original e a obtida mantendo só as unidades escolhidas; **menor** indica maior suficiência. `coverage_fraction` conta mensagens originais únicas cobertas, evitando duplicar mensagens que aparecem em janelas sobrepostas. `redundancy_gap_logit` = soma dos efeitos individuais positivos − efeito da remoção conjunta; valores negativos indicam efeito conjunto maior que a soma, não “mais redundância” em sentido comum.

## 3. Desempenho que contextualiza as explicações

| Modelo canônico | F1 macro interno | F1 macro externo | Precisão Scam externa | Recall Scam externo | PR-AUC externa | FP / FN externos |
|---|---:|---:|---:|---:|---:|---:|
| Seed 42 | 0,978 | 0,694 | 0,661 | 0,428 | 0,604 | 300 / 784 |
| Seed 52 | 0,958 | 0,553 | 0,360 | 0,896 | 0,503 | 2.186 / 143 |
| Seed 62 | 0,961 | 0,694 | 0,583 | 0,494 | 0,581 | 485 / 693 |

O abismo interno–externo e a troca entre falsos positivos e falsos negativos mostram que o sistema é sensível à origem das conversas e à seed. A explicação da seed 42 não deve ser generalizada automaticamente para a 52.

Na validação externa há **3.887 Ham e 1.370 Scam**. Os recortes de origem têm suportes distintos: KorCCVi 2.232 Ham/695 Scam; Switchboard 1.155 Ham; honeypot 500/500; LoveFraud 83 Scam; reddit_extracted 92 Scam. A seed 42 canônica recuperou **523/695** Scam de KorCCVi, mas apenas **16/500** Scam de honeypot e **2/83** de LoveFraud. Em contrapartida, a seed 52 recuperou **499/500** Scam de honeypot, mas classificou **1.140/1.155** Ham de Switchboard como Scam. Esses recortes explicam grande parte da instabilidade agregada. F1 macro e PR-AUC por fonte de uma classe só são indefinidos e não devem ser preenchidos artificialmente.

## 4. Heads, atenção e oclusão de turnos

A ablação de heads identifica componentes cuja remoção altera a classificação. Na validação externa, a head camada 1/head 1 teve queda média de F1 macro **0,118** nas três seeds, desvio **0,054**. A camada 0/head 0 teve média **0,063**, mas desvio **0,180**: a seed 42 perdeu 0,261 de F1 ao ablá-la, enquanto a seed 52 **ganhou** 0,090. Esse contraste mostra que “head importante” depende de checkpoint e distribuição, e que uma head pode reforçar um viés de decisão.

Nas amostras em que foi possível comparar atenção com efeito de oclusão, a correlação média foi **0,394** na validação externa (292 coeficientes definidos). É uma associação moderada, com casos indefinidos; pesos de atenção não são uma medida confiável, sozinhos, da importância causal de uma mensagem. Os mapas e conexões top são úteis para formular hipóteses, que precisam ser checadas pela perturbação da entrada.

## 5. Explicação canônica por mensagem e palavra

Na seed 42 canônica, o Top-1 que apoia a decisão teve comprehensiveness médio de **1,274 logits** e sufficiency distance **2,389 logits** em **5.236** conversas elegíveis. No Top-6, a queda média subiu para **3,155 logits** e a distância caiu para **1,024**, mas a população elegível caiu para **4.411**. As curvas em probabilidade também melhoraram (comprehensiveness 0,058 no Top-1 e 0,161 no Top-6; sufficiency distance 0,094 para 0,024), porém podem esconder alterações relevantes quando a sigmoid satura; por isso a leitura em logit é central.

O `k95` canônico externo alcançou média **29,98 mensagens**, mediana **19**, correspondendo em média a **63,1%** da conversa nos **5.236** casos com ponto definido. Há evidência distribuída: a decisão não costuma poder ser resumida, de maneira fiel, em uma única frase. O `k95` mede 95% do máximo de queda **observado para cada caso**, não 95% de confiança ou de acurácia.

No estudo de trechos de palavras, os spans escolhidos tiveram efeito absoluto médio de **0,268 logit**, contra **0,077** nos controles aleatórios; a diferença média pareada resumida foi **0,196 logit** e a razão média de especificidade **4,96**. Isso apoia que os trechos selecionados perturbam mais a saída do que trechos aleatórios do mesmo estudo. A seleção procura trechos de maior efeito; portanto, o contraste não prova que o modelo tenha identificado uma causa linguística universal do golpe.

A estabilidade da explicação canônica externa acompanha a estabilidade da predição. Entre seeds 42 e 52, a concordância de classe foi apenas **46,7%**; entre 42 e 62, **92,1%**. Quando os rankings de mensagem puderam ser comparados, o Jaccard Top-k foi **0,709** (42 vs 52; n=2.456) e **0,659** (42 vs 62; n=4.841). Spearman foi **0,640** e **0,718**, respectivamente. Rankings parecidos não compensam a discordância de classe: quando a seed muda de Ham para Scam, a explicação passa a justificar uma decisão oposta.

## 6. Piloto contextual congelado: predição e fidelidade

| Representação | F1 macro externo, média de 3 seeds | Faixa entre seeds | PR-AUC média | FP médios |
|---|---:|---:|---:|---:|
| Deslizante 4 | 0,620 | 0,534–0,674 | 0,522 | 1.286 |
| Interlocutor 4 | **0,660** | 0,630–0,683 | **0,569** | **1.111** |
| Deslizante 8 | 0,585 | 0,484–0,657 | 0,507 | 1.649 |
| Interlocutor 8 | 0,576 | 0,559–0,594 | 0,544 | 1.636 |

São inferências do **modelo canônico congelado**, com outra representação de entrada. O melhor F1 médio desse piloto foi interlocutor 4; interlocutor 8 foi o pior em F1 médio, apesar de apresentar maior efeito de oclusão. A concordância da previsão com o canônico para interlocutor 8 variou de **0,262 a 0,698** entre seeds, e o deslocamento médio absoluto do logit foi **5,57–7,47**. A mudança de representação está alterando substancialmente o comportamento do classificador.

Na seed 42, política `decision_supporting`, a fidelidade média foi:

| Representação | Top-k | Conversas elegíveis | Comprehensiveness, logit | Sufficiency distance, logit | Cobertura única |
|---|---:|---:|---:|---:|---:|
| Deslizante 4 | 4 | 4.388 | 2,375 | 1,192 | 32,2% |
| Interlocutor 4 | 4 | 3.603 | 7,275 | 1,607 | 34,4% |
| Deslizante 8 | 4 | 3.955 | 2,688 | 1,452 | 40,0% |
| Interlocutor 8 | 4 | 2.751 | **9,707** | 1,455 | 44,9% |
| Deslizante 4 | 10 | 3.468 | 2,345 | 0,783 | 40,4% |
| Interlocutor 4 | 10 | 2.217 | 7,808 | 1,408 | 45,1% |
| Deslizante 8 | 10 | 3.210 | 2,746 | 1,032 | 48,7% |
| Interlocutor 8 | 10 | **906** | 8,618 | **0,526** | **76,2%** |

Blocos por interlocutor geram maior queda quando retirados, mas os blocos maiores também preservam mais texto quando mantidos. A suficiência de interlocutor 8 no Top-10 se refere a menos de um quinto da população externa, e esses casos não são os mesmos que compõem as outras médias. As curvas não devem ser interpretadas como ganho progressivo nos mesmos 5.257 IDs. O gap de “redundância” do interlocutor 8 no Top-10 foi **−4,449 logits**, consistente com efeito conjunto maior do que a soma dos efeitos individuais; também pode refletir não linearidade e mudança de distribuição causada pela neutralização.

Fidelidade não equivale a acerto. Na seed 42, interlocutor 8/Top-6 teve comprehensiveness médio **13,569** em **210 falsos negativos elegíveis** e **13,344** em **147 verdadeiros positivos elegíveis**. O método pode explicar com força uma decisão de Ham que estava errada.

Os pontos de saturação do piloto reforçam que representações maiores não são explicações necessariamente mais enxutas. Para `k95` externo na seed 42, política de suporte à decisão, interlocutor 8 precisou de **4,40 blocos em média**, mas eles cobriram **65,5% das mensagens**; deslizante 4 precisou de **26,31 janelas**, cobrindo **79,8%**. A contagem de blocos não compara a mesma quantidade de conteúdo.

## 7. Retreino contextual já disponível e comparação justa

No headnode existem 18 checkpoints contextuais retreinados: interlocutor 4 e janelas 4–8, três seeds cada. As métricas de `metrics.json` na validação externa são:

| Representação retreinada | F1 macro médio | Faixa de F1 | PR-AUC média | Recall Scam médio |
|---|---:|---:|---:|---:|
| Deslizante 4 | 0,666 | 0,578–0,724 | **0,671** | 0,625 |
| Deslizante 5 | 0,675 | 0,579–0,750 | 0,665 | 0,687 |
| Deslizante 6 | **0,689** | 0,585–0,762 | 0,636 | 0,782 |
| Deslizante 7 | 0,608 | 0,539–0,705 | 0,632 | **0,889** |
| Deslizante 8 | 0,664 | 0,539–0,752 | 0,631 | 0,745 |
| Interlocutor 4 | 0,662 | 0,572–0,712 | 0,650 | 0,750 |

O retreino eleva, por exemplo, a média de F1 de deslizante 4 de **0,620 congelado** para **0,666 retreinado** e de deslizante 8 de **0,585** para **0,664**. Para interlocutor 4, a média é praticamente igual (**0,660** vs **0,662**). São comparações descritivas; os checkpoints e os efeitos individuais devem ser confrontados por ID, split, seed e política de ranking. Não se deve escolher o modelo de produção apenas pelo máximo externo de uma seed. Interlocutor 8 não possui retreino nesse conjunto.

## 8. Fontes do dataset, modelo anterior e leitura qualitativa

A ablação de fontes foi concluída (96 tarefas) e comparou cada exclusão com uma remoção aleatória equivalente em Ham/Scam. No F1 macro externo, a diferença ajustada exclusão menos controle foi **−0,0718** para TeleAntiFraud, **−0,1213** para TeleAntiFraud + Fraud-R1, **−0,0124** para Fraud-R1 e **+0,0372** para Rockenzo. Esses números não justificam excluir fontes automaticamente: a retirada de Rockenzo elevou F1 ajustado, mas teve diferença de recall Scam **−0,1388**. O estudo mede contribuição na presença das demais fontes e mistura efeitos de composição com o domínio externo.

O modelo v1 aplicado à nova validação teve F1 macro médio **0,482**, contra **0,647** dos novos finalistas. O PR-AUC médio subiu de **0,335** para **0,562** e os falsos positivos médios caíram de **2.321** para **990**; o recall Scam médio, porém, caiu de **0,732** para **0,606**. O ganho global é real nas métricas agregadas, mas vem com troca de sensibilidade em determinadas seeds e fontes.

Qualitativamente, há três fenômenos simultâneos: (a) evidências textuais específicas têm efeito maior que controles aleatórios; (b) o modelo usa sinais distribuídos e interativos, não uma frase única em todas as conversas; (c) o domínio externo e a seed alteram fortemente tanto as decisões quanto as explicações. A maior queda de logit ao remover um bloco não implica que o conteúdo seja uma pista válida de golpe: ele pode ser uma pista de fonte, estilo de escrita ou um artefato da codificação/neutralização.

## 9. Limites e próximos critérios de decisão

- O gráfico Top-k do piloto mede médias **condicionadas à elegibilidade**; o `n` diminui com k. Comparações entre representações devem usar interseção de IDs e, idealmente, mesma cobertura de mensagens originais.
- Blocos de tamanhos diferentes alteram mais de uma variável ao mesmo tempo: interlocutor, extensão do texto, sobreposição, número de unidades e entrada recodificada pelo BGE. Não há inferência causal isolada do “efeito interlocutor” a partir das barras e curvas atuais.
- A avaliação de palavras do piloto ainda não estava agregada; não se pode transferir automaticamente seus números do estudo canônico para janelas.
- O array contextual exaustivo segue parcial. As métricas dos modelos retreinados existem, mas a explicação retreinada populacional e a comparação pareada final congelado/retreinado ainda não foram publicadas.
- Algumas fontes externas só contêm uma classe. Recalls por classe são informativos; F1 macro e PR-AUC nesses recortes são indefinidos.

**Leitura recomendada para a decisão:** manter o canônico como referência; comparar congelado e retreinado **nos mesmos IDs**; relatar F1 macro, precisão/recall Scam, PR-AUC, FP/FN por fonte e classe; para explicabilidade, comparar comprehensiveness e sufficiency em cobertura equivalente, com TP/TN/FP/FN separados; repetir nas três seeds. Só então uma representação poderá ser defendida simultaneamente por desempenho externo, fidelidade, parcimônia e estabilidade.

## Proveniência

- Notebook e gráficos: `backend/notebooks/bge_v2.ipynb` e `backend/notebooks/build_bge_v2_notebook.py`.
- Snapshot local: `deliverables/bge_v2_cache_snapshot_2026-12-08/results` e `deliverables/bge_window_pilot_snapshot_2026-12-08/aggregates`.
- Código das definições: `backend/machine_learning/studies/hierarchical_perturbation.py`, `hierarchical_global.py`, `context_block_explainability.py` e `backend/machine_learning/bge_v2/window_pilot.py`.
- Headnode: `~/HorusEmbbedingPlusML/backend/experiment_results/bge_new_dataset/v1/results/transformer/studies/hierarchical_explainability/context_blocks/models/*/seed-*/metrics.json`; marcadores do array em `context_blocks/explanations`.
