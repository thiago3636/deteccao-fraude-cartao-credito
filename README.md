# Detecção de Fraude em Cartão de Crédito

Projeto de classificação para identificar transações fraudulentas em uma base real de cartões de crédito, cobrindo o pipeline completo: exploração, tratamento do desbalanceamento, comparação de modelos pelas métricas certas, ajuste do limiar de decisão e explicação das previsões com SHAP.

**Notebook:** [`deteccao_fraude_cartao.ipynb`](deteccao_fraude_cartao.ipynb) — executado do início ao fim, com todas as saídas salvas.

## Resultado principal

| Modelo final | Limiar | Recall | Precisão | F1 | PR-AUC | Fraudes detectadas | Falsos alarmes |
|---|---|---|---|---|---|---|---|
| XGBoost (`max_depth=4`, `scale_pos_weight≈598`) | 0,3 | **0,81** | 0,72 | 0,76 | 0,81 | 77 de 95 | 30 em 56.651 |

*Conjunto de teste (20% da base, nunca usado em treino ou ajuste).*

---

## 1. O problema e por que o desbalanceamento muda a forma de avaliar

A base tem **284.807 transações** de cartões europeus (setembro/2013), e só **492 (0,17%)** são fraude. As variáveis `V1`–`V28` foram transformadas por PCA para proteger a privacidade; `Time` marca o momento, `Amount` o valor e `Class` a resposta (1 = fraude).

Com essa proporção, um modelo que responde "não é fraude" para tudo tem **99,83% de acurácia** e não detecta nenhuma fraude. Por isso a acurácia foi descartada como critério, e a avaliação usa:

- **Recall da classe fraude:** quantas fraudes reais o modelo encontrou;
- **Precisão da classe fraude:** das transações sinalizadas, quantas eram de fato fraude;
- **F1:** equilíbrio entre as duas;
- **PR-AUC (Average Precision):** resume a curva Precisão-Recall sem depender do limiar.

## 2. Preparação dos dados

- **Base lida direto do link** (`pd.read_csv(URL)`), sem arquivo no repositório (ultrapassa o limite de 100 MB do GitHub).
- Sem valores ausentes. **1.081 linhas duplicadas removidas**, para evitar a mesma transação no treino e no teste.
- **Novas variáveis:** `Amount_log = log(1 + Amount)`, que reduz a assimetria do valor, e `Hour`, a hora aproximada do dia derivada de `Time`. Na exploração, 25% das fraudes ocorrem entre 0h e 6h, contra 8% das transações normais.
- **Divisão estratificada 60/20/20** (treino / validação / teste), mantendo 0,17% de fraude em cada parte.
- **`StandardScaler` dentro de `Pipeline`**, ajustado apenas no treino.

## 3. Comparação entre os modelos

Validação, limiar padrão 0,5:

| Modelo | Recall | Precisão | F1 | ROC-AUC | PR-AUC | Falsos alarmes |
|---|---|---|---|---|---|---|
| Regressão Logística (baseline) | 0,681 | 0,877 | 0,767 | 0,977 | 0,797 | 9 |
| Regressão Logística (`class_weight="balanced"`) | 0,915 | 0,053 | 0,100 | **0,983** | 0,790 | 1.545 |
| Random Forest (`class_weight="balanced"`) | 0,851 | 0,889 | 0,870 | 0,953 | 0,872 | 10 |
| XGBoost (`scale_pos_weight`) | 0,862 | **0,921** | **0,890** | 0,973 | **0,886** | 7 |

**Leitura:** a Regressão Logística *balanced* tem a **maior ROC-AUC** e o **pior F1**. Com tantos negativos, a curva ROC esconde os falsos positivos. Por isso a **curva Precisão-Recall** e a PR-AUC orientaram a escolha.

![Curvas ROC e Precisão-Recall](imagens/curvas_roc_pr.png)

### Ajuste de hiperparâmetros (GridSearchCV, validação cruzada estratificada de 3 folds, escolha pelo recall)

- **Regressão Logística em Pipeline:** melhor `C=0.01`, `class_weight={0:1, 1:50}`. Recall de 0,89 na validação, mas precisão de 0,51 (81 falsos alarmes).
- **XGBoost:** melhor `max_depth=4`, `scale_pos_weight≈598`. Recall médio de 0,82 na validação cruzada, com precisão de 0,85.

## 4. Limiar de decisão

O limiar foi escolhido **na validação**, por uma regra explícita: **maior recall mantendo precisão de pelo menos 70%**. A regra confirmou **0,3**.

| Limiar (validação) | Recall | Precisão | Fraudes detectadas | Falsos alarmes |
|---|---|---|---|---|
| 0,5 | 0,872 | 0,845 | 82 | 15 |
| **0,3** | **0,883** | 0,735 | 83 | 30 |
| 0,2 | 0,883 | 0,601 | 83 | 55 |
| 0,05 | 0,894 | 0,306 | 84 | 191 |

Abaixo de 0,3 o recall quase não sobe e os falsos alarmes crescem rápido. No teste, o limiar 0,3 detectou 77 fraudes contra 76 com 0,5.

![Efeito do limiar](imagens/limiar_decisao.png)
![Matriz de confusão](imagens/matriz_confusao.png)

## 5. O que o SHAP mostrou

![SHAP summary](imagens/shap_summary.png)

- **`V14`** é a variável mais influente: valores **baixos** puxam a previsão fortemente para fraude.
- Em seguida vêm **`V4`** (valores altos → fraude), **`V12`** e **`V10`** (valores baixos → fraude) e **`V11`** (valores altos → fraude), o mesmo grupo que se destacou nas correlações da exploração.
- `Hour` tem efeito pequeno e `Amount_log` quase nenhum: **o valor da transação, sozinho, diz pouco sobre fraude** nesta base.
- O gráfico *waterfall* (no notebook) explica uma transação individual, mostrando quanto cada variável contribuiu para a sinalização.

## 6. Undersampling vs. oversampling

Validação, limiar 0,3:

| Estratégia (XGBoost) | Recall | Precisão | PR-AUC | Falsos alarmes |
|---|---|---|---|---|
| Pesos de classe (`scale_pos_weight`) | 0,883 | **0,735** | **0,882** | **30** |
| Undersampling 1:1 | 0,926 | 0,024 | 0,558 | 3.534 |
| Oversampling SMOTE (10%) | 0,872 | 0,607 | 0,871 | 53 |

O undersampling descarta quase toda a base normal e gera milhares de alarmes falsos. O SMOTE é muito superior a ele, mas **ponderar as classes** foi a melhor opção nesta base. A reamostragem foi aplicada dentro do `Pipeline` do `imbalanced-learn`, somente no treino.

## 7. O que mudou em relação ao que a Expert fez

| Ponto | Roteiro do desafio | O que foi feito aqui |
|---|---|---|
| Duplicatas | Não mencionadas | 1.081 removidas antes da divisão |
| Divisão dos dados | Treino / teste com `stratify` | Treino / **validação** / teste: limiar e comparações na validação, teste usado uma única vez |
| Limiar | Reduzir de 0,5 para 0,3 | 0,3 **confirmado por regra explícita** (maior recall com precisão ≥ 70%) e tabela completa de 0,05 a 0,95 |
| Métrica de escolha | Relatório, curva ROC e curva Precisão-Recall | Mesmas curvas, com **PR-AUC** como métrica-resumo e evidência de que a ROC-AUC engana nesta base |
| GridSearchCV | Pipeline escolhido pelo recall | Aplicado à Regressão Logística **e ao XGBoost**, registrando também precisão, F1 e PR-AUC para expor o custo da escolha |
| Variáveis | Originais | `Amount_log` e `Hour` |
| Desbalanceamento | Pesos de classe | Pesos de classe **vs. undersampling vs. SMOTE** |
| SHAP | Mostrar o que pesou nas decisões | Visão global (*summary*) **e individual** (*waterfall*) |

## 8. Limitações

- Com ~95 fraudes por conjunto, cada fraude representa cerca de 1 ponto percentual de recall. O recall caiu de 0,88 na validação para 0,81 no teste, variação esperada com amostras tão pequenas.
- As variáveis PCA impedem interpretar **o que** V14 ou V4 representam no negócio, apenas **quanto** pesam.
- A divisão é aleatória. Em produção, o correto seria uma divisão temporal (treinar no passado, testar no futuro).

## Como executar

1. Abra o notebook no [Google Colab](https://colab.research.google.com/) (Arquivo → Fazer upload de notebook) ou localmente.
2. Se necessário, rode `!pip install -q shap imbalanced-learn xgboost`.
3. **Ambiente de execução → Executar tudo.** A base é baixada automaticamente do link. Tempo aproximado: 3 a 5 minutos.

Dependências: [`requirements.txt`](requirements.txt).

## Estrutura

```
├── deteccao_fraude_cartao.ipynb   # notebook completo, com saídas
├── imagens/                       # gráficos usados neste README
├── requirements.txt
└── README.md
```

**Base de dados:** https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
