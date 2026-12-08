# 🍷 Classificação da Qualidade de Vinhos com Machine Learning

> **Problema:** a qualidade de um vinho é definida por avaliação sensorial de especialistas — um processo subjetivo, demorado e difícil de escalar.
>
> **O que fiz:** pipeline completo em Python (EDA, tratamento de outliers, pré-processamento sem *data leakage*, validação cruzada) comparando 3 modelos de classificação com foco em F1 e Recall, por causa do desbalanceamento das classes.
>
> **Resultado:** o **Random Forest** foi o modelo escolhido, com **F1 de 0,68**, **precision de 0,74** e **ROC-AUC de 0,91** na classe de alta qualidade. **Teor alcoólico, ácido cítrico e sulfatos** foram as variáveis que mais pesaram na previsão.

**Tech Challenge — Fase 2 · Pós-Tech em Data Analytics (FIAP)** · Python · scikit-learn · pandas

---

## 📋 Sumário

- [Contexto](#-contexto)
- [Dataset](#-dataset)
- [Metodologia](#-metodologia)
- [Resultados](#-resultados)
- [Leitura para o negócio](#-leitura-para-o-negócio)
- [Próximos passos e limitações](#-próximos-passos-e-limitações)
- [Estrutura do projeto](#-estrutura-do-projeto)
- [Como executar](#-como-executar)
- [Autoria](#-autoria)

---

## 🎯 Contexto

A indústria vitivinícola classifica vinhos com base em avaliações sensoriais. Este projeto testa se características físico-químicas mensuráveis bastam para prever automaticamente se um vinho é de **alta qualidade** (`quality >= 7` → classe `1`) ou de **baixa/média qualidade** (`quality < 7` → classe `0`), apoiando a triagem de lotes e a tomada de decisão na produção.

---

## 📦 Dataset

- **Arquivo:** `data/WineQT.csv` — versão do Kaggle da base *Wine Quality* (vinho tinto) da UCI
- **Tamanho:** 1.143 amostras e 11 variáveis físico-químicas (acidez, açúcar residual, cloretos, dióxido de enxofre, densidade, pH, sulfatos e teor alcoólico)
- **Desbalanceamento:** apenas **13,9%** das amostras (159) são de alta qualidade — por isso a acurácia isolada não serve como métrica principal
- A coluna `Id` é removida antes da modelagem

---

## 🔬 Metodologia

1. **Inspeção dos dados:** tipos, valores nulos e estatísticas descritivas
2. **Variável alvo binária:** `high_quality` criada a partir da nota `quality`
3. **Análise exploratória:** distribuições, boxplots por classe e matriz de correlação
4. **Outliers:** identificados pelo método IQR e **mantidos**, por representarem variações reais do processo produtivo
5. **Treino/teste:** divisão 80/20 estratificada (229 amostras de teste, 32 de alta qualidade)
6. **Pré-processamento:** `StandardScaler` dentro de um `Pipeline` do scikit-learn, evitando vazamento de dados
7. **Modelagem:** Regressão Logística (baseline, `class_weight="balanced"`), Random Forest (300 árvores, balanceado) e Gradient Boosting (200 estimadores, `learning_rate=0.05`), com **validação cruzada de 5 folds** pelo F1
8. **Avaliação:** métricas no conjunto de teste, matrizes de confusão, curvas ROC e importância das variáveis

---

## 📊 Resultados

Métricas no conjunto de teste, para a classe de **alta qualidade**:

| Modelo | Acurácia | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Regressão Logística | 0,799 | 0,379 | **0,688** | 0,489 | 0,850 |
| **Random Forest** ✅ | **0,917** | **0,741** | 0,625 | **0,678** | **0,908** |
| Gradient Boosting | 0,900 | 0,680 | 0,531 | 0,596 | 0,872 |

![Comparação de métricas entre os modelos](results/results/comparacao_metricas_modelos.png)

**Por que o Random Forest?** A Regressão Logística encontra mais vinhos de alta qualidade (maior recall), mas erra em 6 de cada 10 vinhos que aponta como "alta qualidade" — o que tira a confiança na recomendação. O Random Forest teve o melhor equilíbrio: maior F1, maior precision e maior ROC-AUC.

### Variáveis mais importantes (Random Forest)

| # | Variável | Importância |
|---|---|---|
| 1 | Teor alcoólico (`alcohol`) | 22,3% |
| 2 | Ácido cítrico (`citric acid`) | 14,7% |
| 3 | Sulfatos (`sulphates`) | 14,3% |
| 4 | Acidez volátil (`volatile acidity`) | 11,3% |

![Importância das variáveis no Random Forest](results/results/importancia_variaveis_random_forest.png)

---

## 💡 Leitura para o negócio

- Com o Random Forest, **3 de cada 4 vinhos** apontados como alta qualidade realmente são — o modelo serve como **triagem** antes da avaliação sensorial, sem substituí-la.
- Quatro variáveis explicam cerca de **60%** da decisão do modelo: teor alcoólico, ácido cítrico, sulfatos e acidez volátil. São pontos de controle a monitorar no processo produtivo.
- O modelo ainda deixa passar parte dos vinhos de alta qualidade (recall de 0,63), por isso ele apoia — e não substitui — a decisão do especialista.

📄 O relatório executivo completo está em [`relatorio executivo/`](relatorio%20executivo/).

---

## 🔭 Próximos passos e limitações

- **Ajustar o limiar de decisão** do Random Forest para aumentar o recall, se o objetivo for não perder vinhos de alta qualidade
- **Otimizar hiperparâmetros** (GridSearchCV ou RandomizedSearchCV)
- **Testar a base de vinhos brancos** e verificar se os mesmos fatores se mantêm
- **Limitação:** a base é pequena (1.143 amostras, 32 de alta qualidade no teste), então as métricas podem variar com outra divisão de treino e teste

---

## 📁 Estrutura do projeto

```
Wine-quality-classification-desafio/
├── data/
│   └── WineQT.csv                 # Base de dados original
├── notebooks/
│   └── Tech_Challenge_Vinho.ipynb # Notebook com análises e resultados
├── relatorio executivo/           # Relatório executivo em PDF
├── results/results/               # Gráficos e tabelas gerados pelo pipeline
├── src/
│   ├── data_loader.py             # Carregamento, validação e pré-processamento
│   ├── eda.py                     # Análise exploratória e visualizações
│   ├── train.py                   # Treino, validação cruzada e persistência
│   ├── evaluate.py                # Métricas, matrizes, curvas ROC e importância
│   └── pipeline.py                # Orquestrador do fluxo completo (CLI)
├── requirements.txt
└── README.md
```

> Os modelos treinados (`.pkl`) são gerados na pasta `models/` ao executar o pipeline e não são versionados no repositório.

---

## 🚀 Como executar

```bash
pip install -r requirements.txt

# Pipeline completo (com EDA)
python src/pipeline.py --data_path data/WineQT.csv

# Sem os gráficos exploratórios / sem salvar os modelos
python src/pipeline.py --data_path data/WineQT.csv --skip_eda --no_save
```

Ou abra `notebooks/Tech_Challenge_Vinho.ipynb` no Jupyter ou no Google Colab e execute as células em sequência.

**Tecnologias:** Python · pandas 2.2 · NumPy 1.26 · scikit-learn 1.5 · Matplotlib 3.9 · Seaborn 0.13

---

## 👤 Autoria

**Ana Paula Machado Condessa** — Analista de Dados em formação (Pós-Tech em Data Analytics, FIAP)  
[LinkedIn](https://www.linkedin.com/in/anapaulacondessa/) · [GitHub](https://github.com/apcondessa)

Projeto desenvolvido em grupo (Grupo 50) no Tech Challenge da FIAP, com Pedro Alves, Lucas Cruz, João Vicente da Silveira e Jhennifer Freitas.

**Minha participação:** todo o pipeline em Python, a modelagem e a avaliação dos modelos, os relatórios e as análises, além da revisão e publicação no GitHub.
