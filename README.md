Projeto: Imputação Supervisionada de Dados Faltantes
Este projeto utiliza o dataset "Adult Census Income" do Kaggle para demonstrar uma técnica avançada de pré-processamento de dados: a imputação de valores faltantes usando um modelo de machine learning supervisionado.

O objetivo principal não é prever a renda (income), mas sim preencher de forma inteligente os valores ausentes (?) na coluna native_country (nacionalidade), tratando a imputação como um problema de classificação.

📁 Dataset
Nome: Adult Census Income

Fonte: UCI / KaggleHub

Comando de Download: kagglehub.dataset_download("uciml/adult-census-income")

🎯 Metodologia e Pipeline do Projeto
O projeto é estruturado em um notebook Jupyter (ou similar) e segue as seguintes etapas:

1. Carga e Limpeza Inicial
Os dados são carregados usando kagglehub.

O caractere ? é identificado e convertido para NaN (valores nulos).

Os nomes das colunas são padronizados:

Espaços em branco no início/fim são removidos (ex: ' hours-per-week' -> 'hours-per-week').

Hifens (-) são substituídos por underscores (_) (ex: 'hours-per-week' -> 'hours_per_week').

Valores nulos em outras colunas (workclass, occupation) são preenchidos com a moda (o valor mais frequente), para que possam ser usadas como features no modelo.

2. Separação de Dados para Imputação
O DataFrame é dividido em dois conjuntos para treinar o modelo de imputação:

df_known: Contém todas as linhas onde native_country é conhecido. Este será usado para treinar nosso modelo.

df_unknown: Contém todas as linhas onde native_country é NaN. É aqui que faremos as previsões.

3. Análise Exploratória de Dados (EDA)
Antes de modelar, investigamos as features em df_known para entender quais variáveis podem ajudar a prever a nacionalidade. Focamos em simplificar o problema comparando "EUA" vs. "Não-EUA" devido ao extremo desbalanceamento dos dados.

Boxplots: Comparação da distribuição de age (idade) entre os grupos.

KDE Plots (Gráficos de Densidade): Comparação da distribuição de hours_per_week (horas por semana) entre os grupos.

Countplots (Gráficos de Contagem): Análise da proporção "EUA" vs. "Não-EUA" em diferentes níveis de education (educação).

4. Construção do Pipeline de Classificação
Um pipeline do scikit-learn é construído para automatizar o pré-processamento das features e o treinamento do modelo:

ColumnTransformer:

StandardScaler: Aplica padronização Z-score às colunas numéricas (age, fnlwgt, etc.).

OneHotEncoder: Aplica one-hot encoding às colunas categóricas (workclass, education, etc.).

RandomForestClassifier: O modelo de ensemble escolhido para realizar a classificação (prever o native_country).

5. Treinamento e Avaliação do Modelo de Imputação
O pipeline é treinado usando os dados de df_known.

Uma avaliação do modelo (usando train_test_split nos dados conhecidos) mostra que o modelo tem alta acurácia, mas é fortemente enviesado para prever United-States, devido ao desbalanceamento de 90% nos dados de treino.

Uma Matriz de Confusão simplificada (EUA vs. Não-EUA) é plotada para visualizar esse comportamento e confirmar o desempenho do modelo.

6. Imputação e Resultados
O pipeline completo é treinado com todos os dados de df_known.

O modelo treinado é usado para predict() as nacionalidades para o conjunto X_unknown.

Os valores NaN no DataFrame original são preenchidos com as previsões do modelo.

Um gráfico de barras "Antes vs. Depois" é gerado para visualizar o impacto da imputação na distribuição da coluna native_country.

📈 Visualizações-Chave
Matriz de Confusão (Simplificada): Avalia o desempenho do modelo de imputação na tarefa de classificar "EUA" vs. "Não-EUA".

Gráfico "Antes vs. Depois": Mostra a contagem dos 10 principais países no dataset antes e depois do preenchimento dos valores faltantes, destacando como a classe United-States absorveu a maioria dos valores imputados.

Plots de Análise Exploratória: (Boxplots, KDEs, Countplots) que justificam a relação entre features como age, education e hours_per_week e o alvo native_country.

⚙️ Como Executar
Certifique-se de ter o Python 3 e um ambiente Jupyter (Jupyter Notebook, VS Code, Google Colab) instalados.

Instale as bibliotecas necessárias:

Bash

pip install pandas numpy scikit-learn matplotlib seaborn kagglehub
Execute as células do notebook em ordem sequencial.

📚 Bibliotecas Utilizadas
kagglehub: Para download do dataset.

pandas: Para manipulação e limpeza dos dados.

numpy: Para operações numéricas e criação de colunas.

scikit-learn: Para criar o pipeline de pré-processamento e o modelo de RandomForest.

matplotlib & seaborn: Para visualização de dados (gráficos e matrizes).