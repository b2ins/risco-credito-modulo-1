# Risco de crédito: prever quem não paga o empréstimo

Pipeline do projeto avaliativo do Módulo 1 (SENAI), base **Opção A**. O código, os gráficos e as justificativas estão no notebook [`analise_risco_credito.ipynb`](analise_risco_credito.ipynb).

## Problema de negócio

Um banco precisa decidir, antes de liberar o crédito, se o cliente vai ficar inadimplente (`loan_status = 1`) ou vai pagar em dia (`loan_status = 0`).

Os dois erros não custam a mesma coisa:

- **Falso positivo:** o modelo trata um bom pagador como calote. O banco recusa o crédito e perde a margem.
- **Falso negativo:** o modelo trata um mau pagador como seguro. O banco libera o empréstimo e perde parte do principal.

Nesta análise a perda no calote foi fixada em **45% do valor do empréstimo** e a margem perdida numa recusa errada em **8%**. São premissas, não colunas da base. O custo é sempre medido no conjunto de teste, que preserva a proporção real da carteira.

## Resumo executivo

A base tem **32.581 contratos e 12 colunas**. **78,2%** pagam em dia e **21,8%** ficam inadimplentes. Um modelo que aprovasse todo mundo já teria 78% de acurácia e não protegeria o banco.

O calote sobe com a nota do empréstimo (cerca de 10% na nota A e acima de 90% na G), com a parcela da renda comprometida e com o aluguel. Cai quando a renda sobe: no quintil mais pobre a inadimplência passa de 40%; no mais rico fica perto de 9%. Idade e tamanho do histórico quase não se relacionam com o alvo, e repetem uma à outra.

A limpeza tirou **165 duplicatas** e **7 registros impossíveis** (idade de 123 ou 144 anos e tempo de emprego de 123 anos). O tempo de emprego faltante foi preenchido com a **mediana**, porque a distribuição continua assimétrica, e um indicador guarda o fato de o campo ter vindo vazio: esse grupo caloteia cerca de 32%, contra 22% de quem tem o dado. A taxa de juros, quase simétrica e organizada pela nota, foi preenchida com a **média da própria nota**. A cerca de Tukey não virou descarte: ela marcaria como outlier renda alta e idade acima de 40 anos, que são clientes reais. Só a cauda da renda, acima do percentil 99 do treino, foi limitada, para um valor extremo não dominar a distância do KNN.

A coluna nova é `comprometimento_renda = (loan_amnt / person_income) * 100`. Ela substitui `loan_percent_income`, que é a mesma razão arredondada (correlação 0,999).

O treino foi separado em 80/20 de forma estratificada. O balanceamento (subamostragem aleatória) e o `StandardScaler` ficaram só no treino. A árvore foi treinada sem escala.

| Configuração | F1 no teste | Falsos negativos | Falsos positivos | Custo no teste |
| --- | ---: | ---: | ---: | ---: |
| KNN com K = 7 | 0,67 | 323 | 768 | 1,79 milhão |
| Árvore com profundidade 5 | 0,76 | 321 | 389 | 1,60 milhão |

Os dois encontram quase os mesmos calotes. A árvore recusa cerca de metade dos bons clientes que o KNN recusaria. K = 3 e a árvore sem limite de profundidade decoram o treino: a árvore ilimitada chega a F1 1,00 no treino e cai para 0,66 no teste.

**Veredito:** colocar em produção a árvore de decisão com `max_depth = 5`, sem escalonamento. O KNN com K = 7 fica como comparação.

A árvore decide sobretudo pela nota (importância 0,38), pelo comprometimento da renda (0,33) e pela renda (0,15).

![Matrizes de confusão dos dois finalistas](figuras/07_matrizes_confusao.png)

## Dicionário de dados

Fonte original: [base de risco de crédito do enunciado](https://drive.google.com/file/d/1R4WCMc_56lv3fMaDalUBAz5jSxeZOcwI/view?usp=sharing). A cópia usada pelo notebook está em `data/credit_risk.csv`.

| Coluna | Papel no pipeline | Significado |
| --- | --- | --- |
| `person_age` | numérica, contínua | Idade do solicitante, em anos. |
| `person_income` | numérica, contínua | Renda anual. No modelo, valores acima do percentil 99 do treino são limitados a esse teto. |
| `person_home_ownership` | categórica nominal | Moradia: `RENT`, `MORTGAGE`, `OWN`, `OTHER`. Vira one-hot. |
| `person_emp_length` | numérica, contínua | Anos no emprego. Ausências preenchidas com a mediana do treino. |
| `loan_intent` | categórica nominal | Finalidade do crédito (educação, médico, pessoal, venture, reforma, consolidação de dívida). Vira one-hot. |
| `loan_grade` | categórica ordinal | Nota de A a G. Entra no modelo como 1 a 7, porque o calote cresce nessa ordem. |
| `loan_amnt` | numérica, contínua | Valor do empréstimo. |
| `loan_int_rate` | numérica, contínua | Taxa de juros. Ausências preenchidas com a média da mesma nota no treino. |
| `loan_status` | alvo | `0` paga em dia, `1` fica inadimplente. Não entra como variável preditora. |
| `loan_percent_income` | removida | Razão empréstimo/renda já pronta na base. Saiu depois da criação de `comprometimento_renda`, para não contar o mesmo eixo duas vezes no KNN. |
| `cb_person_default_on_file` | binária | Calote anterior no bureau: `Y` vira 1, `N` vira 0. |
| `cb_person_cred_hist_length` | numérica, contínua | Anos de histórico de crédito. |
| `comprometimento_renda` | numérica, criada | `(loan_amnt / person_income) * 100`, calculada com a renda original, antes do teto. |
| `emp_length_ausente` | binária, criada | `1` quando `person_emp_length` veio vazio. Guarda o sinal da ausência depois da imputação. |

## Como reproduzir

Na pasta do projeto:

```bash
pip install -r requirements.txt
jupyter notebook analise_risco_credito.ipynb
```

O notebook já foi executado e guarda as saídas. Para rodar de novo, o diretório de trabalho precisa ser esta pasta, porque o código lê `data/credit_risk.csv`. A semente aleatória é 42.

Os gráficos também estão em `figuras/` e a tabela de hiperparâmetros em `resultados/metricas_modelos.csv`.

## Roteiro para o vídeo (até 7 minutos)

A gravação precisa ser sua, com a tela do notebook. Uma leitura possível, na ordem das cinco perguntas do enunciado:

1. **Base e objetivo.** Mostre o título e a Fase 1. A base é a de risco de crédito. O alvo é `loan_status`: 1 para inadimplente, 0 para quem paga. O banco quer evitar liberar crédito para quem não paga, sem recusar à toa quem pagaria.
2. **O que a exploração mudou.** Mostre o gráfico de desbalanceamento (78% contra 22%), o de calote por nota e o mapa de correlação. Idade não separa o risco. Nota, juros e percentual da renda separam. A renda alta é o grupo mais seguro, então ela não pode ser jogada fora como outlier.
3. **Nulos e outliers.** Mostre a Fase 2. Emprego ausente usa mediana, porque a cauda é longa, e o indicador `emp_length_ausente` fica porque a ausência em si marca mais calote. Juros usam a média da nota, porque a taxa é simétrica e a nota define o preço. Sete linhas impossíveis saem. A cerca de Tukey não vira descarte. O teto de renda existe por causa do KNN; a árvore não precisaria dele. O scaler, na Fase 4, só entra no KNN, e a célula imprime a renda média em reais na árvore e média zero no KNN.
4. **Overfitting.** Mostre o gráfico de treino contra teste. K = 3 abre distância entre as duas curvas. A árvore com `max_depth = None` acerta 100% do treino e piora no teste. K = 7 e profundidade 5 são as escolhas: menor custo no teste, depois de descartar quem mais decorou o treino.
5. **Matriz e recomendação.** Mostre as duas matrizes. Os falsos negativos são 323 no KNN e 321 na árvore. Os falsos positivos são 768 e 389. O calote é o erro caro e está empatado; a árvore recusa bem menos cliente bom. A recomendação para a diretoria é a árvore com profundidade 5.

## Entrega

O enunciado pede dois links na tarefa do AVA, até **14/12/2026 às 22h**:

- repositório público no GitHub, com este notebook e este README;
- vídeo público no YouTube ou no Google Drive, em modo de leitura.

A data que vale é a do último commit. Depois de enviar os links, não faça outro commit: ele muda o carimbo da entrega.
