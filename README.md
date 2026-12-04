# Antes de usar

Este codigo foi quase todo realizado atraves de LLMs. O codigo foi revisto pelo autor original, mas devido as multiplas versoes, podem ainda haver funcoes obsoletas/nao utilizadas.

Para testar o codigo utiliza o `menu.py`. Numa primeira execucao nao devem ser corridos os volumes todos, o 25x tem um tempo de execucao bastante elevado.

Se pretendes utilizar este codigo recomendo que analises a dissertacao como um todo, mas no minimo os resultados e as conclusoes devem ser lidas.

O codigo como esta ira ocupar por volta de **16.2 GB** de espaco no disco apos uma execucao completa.

---

## Recomendações para reutilização do trabalho

Se pretendes utilizar este trabalho como inspiracao para o teu proprio benchmark do genero, serve lembrar que:

- A escolha do sistema de base de dados é extremamente importante, procura um que ofereça bastante flexibilidade e não seja focado no desempenho (o importante é a flexibilidade de aplicares as técnicas de particionamento e indexação que quiseres, sem estar limitado).
- Seria interessante faser uma análise de resultados completamente faseada, eu deixei os meus relatorios experimentais antigos (apesar da escrita ter sido feita toda com LLMs, a implementação ter sido alterada completamente, e apresentar múltiplos erros de interpretação), para demonstrar uma análise de dados mais compreensiva dos resultados.
- Seria interessante adicionar uma nova fase com o fator lago de dados. Este fator seria para efetuar uma análise de dados para diferentes lagos, ou seja, um lago teria um workload de um unico genero de queries, outro teria os dados extremamente desbalanceados, etc.

## Interpretação dos resultados

Se pretendes tirar conclusões deste benchmark para construir um lago de dados, serve relembrar que o mais importante é fazer uma análise profunda do lago, dos dados que vai ter, do workload aplicado. Esta análise irá demonstrar-se extremamente útil para a escolha das técnicas a ser aplicadas.

falar da arquitetura

![alt text](https://github.com/Alexmartins01/DataLakes/blob/main/arquitetura.png "Arquitetura")
