# Problemas

## Problema 1: Data skipping nulo no SOP

O SOP foi implementado para particionar por _bloco_sop e ano, mas o mecanismo de data skipping do benchmark está a estimar o pruning com base nas colunas de partição que aparecem no WHERE das queries. As queries usam filtros em mes, regiao, estado, categoria — nenhuma delas filtra por _bloco_sop, que é a coluna de partição do SOP. Por isso o benchmark reporta 0% de skipping — tecnicamente correcto, porque o DuckDB não consegue fazer pruning por _bloco_sop quando a query filtra por regiao.
O skipping do SOP funciona de forma diferente: não é partition pruning por nome de coluna, mas sim leitura seletiva de blocos com base no union vector. Para medir correctamente, precisas de implementar no benchmark uma função que consulta o union_vectors.json, verifica quais blocos têm o bit relevante a 0 para cada query, e só lê esses blocos. O benchmark actual não faz isso.

## Problema 2: Latência acima do esperado

O SOP tem 12 ficheiros mas latências acima do P3 (9 ficheiros) e semelhantes ao P1 (36 ficheiros). Isto acontece porque os blocos SOP foram criados por similaridade de vector de bits, o que distribui os dados de forma irregular — alguns blocos ficam muito maiores que outros, e as queries têm de varrer blocos completos sem conseguir fazer row group skipping eficiente dentro do bloco.
O que isto significa para a dissertação
Paradoxalmente, este resultado é academicamente interessante e honesto. O SOP na implementação actual não está a realizar o seu potencial porque o benchmark não usa o mecanismo de union vectors. Tens duas opções:
A primeira é corrigir o benchmark para implementar o lookup de union vectors — o SOP lê apenas os blocos onde o union vector tem o bit relevante a 1. Isto daria resultados muito melhores e seria a comparação correcta.
A segunda é manter os resultados actuais e documentar na dissertação que a eficácia do SOP depende criticamente da integração entre o motor de consulta e os metadados de union vectors — o que é uma conclusão válida e alinhada com o artigo original que refere que o SOP requer um motor de consulta que suporte este mecanismo.
Queres que corrija o benchmark para implementar o lookup de union vectors do SOP correctamente, ou preferes documentar esta limitação na dissertação e avançar?
