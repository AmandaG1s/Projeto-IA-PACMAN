# Projeto-IA-PACMAN

**Aprendizado por Reforço: Pac-Man como MDP e Comparação de Agentes Profundos**

Repositório da dupla para as entregas da disciplina de Aprendizado por Reforço.

## Integrantes
* **Eric Rhaysllier Silva**
* **Amanda Gomes**

---

## O Problema

Ensinar um agente a jogar Pac-Man em um labirinto com paredes, pastilhas, pílulas de poder e fantasmas. O objetivo é coletar todas as pastilhas no menor número possível de passos sem ser capturado pelos fantasmas, aprendendo uma política $\pi(a \mid s)$ por tentativa e erro para maximizar o retorno acumulado descontado ($\gamma$).

O problema é formulado como um **Processo de Decisão de Markov (MDP)**.

---

## Modelagem Inicial (Desafio 1)

### Ambiente
* Labirinto em grade $7 \times 7$ com paredes e pastilhas.
* 1 fantasma com movimentação aleatória (ambiente estocástico).
* **Fim do episódio:** o Pac-Man é pego pelo fantasma ou coleta todas as pastilhas.

### Estado
* $s = (\text{posição do Pac-Man},\ \text{posição do fantasma},\ \text{pastilhas restantes})$.
* O estado satisfaz a propriedade de Markov, contendo toda a informação necessária para a tomada de decisão sem depender do histórico anterior.

### Ações
* **5 ações disponíveis:** `cima`, `baixo`, `esquerda`, `direita` e `parar`.
* Movimentos contra paredes mantêm o agente na mesma posição.

### Recompensas (Proposta Inicial)
* **Comer uma pastilha:** $+10$
* **Cada passo dado:** $-1$ (incentiva rotas curtas e eficientes)
* **Comer todas as pastilhas (vitória):** $+500$
* **Ser pego pelo fantasma (derrota):** $-500$

---

## Evolução do Ambiente e Experimentos (Desafios 02 e 03)

Para avaliar algoritmos de Aprendizado por Reforço Profundo (*Deep RL*), o ambiente foi expandido para um tabuleiro simétrico **$15 \times 15$** com túneis laterais, pílulas de poder, máscara de ações válidas, empilhamento de *frames* (*frame stacking*) e *reward shaping* baseado em distância real via busca em largura (BFS).

### Configuração do Cenário Padrão ($15 \times 15$)
* **Grade:** $15 \times 15$ células com túneis horizontais.
* **Fantasmas ativos:** 3 fantasmas.
* **Vidas:** 1 vida por episódio.
* **Limite de duração:** 600 passos máximos por partida.
* **Ações:** 4 ações (`cima`, `baixo`, `esquerda`, `direita`) com máscara de movimentos válidos.
* **Protocolo de treino e avaliação:** 5.700 episódios de treino por algoritmo e avaliação em 100 episódios sem exploração ($\epsilon = 0$ para DQN; modo determinístico para PPO), comparados a uma *baseline* aleatória (200 episódios).

### Algoritmos Avaliados
1. **Agente Aleatório (*Baseline*):** seleção uniforme entre ações válidas.
2. **DQN Padrão (*Off-Policy*):** rede convolucional para aproximação de $Q(s, a)$ com *Experience Replay* e rede-alvo (*Target Network*).
3. **Dueling Double DQN (*Off-Policy*):** arquitetura *Dueling* (separando valor de estado $V(s)$ e vantagem $A(s, a)$) combinada com atualização *Double DQN* para reduzir a superestimação dos valores $Q$.
4. **PPO + GAE (*On-Policy*):** arquitetura Ator-Crítico treinada com *Proximal Policy Optimization* (corte de razão $\epsilon = 0{,}2$, controle de divergência KL e bônus de entropia) e *Generalized Advantage Estimation* ($\text{GAE}$).

---

## Resultados Comparativos ($15 \times 15$)

| Algoritmo | Paradigma | Recompensa Média | Pontos Médios | Passos Médios | Taxa de Vitória |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Aleatório (*Baseline*)** | — | $-3{,}14$ | $140{,}3$ | $46{,}0$ | $0{,}0\%$ |
| **PPO + GAE** | *On-Policy* | $61{,}81$ | $1.115{,}5$ | $132{,}1$ | $0{,}0\%$ |
| **DQN Padrão** | *Off-Policy* | $121{,}17$ | $1.580{,}4$ | — | $43{,}0\%$ |
| **Dueling Double DQN** | *Off-Policy* | **$156{,}51$** | **$2.406{,}1$** | — | **$49{,}0\%$** |

### Principais Observações no Cenário $15 \times 15$
* **Superioridade *Off-Policy* na conclusão do mapa:** apenas os agentes baseados em *Replay Buffer* venceram partidas (**$49{,}0\%$** para o Dueling Double DQN e **$43{,}0\%$** para o DQN Padrão), pois conseguem armazenar e reamostrar dezenas de vezes as transições raras de captura das últimas pastilhas.
* **Ganho do Dueling + Double DQN:** a separação entre $V(s)$ e $A(s, a)$ aliada à redução de superestimação elevou a taxa de vitória em **$+6{,}0$ pontos percentuais** e a pontuação média em **$+825{,}7$ pontos** em relação ao DQN Padrão.
* **Comportamento conservador do PPO + GAE:** o PPO aumentou a pontuação média em **$7{,}95\times$** ($1.115{,}5$ vs. $140{,}3$) e quase triplicou a sobrevivência ($132{,}1$ vs. $46{,}0$ passos) frente ao aleatório, mas terminou com **$0{,}0\%$** de vitórias. Por ser *on-policy* (descartando os lotes após cada atualização), o agente aprendeu a evitar fantasmas e acumular pontos intermediários, mas evitou arriscar cantos e becos para limpar as pastilhas finais.

---

## Estudo Complementar com PPO + GAE: Forçando Vitórias ($9 \times 9$)

Para investigar se o desempenho de $0{,}0\%$ de vitórias do PPO decorria de uma limitação estrutural do algoritmo ou da combinação entre horizonte longo e recompensa terminal esparsa na grade $15 \times 15$, foram conduzidos experimentos isolados:

1. **Ajustes no $15 \times 15$:** aumento da entropia ($0{,}03$), ampliação do horizonte máximo para $900$ passos, configuração com $2$ vidas e $2$ fantasmas, e *reward shaping* agressivo (`R_VITORIA = 250.0`, `R_LIMPAR_PASTILHA = 2.0`, `R_APROXIMAR = 0.15`). A pontuação média subiu para **$1.451{,}5$** (modo determinístico) e **$1.325{,}8$** (modo estocástico), porém a taxa de vitória permaneceu em **$0{,}0\%$**.
2. **Validação em Grade Reduzida ($9 \times 9$):** o labirinto foi reduzido para uma grade simétrica **$9 \times 9$** mantendo túneis laterais e pílulas de poder, com $1$ fantasma, $2$ vidas, `max_passos = 300`, lotes de $1.024$ passos e $1.500$ episódios de treino ($265\text{ s}$).

### Resultados no Cenário Reduzido ($9 \times 9$ — 100 episódios de avaliação)

| Modo de Avaliação | Recompensa Média | Pontos Médios | Passos Médios | Taxa de Vitória |
| :--- | :---: | :---: | :---: | :---: |
| **PPO Determinístico (`argmax`)** | **$140{,}73$** | $629{,}2$ | **$107{,}8$** | **$26{,}0\%$** |
| **PPO Estocástico (amostragem)** | **$144{,}04$** | **$706{,}1$** | $97{,}2$ | **$23{,}0\%$** |
| **Aleatório (*Baseline*)** | $27{,}33$ | $300{,}0$ | $74{,}8$ | $0{,}5\%$ |

---

## Conclusão Geral

* **Cenários amplos com recompensa terminal esparsa ($15 \times 15$):** métodos *off-policy* com *Experience Replay* (**Dueling Double DQN** e **DQN Padrão**) são mais eficazes para concluir o objetivo completo, pois reutilizam trajetórias raras de sucesso ao longo do treinamento.
* **Horizontes compatíveis com treino *on-policy* ($9 \times 9$):** quando o espaço de estados e o horizonte de exploração são reduzidos, o **PPO + GAE** consolida rotas completas de limpeza e atinge **$26{,}0\%$** de taxa de vitória, comprovando sua capacidade de aprendizado no ambiente.
