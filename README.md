<div align="center">

# 🟡 Projeto-IA-PACMAN

**Aprendizado por Reforço: Pac-Man como MDP e Comparação de Agentes Profundos**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20RL-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Reinforcement Learning](https://img.shields.io/badge/RL-MDP%20%7C%20DQN%20%7C%20PPO-0EA5E9?style=for-the-badge)

*Repositório da dupla para as entregas da disciplina de Aprendizado por Reforço.*

**Integrantes:** Eric Rhaysllier Silva • Amanda Gomes

</div>

---

## 🎯 O Problema

Ensinar um agente autônomo a jogar **Pac-Man** em um labirinto com paredes, pastilhas, pílulas de poder e fantasmas. O objetivo é coletar todas as pastilhas no menor número possível de passos sem ser capturado, aprendendo uma política `π(a | s)` por tentativa e erro para maximizar o retorno acumulado descontado (`γ`).

O problema é formalizado como um **Processo de Decisão de Markov (MDP)**.

---

## 🧩 Modelagem Inicial (Desafio 1)

| Componente | Especificação |
| :--- | :--- |
| **Ambiente** | Labirinto em grade `7×7` com paredes, pastilhas e 1 fantasma com movimentação aleatória (ambiente estocástico). |
| **Fim do Episódio** | O Pac-Man é capturado pelo fantasma ou coleta todas as pastilhas do mapa. |
| **Estado (`s`)** | `s = (posição do Pac-Man, posição do fantasma, pastilhas restantes)` — representação markoviana completa. |
| **Ações (`A`)** | **5 ações:** `cima`, `baixo`, `esquerda`, `direita` e `parar` (colisões com paredes mantêm a posição). |

### Recompensas Iniciais
* 🟡 **Comer uma pastilha:** `+10`
* ⏱️ **Cada passo dado:** `-1` *(incentiva rotas curtas e eficientes)*
* 🏆 **Comer todas as pastilhas (vitória):** `+500`
* 👻 **Ser pego pelo fantasma (derrota):** `-500`

---

## 🔬 Evolução do Ambiente e Experimentos (Desafios 02 e 03)

Para comparar algoritmos de **Aprendizado por Reforço Profundo (Deep RL)**, o ambiente foi expandido para uma grade simétrica `15×15` com túneis laterais, pílulas de poder, máscara de ações válidas, empilhamento de *frames* (*frame stacking*) e *reward shaping* guiado por distância real via busca em largura (BFS).

### Configuração do Cenário Padrão (`15×15`)
* **Dimensão da grade:** `15×15` células com túneis horizontais
* **Inimigos e vidas:** `3` fantasmas ativos e `1` vida por episódio
* **Duração máxima:** `600` passos por partida
* **Espaço de ações:** `4` direções (`cima`, `baixo`, `esquerda`, `direita`) com máscara de movimentos válidos
* **Protocolo experimental:** `5.700` episódios de treino por agente e avaliação em `100` episódios sem exploração (`ε = 0` no DQN; modo determinístico no PPO), comparados a uma *baseline* aleatória (`200` episódios)

### Algoritmos Comparados
1. **Agente Aleatório (*Baseline*):** escolhe uniformemente entre as ações válidas.
2. **DQN Padrão (*Off-Policy*):** rede convolucional para estimar `Q(s, a)` com *Experience Replay* e *Target Network*.
3. **Dueling Double DQN (*Off-Policy*):** separa valor de estado `V(s)` e vantagem `A(s, a)` (*Dueling*), combinados à atualização *Double DQN* para reduzir a superestimação dos valores `Q`.
4. **PPO + GAE (*On-Policy*):** arquitetura Ator-Crítico treinada com *Proximal Policy Optimization* (`clip = 0.2`, controle de KL e entropia) e *Generalized Advantage Estimation* (`GAE`).

---

## 📊 Resultados Comparativos (`15×15`)

| Algoritmo | Paradigma | Recompensa Média | Pontos Médios | Passos Médios | Taxa de Vitória |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Aleatório (*Baseline*)** | — | `-3,14` | `140,3` | `46,0` | **0,0%** |
| **PPO + GAE** | *On-Policy* | `61,81` | `1.115,5` | `132,1` | **0,0%** |
| **DQN Padrão** | *Off-Policy* | `121,17` | `1.580,4` | — | **43,0%** |
| **Dueling Double DQN** | *Off-Policy* | **`156,51`** | **`2.406,1`** | — | **49,0%** |

### Destaques no Cenário `15×15`
* **Vantagem do *Replay Buffer* (*Off-Policy*):** apenas **Dueling Double DQN (`49,0%`)** e **DQN Padrão (`43,0%`)** venceram partidas, pois armazenam e reamostram dezenas de vezes as transições raras de limpeza das últimas pastilhas.
* **Ganho do Dueling + Double DQN:** elevou a taxa de vitória em **`+6,0` p.p.** e a pontuação média em **`+825,7` pontos** sobre o DQN Padrão.
* **Comportamento conservador do PPO + GAE:** multiplicou a pontuação por **`7,95×`** (`1.115,5` vs. `140,3`) e quase triplicou a sobrevivência (`132,1` vs. `46,0` passos), mas terminou com **`0,0%`** de vitórias — por descartar lotes após cada atualização (*on-policy*), evitou arriscar cantos e becos na reta final.

---

## 🧪 Estudo Complementar com PPO + GAE: Validação na Grade `9×9`

Para verificar se o `0,0%` de vitórias do PPO decorria da combinação entre horizonte longo e recompensa terminal esparsa no `15×15`, realizamos duas etapas adicionais:

1. **Ajustes no `15×15`:** aumento da entropia (`0.03`), horizonte de `900` passos, `2` vidas, `2` fantasmas e reforço de recompensa (`R_VITORIA = 250.0`, `R_LIMPAR_PASTILHA = 2.0`, `R_APROXIMAR = 0.15`). A pontuação subiu para `1.451,5` (determinístico) e `1.325,8` (estocástico), mantendo `0,0%` de vitórias.
2. **Validação em Grade Reduzida (`9×9`):** tabuleiro simétrico `9×9` com `1` fantasma, `2` vidas, `max_passos = 300`, lotes de `1.024` passos e `1.500` episódios de treino (`265 s`).

### Resultados no Cenário Reduzido (`9×9` — 100 episódios de avaliação)

| Modo de Avaliação | Recompensa Média | Pontos Médios | Passos Médios | Taxa de Vitória |
| :--- | :---: | :---: | :---: | :---: |
| **PPO Determinístico (`argmax`)** | `140,73` | `629,2` | `107,8` | **26,0%** |
| **PPO Estocástico (amostragem)** | **`144,04`** | **`706,1`** | `97,2` | **23,0%** |
| **Aleatório (*Baseline*)** | `27,33` | `300,0` | `74,8` | **0,5%** |

---

## ✅ Conclusão Geral

* **Mapas amplos com recompensa terminal esparsa (`15×15`):** algoritmos *off-policy* com *Experience Replay* (**Dueling Double DQN** e **DQN Padrão**) superam o PPO ao reaproveitar trajetórias raras de fechamento do labirinto.
* **Horizontes compatíveis com treino *on-policy* (`9×9`):** ao reduzir o espaço de estados e o horizonte de decisão, o **PPO + GAE** consolida rotas completas de limpeza e atinge **`26,0%`** de taxa de vitória, comprovando sua capacidade de aprendizado no ambiente.
