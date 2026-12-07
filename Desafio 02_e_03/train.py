import argparse
import os
import time

from agents.dqn_agent import AgentConfig, DQNAgent
from env.pacman_env import EnvConfig, PacManGridEnv
from utils.metrics import save_metrics_csv, save_summary
from utils.trainer import evaluate_agent, train_agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treino e avaliação modularizada de DQN Padrão e Dueling Double DQN no Pac-Man."
    )
    parser.add_argument(
        "--algoritmo",
        type=str,
        default="dueling_ddqn",
        choices=["dqn", "dueling_ddqn"],
        help="Variante do agente: 'dqn' (DQN Padrão) ou 'dueling_ddqn' (Dueling Double DQN).",
    )
    parser.add_argument("--grid", type=int, default=15, help="Tamanho da grade (ex.: 9, 15).")
    parser.add_argument("--fantasmas", type=int, default=2, help="Quantidade de fantasmas.")
    parser.add_argument("--vidas", type=int, default=1, help="Vidas iniciais por episódio.")
    parser.add_argument("--max-passos", type=int, default=600, help="Limite de passos por episódio.")
    parser.add_argument("--episodios", type=int, default=5700, help="Número de episódios de treino.")
    parser.add_argument("--eval-episodios", type=int, default=100, help="Episódios de avaliação.")
    parser.add_argument("--seed", type=int, default=42, help="Seed base para reprodutibilidade.")
    parser.add_argument("--pasta", type=str, default="resultados", help="Pasta de saída.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = os.path.join(args.pasta, args.algoritmo)
    os.makedirs(out_dir, exist_ok=True)

    env_cfg = EnvConfig(
        grid_size=args.grid,
        num_ghosts=args.fantasmas,
        lives=args.vidas,
        max_steps=args.max_passos,
        seed=args.seed,
    )
    env = PacManGridEnv(env_cfg)

    obs_sample = env.reset(seed=args.seed)
    agent_cfg = AgentConfig(variant=args.algoritmo)
    agent = DQNAgent(obs_sample.shape, env.NUM_ACTIONS, agent_cfg)

    start_time = time.time()
    history = train_agent(env, agent, episodes=args.episodios, base_seed=args.seed)
    elapsed_sec = round(time.time() - start_time, 2)

    eval_metrics = evaluate_agent(env, agent, episodes=args.eval_episodios, base_seed=args.seed + 10000)

    model_path = os.path.join(out_dir, f"modelo_{args.algoritmo}.pt")
    csv_path = os.path.join(out_dir, f"treino_{args.algoritmo}.csv")
    summary_path = os.path.join(out_dir, "resumo.txt")

    agent.save(model_path)
    save_metrics_csv(csv_path, history)
    save_summary(
        summary_path,
        [
            f"Algoritmo: {args.algoritmo}",
            f"Grade: {args.grid}x{args.grid} | Fantasmas: {args.fantasmas} | Vidas: {args.vidas}",
            f"Episódios de treino: {args.episodios} | Tempo total: {elapsed_sec}s",
            f"Avaliação ({args.eval_episodios} episódios, greedy/epsilon=0):",
            f"  Taxa de vitória (%): {eval_metrics['win_rate_pct']}",
            f"  Recompensa média: {eval_metrics['mean_reward']}",
            f"  Pontos médios: {eval_metrics['mean_score']}",
            f"  Passos médios: {eval_metrics['mean_steps']}",
        ],
    )

    print(f"Concluído [{args.algoritmo}] em {elapsed_sec}s -> {out_dir}")
    print(eval_metrics)


if __name__ == "__main__":
    main()
