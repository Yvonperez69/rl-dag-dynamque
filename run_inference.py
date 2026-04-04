from agent_env import AgentEnv
from llm_manager import LLMManager
from train_ppo import AgentPPO
import torch
import os

ACTION_NAMES = {
    0: "analyst",
    1: "developer",
    2: "reviewer",
    3: "tester",
    4: "terminate",
}

def main():
    
    llm = LLMManager()
    
    inference_dir = "inference"
    os.makedirs(inference_dir, exist_ok=True)
    # Environnement
    env = AgentEnv(llm, max_steps=10, workdir=inference_dir, compute_rewards=False)
    
    # Agent
    agent = AgentPPO(env=env,
        lr=3e-4,
        gae_lambda=0.95,
        eps_clip=0.2,
        entropy_coef=0.01,
        gamma=0.99)
    
    # On charge la politique
    agent.policy_network.load_state_dict(torch.load("policy.pt", map_location=agent.device))
    agent.policy_network.eval()

    task = input("Enter coding tasks : ")
    obs = env.reset(task)
    
    done = False
    step_count = 0
    while not done:
        with torch.no_grad():
            action, _, _ = agent.select_action(obs, training=False)

        step_count += 1
        print(f"[step {step_count}/{env.max_steps}] action={ACTION_NAMES.get(action, action)}")
        obs, reward, done = env.step(action)

    print(
        "Inference finished.",
        f"steps={step_count}",
        f"dev={env.nb_dev_calls}",
        f"analyst={env.nb_analyst_calls}",
        f"reviewer={env.nb_reviewer_calls}",
        f"tester={env.nb_tester_calls}",
    )

if __name__ == "__main__":
    main()
