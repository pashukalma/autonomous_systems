import numpy as np
import matplotlib.pyplot as plt
import torch
from trainer import prepare_obs_batch
from baselines import clarke_wright_savings_vrppdtw

def run_evaluation_benchmark(env, model, hybrid_model, device, seeds):
    rl_results = {"success": [], "distance": [], "time_violations": []}
    hybrid_results = {"success": [], "distance": [], "time_violations": []}
    cw_results = {"success": [], "distance": [], "time_violations": []}

    model.eval()
    if hybrid_model is not None:
        hybrid_model.eval()

    for s in seeds:
        # 1. Base RL Model
        obs, info = env.reset(seed=s)
        done = False
        total_dist_rl = 0.0
        time_violation_rl = False
        while not done:
            batched_obs = prepare_obs_batch(obs, device)
            with torch.no_grad():
                action, _, _ = model.act(batched_obs)
            action_val = action.item()
            prev_node = env.current_node
            next_obs, reward, terminated, truncated, info = env.step(action_val)
            total_dist_rl += np.linalg.norm(env.node_coords[prev_node] - env.node_coords[action_val])
            if info.get("status") == "time_window_violation":
                time_violation_rl = True
            obs = next_obs
            done = terminated or truncated

        rl_results["success"].append(info.get("status") == "completed")
        rl_results["distance"].append(total_dist_rl)
        rl_results["time_violations"].append(time_violation_rl)

        # 2. Hybrid Model
        if hybrid_model is not None:
            obs, info = env.reset(seed=s)
            done = False
            total_dist_hyb = 0.0
            time_violation_hyb = False
            while not done:
                batched_obs = prepare_obs_batch(obs, device)
                with torch.no_grad():
                    action, _, _ = hybrid_model.act(batched_obs)
                action_val = action.item()
                prev_node = env.current_node
                next_obs, reward, terminated, truncated, info = env.step(action_val)
                total_dist_hyb += np.linalg.norm(env.node_coords[prev_node] - env.node_coords[action_val])
                if info.get("status") == "time_window_violation":
                    time_violation_hyb = True
                obs = next_obs
                done = terminated or truncated

            hybrid_results["success"].append(info.get("status") == "completed")
            hybrid_results["distance"].append(total_dist_hyb)
            hybrid_results["time_violations"].append(time_violation_hyb)

        # 3. Clarke-Wright Heuristic
        env.reset(seed=s)
        cw_routes = clarke_wright_savings_vrppdtw(env)
        cw_visited = set()
        total_dist_cw = 0.0
        for route in cw_routes:
            for i in range(len(route) - 1):
                total_dist_cw += np.linalg.norm(env.node_coords[route[i]] - env.node_coords[route[i+1]])
            for node in route:
                if node != 0:
                    cw_visited.add(node)
        all_visited_cw = (len(cw_visited) == env.num_nodes - 1)
        cw_results["success"].append(all_visited_cw)
        cw_results["distance"].append(total_dist_cw)
        cw_results["time_violations"].append(False if all_visited_cw else True)

    return rl_results, hybrid_results, cw_results

def plot_dashboard(rl, hyb, cw):
    rl_succ = np.mean(rl["success"]) * 100
    hyb_succ = np.mean(hyb["success"]) * 100
    cw_succ = np.mean(cw["success"]) * 100

    rl_dist = np.mean(rl["distance"])
    hyb_dist = np.mean(hyb["distance"])
    cw_dist = np.mean(cw["distance"])

    rl_viol = np.mean(rl["time_violations"]) * 100
    hyb_viol = np.mean(hyb["time_violations"]) * 100
    cw_viol = np.mean(cw["time_violations"]) * 100

    labels = ['Pure RL', 'Clarke-Wright', 'Hybrid Agent']
    successes = [rl_succ, cw_succ, hyb_succ]
    distances = [rl_dist, cw_dist, hyb_dist]
    violations = [rl_viol, cw_viol, hyb_viol]

    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Modular VRP-PDTW Performance Comparison Dashboard', fontsize=14, fontweight='bold')

    # Successes
    axs[0].bar(labels, successes, color=['dodgerblue', 'gray', 'mediumseagreen'], edgecolor='black', width=0.4)
    axs[0].set_title('Mission Success Rate (%)')
    axs[0].grid(True, linestyle='--', alpha=0.6)

    # Distances
    axs[1].bar(labels, distances, color=['teal', 'darkgray', 'darkgreen'], edgecolor='black', width=0.4)
    axs[1].set_title('Average Route Distance')
    axs[1].grid(True, linestyle='--', alpha=0.6)

    # Violations
    axs[2].bar(labels, violations, color=['crimson', 'lightcoral', 'orange'], edgecolor='black', width=0.4)
    axs[2].set_title('Constraint Violation Rate (%)')
    axs[2].grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()
