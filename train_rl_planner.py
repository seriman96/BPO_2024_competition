import torch
import numpy as np
from simulator import Simulator
from problems import HealthcareProblem
from rl_planner import RLPlanner, ActorCriticAgent  # 
import matplotlib.pyplot as plt
from collections import defaultdict
import csv
from random_planner import RandomPlanner
from greedy_planner import GreedyPlanner
from collections import Counter


def run_episode(agent, planner, simulation_hours, episode_num=None):
    problem = HealthcareProblem()
    problem.warm_start(planner, warm_start_duration=48)  # <-- WARMUP BEFORE SIMULATOR

    simulator = Simulator(planner, problem)
    result = simulator.run(simulation_hours)

    # Calculate reward as negative average penalty | Compute shaped episode-level penalty
    
    penalty = (result["er_treatment_score"] + 
               result["sent_home_score"] + 
               result["processed_score"] + 
               result.get("idle_score", 0.0) + 
               result.get("fine_grained_delay", 0.0)
               ) #/ 3.0
    
               
    # penalty = (
    #    result.get("er_treatment_score", 0.0) +
    #    result.get("sent_home_score", 0.0) +
    #    result.get("processed_score", 0.0)
    # )   

    
    patients = result.get("cases_started", 1)
    num_resources = result.get("total_resources", 1)
    base_reward = -penalty / (patients * num_resources)
    # base_reward = -penalty / patients
    # base_reward = -penalty / num_resources

    # (Optional) Shape each memory reward slightly with global signal
    # for step in agent.memory:
    #    step["reward"] += base_reward * 0.05  # 5% shaping weight

    # (Optional) Diagnostic trim (only if needed)
    # if any("reward" not in m for m in agent.memory):
    #    agent.memory = [m for m in agent.memory if "reward" in m]
    #   print(f"⚠️ Cleaned memory to remove malformed entries.")

    if episode_num is not None:
        # states_tensor = torch.stack(agent.saved_states[:])
        states_tensor = torch.stack([m["state"] for m in agent.memory])
        with open(f"./log/states_episode_{episode_num}.csv", mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([
                "diag_A1", "diag_A2", "diag_A3", "diag_A4",
                "diag_B1", "diag_B2", "diag_B3", "diag_B4",
                "referral_norm", "intake_avail", "or_avail", "a_beds", "b_beds",
                "hour_sin", "hour_cos", "day_sin", "day_cos",
                "last_was_OR_1", "last_was_OR_2",
                "total_waiting", "er_queue", "total_active", "post_intake_unprocessed"
            ])
            for row in states_tensor.numpy():
                writer.writerow(row)
        print(f"📄 Saved states for episode {episode_num} to ./log/states_episode_{episode_num}.csv")

        with open(f"./action/actions_episode_{episode_num}.csv", mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["case_id", "label", "planned_time"])
            for (cid, label, t) in planner.planned_actions:
                writer.writerow([cid, label, t])
        print(f"🕒 Logged actions for episode {episode_num} to ./action/actions_episode_{episode_num}.csv")
        
    # Optional: Print total reward from memory
    # base_reward = sum(m["reward"] for m in agent.memory)

    return result, base_reward, simulator

def _flatten_metrics(metrics_dict):
    """
    Converts nested or defaultdict metrics to flat scalar summaries
    for consistent logging and plotting.
    """
    flat = {}
    for key, value in metrics_dict.items():
        if isinstance(value, defaultdict):
            flat[key] = sum(value.values())  # total count
        elif isinstance(value, dict):
            flat[key] = sum(value.values())  # handle normal dicts too
        else:
            flat[key] = value
    return flat   


def train_rl_agent(episodes=20, sim_hours=48):
    state_dim = 23  # diagnosis index, referral age, intake availability, hour_sin, hour_cos
    planner = RLPlanner(state_dim)
    agent = planner.agent

    reward_history = []
    episode_metrics = []

    for ep in range(episodes):
        planner = RLPlanner(state_dim)  # reset planner each episode
        planner.agent = agent  # share the same agent across episodes

        result, reward, simulator = run_episode(agent, planner, sim_hours, episode_num=ep + 1)
        print(f"Episode {ep + 1}: Reward = {reward:.4f}, Scores = {result}")

        agent.update_policy()
        reward_history.append(reward)

        # ✅ Track per-episode metrics
        # episode_metrics.append(planner.metrics.copy())
        episode_metrics.append(_flatten_metrics(planner.metrics))


    # ✅ Save model after training
    agent.save("./model/rl_agent_final.pth")

    return agent, reward_history, episode_metrics

def plot_case_congestion(case_logs):
    time_series = defaultdict(int)
    er_series = defaultdict(int)

    for case_id, events in case_logs.items():
        is_er = False
        start_time = None
        end_time = None

        for e in events:
            if e["event"] == "ACTIVATE_EVENT":
                start_time = e["time"] 
            elif e["event"] == "COMPLETE_CASE":
                end_time = e["time"] 
            if "ER" in e["resource"]:
                is_er = True

        if start_time is not None and end_time is not None:
            t = start_time
            while t <= end_time:
                time_series[round(t, 1)] += 1
                if is_er:
                    er_series[round(t, 1)] += 1
                t += 0.5  # resolution

    # Sort by time
    times = sorted(time_series.keys())
    all_cases = [time_series[t] for t in times]
    er_cases = [er_series[t] for t in times]

    plt.figure(figsize=(10, 5))
    plt.plot(times, all_cases, label='Active Cases (All)', linewidth=2)
    plt.plot(times, er_cases, label='Active ER Cases', linestyle='--', color='r')
    plt.xlabel('Time (hours)')
    plt.ylabel('Active Cases')
    plt.title('Hospital Congestion Over Time')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_training_metrics(metrics_list):
    episodes = list(range(1, len(metrics_list) + 1))
    keys = metrics_list[0].keys()

    plt.figure(figsize=(12, 6))
    for k in keys:
        values = [m[k] for m in metrics_list]
        plt.plot(episodes, values, label=k)

    plt.xlabel("Episode")
    plt.ylabel("Count")
    plt.title("Hospital KPIs Over Episodes")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def evaluate_baseline_planner(planner, label):
    problem = HealthcareProblem()
    problem.warm_start(planner, warm_start_duration=48)
    simulator = Simulator(planner, problem)
    result = simulator.run(running_time=96)

    # 🧮 Manually compute score from planner tracking
    # sent_home_score = len(planner.sent_home_case_ids)  # or whatever weight you use

    print(f"\n📊 {label} Evaluation:")
    for k in ["er_treatment_score", "sent_home_score", "processed_score"]: #
        print(f"{k}: {result.get(k, 0.0):.4f}")
    # print(f"sent_home_score: {sent_home_score:.4f}")  # ✅ custom print

    return {
        "Planner": label,
        "er_treatment_score": result.get("er_treatment_score", 0.0),
        "sent_home_score": result.get("sent_home_score", 0.0),
        "processed_score": result.get("processed_score", 0.0),
        # "sent_home_score": sent_home_score,  # ✅ use correct value
    }

def compute_normalized_leaderboard(raw_scores):
    # Define weights for each metric
    weights = {
        "er_treatment_score": 0.3,
        "sent_home_score": 0.3,
        "processed_score": 0.4
    }

    metrics = list(weights.keys())

    # Compute min and max values for each metric
    min_vals = {k: min(entry[k] for entry in raw_scores) for k in metrics}
    max_vals = {k: max(entry[k] for entry in raw_scores) for k in metrics}

    normalized = []
    for entry in raw_scores:
        norm_entry = entry.copy()
        final_score = 0.0

        for k in metrics:
            v = entry[k]
            minv = min_vals[k]
            maxv = max_vals[k]
            # Normalize
            norm = (v - minv) / (maxv - minv + 1e-6)
            # Weighted contribution
            final_score += weights[k] * norm

        norm_entry["final_score"] = final_score*100  # Scale to 0-100
        normalized.append(norm_entry)

    # Sort leaderboard by final_score
    normalized = sorted(normalized, key=lambda x: x["final_score"], reverse=True)
    return normalized
    
#Visualize Leaderboard
def plot_leaderboard(scores):
    planners = [r["Planner"] for r in scores]
    final_scores = [r["final_score"] for r in scores]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(planners, final_scores, color=["gray", "skyblue", "limegreen"])
    plt.title("Final Score Comparison")
    plt.ylabel("Normalized Final Score (0-100)")
    plt.ylim(0, 100)

    # Annotate scores on bars
    for bar, score in zip(bars, final_scores):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 1, f"{score:.1f}", ha='center', va='bottom')

    plt.tight_layout()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.show()

def plot_er_delay_distribution(log_path="./log/task_delays_and_rejections.txt"):
    delays = []

    with open(log_path, "r") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            if len(row) >= 4 and row[1].strip() == "ER Delay":
                try:
                    post_er = float(row[2])   # referral_time (or ER end)
                    followup = float(row[3])  # follow-up task start
                    delay = followup - post_er
                    delays.append(delay)
                except ValueError:
                    continue  # skip malformed rows

    if not delays:
        print("⚠️ No ER delays found.")
        return

    # Plot histogram
    plt.figure(figsize=(10, 5))
    plt.hist(delays, bins=15, color="skyblue", edgecolor="black")
    plt.xlabel("ER Follow-up Delay (hours)")
    plt.ylabel("Number of Cases")
    plt.title("ER Follow-up Delay Distribution")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_rejections_by_diagnosis(log_path="./log/task_delays_and_rejections.txt"):
    diagnoses = []

    with open(log_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["event_type"] == "Rejected":
                diagnoses.append(row["diagnosis"])

    counter = Counter(diagnoses)
    labels, values = zip(*counter.items())

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values, color='salmon')
    plt.title("Rejected Cases by Diagnosis")
    plt.xlabel("Diagnosis Group")
    plt.ylabel("Number of Rejections")
    plt.grid(True, axis='y')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    TRAIN = True  # Set to False to load and evaluate a saved model
    state_dim = 23

    if TRAIN:
        trained_agent, rewards, metrics = train_rl_agent(episodes=30, sim_hours=96) #72  
        print("Training complete.")
        plot_training_metrics(metrics)
        
    else:
        # Load instead of train
        trained_agent = ActorCriticAgent(state_dim)
        trained_agent.load("./model/rl_agent_final.pth")
        rewards = None  # no rewards if you skipped training

    # Summarize logs from a final planner, Final evaluation and congestion visualization (Using the trained agent)
    print("\n🎯 Final RL Planner Evaluation:")
    planner = RLPlanner(state_dim)
    planner.agent = trained_agent
    result, reward, simulator = run_episode(trained_agent, planner, simulation_hours=96)
    planner.summarize_case_logs("./log/training_case_log.txt", simulator)
    plot_case_congestion(planner.case_logs)

    # Compare against baselines
    print("\n--- Baseline Comparisons ---")
    raw_scores = []
    raw_scores.append(evaluate_baseline_planner(RandomPlanner(), label="Random Planner"))
    raw_scores.append(evaluate_baseline_planner(GreedyPlanner(), label="Greedy Planner"))
    raw_scores.append({
        "Planner": "RL Planner",
        **{k: result.get(k, 0.0) for k in ["er_treatment_score", "sent_home_score", "processed_score"]}
    })

    '''
    Leaderboard-Style Score Script
    Why it's useful: Helps you emulate final competition scoring, using the official min-max normalization.
    '''
    # Compute leaderboard with normalized final scores
    leaderboard = compute_normalized_leaderboard(raw_scores)

    # ✅ Save leaderboard
    with open("./log/final_leaderboard.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=leaderboard[0].keys())
        writer.writeheader()
        writer.writerows(leaderboard)
    print("🏁 Saved normalized leaderboard to ./log/final_leaderboard.csv")

    # Plot leaderboard
    plot_leaderboard(leaderboard)

    # Call delay plots
    plot_er_delay_distribution()

    # call rejection plots
    # plot_rejections_by_diagnosis()

    # plot reward progression
    if rewards is not None:
        import matplotlib.pyplot as plt
        plt.plot(rewards)
        plt.xlabel("Episode")
        plt.ylabel("Reward (negative penalty)")
        plt.title("RL Planner Training Curve")
        plt.grid(True)
        plt.show()

