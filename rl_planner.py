import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch.nn.functional as F
from planners import Planner
from simulator import EventType
from problems import HealthcareElements
from collections import defaultdict


'''
def round_to_valid_slot(time):
    # Valid slots are every 0.5h from 8.0 to 15.5 (inclusive)
    valid_slots = np.arange(8.0, 15.5 + 0.01, 0.5)
    return float(valid_slots[np.argmin(np.abs(valid_slots - (time % 24)))] + (time // 24) * 24)
###
'''
def round_to_valid_slot(time):
    '''
    Why is simulation time a relevant feature?
    Clarification: It allows capturing temporal patterns (e.g. morning vs. afternoon, weekdays vs. weekends).
    '''

    """
    Rounds up to the nearest valid half-hour slot between 8.0 and 15.5
    while preserving the day offset.
    """
    hour_of_day = time % 24
    day = time // 24
    valid_slots = np.arange(8.0, 15.5 + 0.01, 0.5)
    
    # Get the first slot that is >= current hour
    future_slots = valid_slots[valid_slots >= hour_of_day]
    if len(future_slots) == 0:
        # Move to next day at 8:00
        return float((day + 1) * 24 + 8.0)
    else:
        return float(day * 24 + future_slots[0])

    
class PolicyNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, 1)
        self.std_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        mean = torch.sigmoid(self.mean_head(x)) * 7 + 8
        std = F.softplus(self.std_head(x)) + 0.1
        return mean, std


class ValueNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.value_head(x)


class ActorCriticAgent:
    def __init__(self, state_dim, lr=1e-3):
        self.policy_net = PolicyNetwork(state_dim)
        self.value_net = ValueNetwork(state_dim)
        self.policy_optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=lr)
        self.gamma = 0.99
        self.memory = []  # Each item: {state, log_prob, reward, case_id}
        

    def save(self, path):
        torch.save({
            'policy_state_dict': self.policy_net.state_dict(),
            'value_state_dict': self.value_net.state_dict(),
            'policy_optimizer': self.policy_optimizer.state_dict(),
            'value_optimizer': self.value_optimizer.state_dict(),
        }, path)

    def select_actions(self, states, training=True, case_ids=None):
        states_tensor = torch.tensor(states, dtype=torch.float32)
        means, stds = self.policy_net(states_tensor)
        dists = torch.distributions.Normal(means, stds)
        if training:
            actions = dists.sample()
            log_probs = dists.log_prob(actions)
            for i in range(len(states)):
                self.memory.append({
                    "state": states_tensor[i],
                    "log_prob": log_probs[i],
                    "action": actions[i].detach(),
                    "reward": 0.0,
                    "next_state": None,
                    "case_id": case_ids[i] if case_ids else None
                })
        else:
            actions = means # deterministic for evaluation
        '''
        Transform actions to time slot instead of clipping
        Issue: You're clipping actions to a range, but not mapping them to valid half-hour slots (8:00 to 15:00).
        Fix: Use your existing function round_to_valid_slot() after prediction instead of torch.clamp().
        '''
        return [round_to_valid_slot(a.item()) for a in actions.detach()]

    def update_policy(self):
        if not self.memory:
            return
        
        # Convert memory to tensors
        states = torch.stack([m["state"] for m in self.memory])
        actions = torch.stack([m["action"] for m in self.memory])
        log_probs = torch.stack([m["log_prob"] for m in self.memory])
        rewards = torch.tensor([m["reward"] for m in self.memory], dtype=torch.float32)

        # Compute returns-to-go (Q = r + γV(s′))
        '''
        with torch.no_grad():
            next_values = self.value_net(states).squeeze()
            returns = rewards + self.gamma * next_values
        '''
        # Compute next state values
        with torch.no_grad():
            next_states = torch.stack([
                self.memory[i+1]["state"] if i+1 < len(self.memory) else m["state"]
                for i, m in enumerate(self.memory)
            ])
            next_values = self.value_net(next_states).squeeze()

#JE: Rewards are added to from the Planner but are they assigned to the correct state?

        # Compute value predictions
        values = self.value_net(states).squeeze()

#JE: A(s, a) = r + gamma V(S') - V(s) ==> A(s, a) = Q(s, a) - V(s') 
        returns = rewards + self.gamma * next_values

        # Advantage = Q - V(s)
        advantages = returns - values.detach()
   
        # Policy loss (REINFORCE with baseline)
        policy_loss = -(log_probs * advantages).mean()
        # policy_loss = -(log_probs * advantages).mean()

        # Value loss (mean squared error)
        value_loss = F.mse_loss(values, returns)

        # Update policy
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        # Update value network
        self.value_optimizer.zero_grad()
        value_loss.backward()
        self.value_optimizer.step()

        # Clear only what was used | Clear memory
        self.memory.clear()



class RLPlanner(Planner):
    def __init__(self, state_dim):
        super().__init__()
        self.agent = ActorCriticAgent(state_dim)
        self.case_arrival_time = {}
        self.case_logs = {}
        self.case_counts = 0
        self.active_er_cases = set()
        self.active_cases = set()
        self.planned_actions = []
        self.er_treatment_end = {}
        self.surgery_or_nursing_start = {}
        self._completed_cases = set()  # ✅ Prevent double counting
        self.sent_home_case_ids = set()             # soft penalty (TIME_FOR_INTAKE > 1)
        self.left_due_to_wait_case_ids = set()      # hard penalty (PATIENT_LEFT_DUE_TO_LONG_WAIT)


        self.metrics = {
            "tasks_completed": 0,
            "cases_completed": 0,
            "cases_sent_home": 0,
            "cases_left_due_to_wait": 0,
            "time_for_intake_count": defaultdict(int),
        }

    def extract_state(self, case_id, simulation_time):
        case_data = self.planner_helper.get_case_data(case_id)
        diagnosis = case_data.get("diagnosis", "A1")
        diag_map = {k: i for i, k in enumerate(["A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4"])}
        '''
        Why not one-hot encode the diagnosis?
        Issue: You're currently using a single integer index (diag_idx / 7.0) which assumes ordinal meaning.
        Fix: Use one-hot encoding for diagnosis instead:
        '''
        diag_onehot = [0.0] * 8
        if diagnosis in diag_map:
            diag_onehot[diag_map[diagnosis]] = 1.0

        referral_age = simulation_time - self.case_arrival_time.get(case_id, simulation_time)
        '''
        Why referral_age / 168.0?
        Clarification: 168 = 7*24 represents 1 week, and patients leave after 7 days.
        '''
        referral_norm = referral_age / 168.0  # Normalize over 1 week = 168 hours
        '''
        Why always "INTAKE" resource?
        Fix: Include other resource types relevant to treatment feasibility, such as:
        Number of idle ORs (operating rooms)
        Number of idle A_BEDs/B_BEDs (nursing beds)
        Current number of patients after intake but not yet treated (patients_after_intake)


        Not using full state information
        Include in extract_state():
        Number of patients post-intake but unprocessed
        Number of active tasks
        Aggregate stats on durations (e.g., average ER treatment time)
        Resource idle states from planner_helper.available_resources()
        '''
        resources = self.planner_helper.available_resources()
        intake_avail = sum(1 for r in resources if "INTAKE" in str(r)) / 4.0
        or_avail = sum(1 for r in resources if "OR" in str(r)) / 5.0
        a_beds = sum(1 for r in resources if "A_BED" in str(r)) / 30.0
        b_beds = sum(1 for r in resources if "B_BED" in str(r)) / 40.0

        hour = simulation_time % 24
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        
        # hour_sin = hour / 24
        # hour_cos = hour / 24
        '''
        Day of week
        Why it's useful:
        Hospitals often follow weekly cycles — e.g., surgeries might happen less on weekends.
        If you don't encode this, your agent won't learn time-based patterns.
        You already include hour_sin/hour_cos, but weekly timing adds another level of planning realism.
        '''
        day_of_week = (simulation_time // 24) % 7
        day_sin = np.sin(2 * np.pi * day_of_week / 7)
        day_cos = np.cos(2 * np.pi * day_of_week / 7)

        # day_sin = day_of_week / 7
        # day_cos = day_of_week / 7

        last_events = self.case_logs.get(case_id, [])[-2:]
        last_resource_type = [1.0 if "OR" in e['resource'] else 0.0 for e in last_events] + [0.0] * (2 - len(last_events))

        '''
        # of planned patients awaiting intake
        Why it's a must:
        If too many patients are already planned for intake (and INTAKE capacity is limited), 
        the agent should avoid planning new arrivals soon — or it will trigger rejections or delays.
        This feature helps prevent oversaturation of INTAKE resources.
        '''
        total_waiting = len(self.active_er_cases) / 100.0 # Normalize
        er_queue = len(self.active_er_cases) / 10.0 # Normalize separately if ER exists
        total_active = len(self.active_cases) / 100.0

        '''
        # of patients post-intake but not yet treated (nursing/surgery)
        Why it's a must:
        This is the treatment bottleneck described in the PDF:
        “Planned patients will be sent home if more than 2 patients have finished intake but not been processed.”
        So: If this value is ≥ 2 → any new arrival may be sent home immediately.
        '''
        # New: count patients who have finished intake but not yet processed
        waiting_post_intake = sum(1 for cid, events in self.case_logs.items()
                                  if any(e["event"] == "COMPLETE_TASK" and "INTAKE" in e["resource"] for e in events)
                                  and not any(e["event"] == "COMPLETE_CASE" for e in events)) / 50.0

        return diag_onehot + [referral_norm, intake_avail, or_avail, a_beds, b_beds, hour_sin, hour_cos, day_sin, day_cos] + last_resource_type + [total_waiting, er_queue, total_active, waiting_post_intake]

    def plan(self, plannable_elements, simulation_time):
        planned = []
        states = []
        case_ids = []

        for case_id, labels in plannable_elements.items():
            # print(f'case_id: {case_id}, labels: {labels}')
            for label in labels:
                if case_id not in self.case_arrival_time:
                    self.case_arrival_time[case_id] = simulation_time

                case_data = self.planner_helper.get_case_data(case_id)
                if case_data.get("case_type") == "ER":
                    self.active_er_cases.add(case_id)

                self.active_cases.add(case_id)

#JE: State-reward mismatch: Do you have matching states/actions/rewards??
# You're creating/extracting one state for each plannable label, but the states are identical for the same case ID!
                # # Build state and track case+label
                # print(f'case_id: {case_id}, time: {simulation_time}')
                state = self.extract_state(case_id, simulation_time)
                states.append(state)
                # case_ids.append((case_id, label)) # ✅ per-label memory
                case_ids.append(case_id)  # ⚠️ One-to-one mapping with states


        if states:
            # Call select_actions → logs to memory automatically
            # times = self.agent.select_actions(states)
            times = self.agent.select_actions(states, training=True, case_ids=case_ids)
#JE: What is this for? For each state you're selecting an action and creating space for the reward. Note that states may be the same within case IDs
            # self.agent.rewards.extend([0.0] * len(times))

            # for (case_id, labels), t in zip(plannable_elements.items(), times):
            for case_id, t in zip(case_ids, times):
                labels = plannable_elements[case_id]
                for label in labels:
                    '''
                    Why limit at simulation_time + 24?
                    Issue: You're forcing all plans to be at least 24 hours later, which is too rigid.
                    Clarification: From the [problem statement]:
                    "Patients must be planned for a timeslot 24 hours before their hospitalization."
                    Fix: Allow the model to predict a time, but clip it to ≥ simulation_time + 24 only if it's below:
                    '''
                    # Clip only if agent suggests earlier than legal
                    legal_time = max(t, simulation_time + 24)
                    legal_time = round_to_valid_slot(legal_time)
                    planned.append((case_id, label, legal_time))

                    #### Tracking action
                    self.planned_actions.append((case_id, label, legal_time))


        # Learn every 24h
        if simulation_time % 24 == 0:
            '''
            You're not learning during a simulation run
            Fix: Call agent.update_policy() at the end of each simulation or at regular intervals (e.g., daily):
            '''
            self.agent.update_policy()

        for _, _, legal_time in planned:
            assert legal_time >= simulation_time + 24, f"Planned time {legal_time} < {simulation_time + 24}"
        return planned
    
    def _assign_reward(self, case_id, reward):
        """
        Assign a reward to the memory entry corresponding to the given case_id.
        This ensures proper state-action-reward synchronization.
        """
        if self.agent and self.agent.memory:
            for i in reversed(range(len(self.agent.memory))):
                entry = self.agent.memory[i]
                if entry.get("case_id") == case_id:
                    entry["reward"] += reward
                    break  # ✅ Only update latest

    '''
    Engineer your own reward function
    Right now, your reward mechanism is missing.
    Fix: Use report() to track performance metrics and define reward:
    '''

    def report(self, case_id, element, timestamp, resource, lifecycle_state):

#JE: It seems that rewards are recorded independent of the state to which they belong! There is no inherent synchronization between plan(.) and report(.)

        # 1. Task completed | Track completed tasks
        if lifecycle_state == EventType.COMPLETE_TASK:
            self.metrics["tasks_completed"] += 1

            if element.label == HealthcareElements.ER_TREATMENT:
                self.er_treatment_end[case_id] = timestamp

        # 2. Start of SURGERY or NURSING → Delay reward | Track surgery or nursing start to calculate delay since ER
        if lifecycle_state == EventType.START_TASK and element.label in {HealthcareElements.SURGERY, HealthcareElements.NURSING}:
            self.surgery_or_nursing_start[case_id] = timestamp

            if case_id in self.er_treatment_end:
                delay = timestamp - self.er_treatment_end[case_id]
                if delay > 4:
                    penalty = -((delay - 4) ** 2)
                elif delay > 1:
                    penalty = -((delay - 1) ** 2) * 0.1
                else:
                    penalty = 1
                self._assign_reward(case_id, penalty)

        # 3. Case completed | Case completed — reward
        elif lifecycle_state == EventType.COMPLETE_CASE:
            if case_id not in self._completed_cases:

                # 🧼 Remove overlap if it was already marked as sent home
                if case_id in self.sent_home_case_ids:
                    self.sent_home_case_ids.remove(case_id)
                    if self.metrics["cases_sent_home"] > 0:
                        self.metrics["cases_sent_home"] -= 1
                    
                    print(f"🧼 Removed overlap for case {case_id} (sent home but now completed)")
                
                    # JE: You should now also take the reward away!

                    # 🧼 Remove the previous penalty from memory
                    for entry in reversed(self.agent.memory):
                        if entry.get("case_id") == case_id:
                            entry["reward"] = 0.0  # remove soft penalty (e.g., -1)
                            break
                
                self._assign_reward(case_id, 10)
                self.metrics["cases_completed"] += 1
                self._completed_cases.add(case_id)

            self.active_er_cases.discard(case_id)
            self.active_cases.discard(case_id)

        # 4. Patient left | Patient left due to wait — penalty
        elif lifecycle_state == EventType.COMPLETE_EVENT and element.label == HealthcareElements.PATIENT_LEFT_DUE_TO_LONG_WAIT:
            if case_id not in self.left_due_to_wait_case_ids:
                self._assign_reward(case_id, -5)
                self.metrics["cases_left_due_to_wait"] += 1
                self.left_due_to_wait_case_ids.add(case_id)
                print(f"⚠️ Case {case_id} left due to long wait at t={timestamp:.2f}")
            self.active_cases.discard(case_id)


        # 5. TIME_FOR_INTAKE rescheduling (soft penalty)- track for soft 'sent_home_score'
        elif lifecycle_state == EventType.COMPLETE_EVENT and element.label == HealthcareElements.TIME_FOR_INTAKE:
            self.metrics["time_for_intake_count"][case_id] += 1
            if self.metrics["time_for_intake_count"][case_id] > 1:
                if (
                    case_id not in self.sent_home_case_ids
                    and case_id not in self._completed_cases
                    and case_id not in self.left_due_to_wait_case_ids
                ): # ❗ Prevent overlap
                    self._assign_reward(case_id, -1)
                    self.metrics["cases_sent_home"] += 1
                    self.sent_home_case_ids.add(case_id)



        # 6. Logging | Case log
        if case_id not in self.case_logs:
            self.case_logs[case_id] = []
        self.case_logs[case_id].append({
            "time": timestamp,
            "event": lifecycle_state.name,
            "resource": str(resource) if resource else "None"
        })

        print(f"[{lifecycle_state.name}] Case {case_id}, t={timestamp:.2f}, resource={resource}")


    def summarize_case_logs(self, filepath, simulator):
        with open(filepath, "w") as f:
            f.write("Case Logs:\n")
            for case_id, events in self.case_logs.items():
                f.write(f"Case {case_id}:\n")
                for e in events:
                    f.write(f"  {e['event']} at t={e['time']:.2f}, resource={e['resource']}\n")
                f.write("\n")

            logged_case_ids = set(self.case_logs.keys())
            completed_case_ids = set(cid for cid, evs in self.case_logs.items()
                                     if any(e["event"] == "COMPLETE_CASE" for e in evs))
            unfinished_case_ids = logged_case_ids - completed_case_ids


            f.write(f"Total unique cases seen: {len(logged_case_ids)}\n")
            f.write(f"Cases completed: {len(completed_case_ids)}\n")
            f.write(f"Unfinished cases: {len(unfinished_case_ids)}\n")
            f.write(f"Total training reward (pending in memory): {sum(m['reward'] for m in self.agent.memory):.4f}\n")

            f.write("\n=== Summary Metrics ===\n")
            for k, v in self.metrics.items():
                f.write(f"{k}: {v}\n")

            seen = logged_case_ids
            done = completed_case_ids
            # sent_home = {cid for cid, count in self.metrics["time_for_intake_count"].items() if count > 1}
            sent_home = self.sent_home_case_ids
            # sent = self.sent_home_case_ids - self._completed_cases  # remove overlaps
            
            # Only count sent-home cases that are NOT also completed
            pure_sent = sent_home - done  # only truly sent home
            # unknown = seen - done - sent_home
            # unknown = seen - (done | sent)
            unknown = seen - (done |pure_sent)

            # print("seen:", len(seen))
            # print("Done",  len(done))
            # print("sent",  sent_home)
            # print("sent",  len(sent_home))
            # print("Pure sent (not completed)",  len(pure_sent))
            overlap = done & sent_home
            print(f"❗ Overlap between 'done' and 'sent_home': {len(overlap)} case(s)")
            if overlap:
                print("⚠️ Overlapping case IDs:", sorted(overlap))

            print(f"❓ Unfinished and not sent home: {len(unknown)}")
            for cid in unknown:
                print(f" - Case {cid} stuck at last event: {self.case_logs[cid][-1]}")
            

            with open("./log/unfinished_cases.txt", "w") as u:
                u.write(f"Unfinished Cases: {len(unfinished_case_ids)}\n\n")

                for cid in sorted(unfinished_case_ids):
                    u.write(f"Case {cid} is unfinished.\n")

                    if cid in self.case_logs and self.case_logs[cid]:
                        last_event = self.case_logs[cid][-1]
                        last_time = last_event["time"]
                        stuck_duration = simulator.now - last_time

                        u.write(f"  ➤ Last event: {last_event['event']} at t={last_time:.2f}, resource={last_event['resource']}\n")
                        u.write(f"  🕒 Stuck for: {stuck_duration:.2f} hours (since t={last_time:.2f})\n")

                        event_labels = [e["event"] for e in self.case_logs[cid]]
                        from collections import Counter
                        counts = Counter(event_labels)
                        u.write(f"  🔢 Event counts: {dict(counts)}\n")
                    else:
                        u.write("  ⚠️ No logs recorded.\n")

                    u.write("\n")

            print(f"🔍 Logged {len(unfinished_case_ids)} unfinished cases to ./log/unfinished_cases.txt")


        '''
        Log Rejected Patients / Delays
        Why it's useful: Adds interpretability and diagnostic insights into where and why the RL model might be underperforming.
        '''

        with open("./log/task_delays_and_rejections.txt", "w") as dlog:
            dlog.write("case_id,event_type,referral_time,rejection_time,diagnosis,reason\n")

            for cid, events in self.case_logs.items():
                complete = any(e['event'] == 'COMPLETE_CASE' for e in events)
                referral_time = None
                rejection_time = None
                diagnosis = "Unknown"

                for e in events:
                    if e['event'] == 'CASE_ARRIVAL':
                        referral_time = e['time']
                        if 'diagnosis' in e:
                            diagnosis = e['diagnosis']

                # ✅ Fix: Get diagnosis from case data if available
                if hasattr(self, "get_case_data"):
                    try:
                        diagnosis = self.get_case_data(cid).get("diagnosis", "Unknown")
                    except Exception as ex:
                        diagnosis = "Unknown"
                        print(f"⚠️ Could not fetch diagnosis for case {cid}: {ex}")

                if not complete:
                    rejection_time = events[-1]["time"] if events else "NA"
                    dlog.write(f"{cid},Rejected,{referral_time},{rejection_time},{diagnosis},waited > 7 days\n")
                    print(f"❌ Case {cid} rejected with diagnosis: {diagnosis}")
                    continue

                # ER Delay check (same as before)
                for i, e in enumerate(events):
                    if e['event'] == 'COMPLETE_TASK' and "ER" in e.get('resource', ''):
                        post_er_time = e['time']
                        followup_time = None
                        for f in events[i+1:]:
                            if f['event'] == 'START_TASK' and f['time'] > post_er_time:
                                followup_time = f['time']
                                break
                        if followup_time and (followup_time - post_er_time > 4.0):
                            dlog.write(f"{cid},ER Delay,{post_er_time},{followup_time},{diagnosis},exceeded 4h post-ER delay\n")


