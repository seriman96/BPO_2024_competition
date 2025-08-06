'''
Compare Against Baselines (Greedy, Random)
Why it's useful: To prove your RL agent is doing something smarter than chance or heuristics.
Justification:
A competition entry is stronger when you show that your method outperforms simple baselines.
'''


# greedy_planner.py
import numpy as np
from planners import Planner
from simulator import EventType
from collections import defaultdict
from problems import HealthcareElements


def round_to_valid_slot(time):
    valid_slots = np.arange(8.0, 15.5 + 0.01, 0.5)
    base_day = (time // 24) * 24
    local_time = max(8.0, time % 24)
    nearest = valid_slots[valid_slots >= local_time]
    if len(nearest) == 0:
        next_time = valid_slots[0] + 24
    else:
        next_time = nearest[0]
    return float(base_day + next_time)

'''
class GreedyPlanner(Planner):
    def __init__(self):
        super().__init__()

    def plan(self, plannable_elements, simulation_time):
        planned = []
        for case_id, labels in plannable_elements.items():
            for label in labels:
                # Greedy strategy: plan at earliest legal slot (≥ sim_time + 24)
                earliest_legal_time = simulation_time + 24.0
                t = round_to_valid_slot(earliest_legal_time)
                planned.append((case_id, label, t))
        return planned

    def report(self, case_id, element, timestamp, resource, lifecycle_state):
        pass

    def summarize_case_logs(self, filepath):
        pass
'''

class GreedyPlanner(Planner):
    def __init__(self):
        super().__init__()
        self.metrics = {
            "tasks_completed": 0,
            "cases_completed": 0,
            "cases_sent_home": 0,
            "cases_left_due_to_wait": 0,
            "time_for_intake_count": defaultdict(int),
        }
        self.case_logs = {}
        self.sent_home_case_ids = set()
        self._completed_cases = set()

    def plan(self, plannable_elements, simulation_time):
        planned = []
        for case_id, labels in plannable_elements.items():
            for label in labels:
                t = round_to_valid_slot(simulation_time + 24.0)
                planned.append((case_id, label, t))
        return planned

    def report(self, case_id, element, timestamp, resource, lifecycle_state):
        # Track completion
        if lifecycle_state == EventType.COMPLETE_CASE:
            if case_id not in self._completed_cases:
                self.metrics["cases_completed"] += 1
                self._completed_cases.add(case_id)

                # 🧼 Remove overlap if it was already marked as sent home
                if case_id in self.sent_home_case_ids:
                    self.sent_home_case_ids.remove(case_id)
                    self.metrics["cases_sent_home"] -= 1
                    print(f"🧼 Removed overlap for case {case_id} (sent home but now completed)")

        elif lifecycle_state == EventType.COMPLETE_EVENT and element.label == HealthcareElements.TIME_FOR_INTAKE:
            self.metrics["time_for_intake_count"][case_id] += 1
            if self.metrics["time_for_intake_count"][case_id] > 1:
                if case_id not in self._completed_cases and case_id not in self.sent_home_case_ids:
                    self.metrics["cases_sent_home"] += 1
                    self.sent_home_case_ids.add(case_id)

        elif lifecycle_state == EventType.COMPLETE_EVENT and element.label == HealthcareElements.PATIENT_LEFT_DUE_TO_LONG_WAIT:
            self.metrics["cases_left_due_to_wait"] += 1
            self.sent_home_case_ids.add(case_id)

        # Logging
        if case_id not in self.case_logs:
            self.case_logs[case_id] = []
        self.case_logs[case_id].append({
            "time": timestamp,
            "event": lifecycle_state.name,
            "resource": str(resource) if resource else "None"
        })

def summarize_case_logs(self, filepath):
    with open(filepath, "w") as f:
        f.write("Summary Metrics:\n")
        for k, v in self.metrics.items():
            f.write(f"{k}: {v}\n")
