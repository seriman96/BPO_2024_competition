'''
Compare Against Baselines (Greedy, Random)
Why it's useful: To prove your RL agent is doing something smarter than chance or heuristics.
Justification:
A competition entry is stronger when you show that your method outperforms simple baselines.
'''

# random_planner.py
import numpy as np
from collections import defaultdict
from planners import Planner
from simulator import EventType
from problems import HealthcareElements


def safe_intake_time(sim_time):
    min_valid_time = sim_time + 24.0
    next_day = ((min_valid_time // 24) + 1) * 24
    valid_slots = np.arange(8.0, 15.5 + 0.01, 0.5)
    chosen_slot = float(np.random.choice(valid_slots))
    return next_day + chosen_slot

class RandomPlanner(Planner):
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
                t = safe_intake_time(simulation_time)
                planned.append((case_id, label, t))
        return planned

    def report(self, case_id, element, timestamp, resource, lifecycle_state):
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
                if case_id not in self.sent_home_case_ids and case_id not in self._completed_cases:
                    self.metrics["cases_sent_home"] += 1
                    self.sent_home_case_ids.add(case_id)

        elif lifecycle_state == EventType.COMPLETE_EVENT and element.label == HealthcareElements.PATIENT_LEFT_DUE_TO_LONG_WAIT:
            self.metrics["cases_left_due_to_wait"] += 1
            self.sent_home_case_ids.add(case_id)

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
