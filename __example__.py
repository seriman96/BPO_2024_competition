from simulator import Simulator
from planners import Planner
from problems import HealthcareProblem
from reporter import EventLogReporter


class NaivePlanner(Planner):
    def __init__(self, eventlog_file, data_columns):
        super().__init__()
        self.eventlog_reporter = EventLogReporter(eventlog_file, data_columns)
        self.planned_patients = set()

    def report(self, case_id, element, timestamp, resource, lifecycle_state):
        self.eventlog_reporter.callback(case_id, element, timestamp, resource, lifecycle_state)

    def plan(self, plannable_elements, simulation_time):
        planned_elements = []
        '''
        "Next plannable time is after 24h" → line 18 __example__.py
        Fix: my RL planner complied it enforces t ≥ simulation_time + 24.
        '''
        next_plannable_time = round((simulation_time + 24) * 2 + 0.5) / 2
        for case_id, element_labels in sorted(plannable_elements.items()):
            for element_label in element_labels:
                planned_elements.append((case_id, element_label, next_plannable_time))
        return planned_elements
    

planner = NaivePlanner("./temp/event_log.csv", ["diagnosis"])
problem = HealthcareProblem()
problem.warm_start(planner, 48)
simulator = Simulator(planner, problem)
result = simulator.run(365*24)
'''
Simulator must run at least 1 week
Fix: Update testing:
'''
# result = simulator.run(7*24)  # For testing


print(result)