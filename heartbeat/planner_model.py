"""MLflow entry point for a frozen copy of a qualified planner."""

import json
import runpy
from dataclasses import asdict
from types import SimpleNamespace

import mlflow


class PlannerModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        source = runpy.run_path(context.artifacts["planner_source"])
        self.planner = source["Planner"]()

    def predict(self, context, model_input: list[str], params=None) -> list[str]:
        responses = []
        for item in model_input:
            request = json.loads(item)
            experiment = SimpleNamespace(name=request["experiment"], depends_on=request["depends_on"])
            action = self.planner.plan(experiment, request["diagnosis"], request["parameters"], request["metrics"])
            responses.append(json.dumps(asdict(action), allow_nan=False))
        return responses


mlflow.models.set_model(PlannerModel())
