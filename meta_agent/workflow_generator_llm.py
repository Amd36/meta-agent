from __future__ import annotations

import os
import sys
from typing import Dict, Any, Optional

import yaml

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


class LLMWorkflowGenerator:
    """Generate a workflow.yaml by prompting an LLM.

    This class reads `agent_spec.yaml` and a `tools.yaml` registry, then
    asks an LLM to produce a `workflow` document following the same schema
    produced by the BFS-based generator. The output is validated for basic
    shape before being returned.
    """

    def __init__(
        self,
        agent_spec_path: str,
        *,
        tools_registry_path: str = os.path.join("memory", "tools.yaml"),
        model: str = "gpt-4.1",
    ) -> None:
        self.agent_spec_path = agent_spec_path
        self.tools_registry_path = tools_registry_path
        self.model = model

        if OpenAI is None:
            raise RuntimeError("openai package not available; install it to use LLMWorkflowGenerator")

        self.client = OpenAI()

    def generate(self) -> str:
        """Produce the workflow YAML as a string.

        Raises ValueError on invalid input or LLM output.
        """
        agent_spec = self._read_file(self.agent_spec_path)
        tools_yaml = self._read_file(self.tools_registry_path)

        prompt = self._build_prompt(agent_spec_text=agent_spec, tools_text=tools_yaml)

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": "You are a workflow generator. Produce valid YAML only."},
                {"role": "user", "content": prompt},
            ],
        )

        content = response.choices[0].message.content or ""
        content = self._strip_markdown_fences(content).strip()

        # Basic validation
        try:
            data = yaml.safe_load(content)
        except yaml.YAMLError as exc:
            raise ValueError(f"Generated workflow is not valid YAML: {exc}") from exc

        if not isinstance(data, dict) or "workflow" not in data:
            raise ValueError("Generated workflow YAML must contain a top-level 'workflow' mapping.")

        wf = data["workflow"]
        for key in ["agent", "goal", "inputs", "outputs", "steps", "result"]:
            if key not in wf:
                raise ValueError(f"Generated workflow missing required key: {key}")

        # Ensure steps is a list and each step has id/tool/args/output
        if not isinstance(wf["steps"], list):
            raise ValueError("'steps' in generated workflow must be a list.")
        for s in wf["steps"]:
            if not isinstance(s, dict):
                raise ValueError("Each step must be a mapping.")
            for sk in ["id", "tool", "args", "output"]:
                if sk not in s:
                    raise ValueError(f"Workflow step missing required key: {sk}")

        return yaml.safe_dump(data, sort_keys=False)

    def _read_file(self, path: str) -> str:
        if not path or not os.path.exists(path):
            return ""
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()

    def _build_prompt(self, *, agent_spec_text: str, tools_text: str) -> str:
        return (
            "Generate a workflow.yaml that implements the following agent spec using only the tools listed in the tools registry. "
            "The workflow must follow this schema exactly:\n"
            "workflow:\n  agent: <name>\n  goal: <goal>\n  inputs: [...]\n  outputs: [...]\n  steps:\n    - id: step_1_toolname\n      tool: <tool_name>\n      args: { ... }\n      output: <var_name>\n  result:\n    from: <output_var>\n\n"
            "Here is the agent_spec.yaml:\n\n" + agent_spec_text + "\n\n"
            "Here is the tools.yaml registry:\n\n" + tools_text + "\n\n"
            "Produce ONLY the workflow YAML document, with no surrounding explanation or markdown fences."
        )

    def _strip_markdown_fences(self, text: str) -> str:
        if text.startswith("```"):
            lines = text.splitlines()
            lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            return "\n".join(lines)
        return text


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python workflow_generator_llm.py <agent_spec.yaml> <workflow.yaml> [--tools <tools.yaml>] [--model <model>]")
        sys.exit(1)

    agent_spec_path = sys.argv[1]
    output_path = sys.argv[2]
    tools_registry_path = "memory/tools.yaml"
    model = "gpt-4.1"

    extra = sys.argv[3:]
    i = 0
    while i < len(extra):
        tok = extra[i]
        if tok == "--tools" and i + 1 < len(extra):
            tools_registry_path = extra[i + 1]
            i += 2
        elif tok == "--model" and i + 1 < len(extra):
            model = extra[i + 1]
            i += 2
        else:
            i += 1

    gen = LLMWorkflowGenerator(agent_spec_path=agent_spec_path, tools_registry_path=tools_registry_path, model=model)
    try:
        workflow_yaml = gen.generate()
    except ValueError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(workflow_yaml)

    print(f"workflow.yaml written to: {output_path}")
