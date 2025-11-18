from __future__ import annotations

import os
import yaml
from typing import Optional

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


class AgentGenerator:
    """Generate a runnable single-file agent script by prompting an LLM.

    The generator reads three YAML files:
      - tools.yaml (tools registry)
      - agent_spec.yaml (agent metadata, inputs, outputs, constraints)
      - workflow.yaml (the planned tool sequence)

    It constructs a prompt including the contents of those files and asks
    an OpenAI model to produce a single Python script named
    <agent_name>.py that implements the workflow using the project's
    `tools` package. The model response is written to disk as the script
    file. This class intentionally keeps the prompt conservative and asks
    the model to produce only the script content (no fences or extra text).
    """

    def __init__(
        self,
        tools_yaml_path: str = os.path.join("memory", "tools.yaml"),
        agent_spec_path: str = os.path.join("memory", "agent_spec.yaml"),
        workflow_path: str = os.path.join("memory", "workflow.yaml"),
        model: str = "gpt-4.1",
    ) -> None:
        self.tools_yaml_path = tools_yaml_path
        self.agent_spec_path = agent_spec_path
        self.workflow_path = workflow_path
        self.model = model

        if OpenAI is None:
            raise RuntimeError("openai Python package not available; install it to use AgentGenerator")

        self.client = OpenAI()

    def generate(self, output_dir: str = ".") -> str:
        """Generate the agent script and write it to `output_dir/<agent_name>.py`.

        Returns the path to the written script.
        """
        tools_yaml = self._read_file_or_empty(self.tools_yaml_path)
        agent_spec_yaml = self._read_file_or_empty(self.agent_spec_path)
        workflow_yaml = self._read_file_or_empty(self.workflow_path)

        # Try to infer agent name from the agent_spec YAML
        agent_name = self._infer_agent_name(agent_spec_yaml) or "agent"
        script_filename = f"{agent_name}.py"
        target_path = os.path.join(output_dir, script_filename)

        system_prompt = (
            "You are a Python developer that writes small, self-contained Python scripts. "
            "Produce a single Python file named exactly as requested that implements a simple agent which executes the provided workflow. "
            "The project contains a `tools` package with implementations of tools referenced by name. "
            "The generated script should: import the necessary functions from the `tools` package, provide a `main()` function that accepts the declared inputs (from agent_spec), run the workflow steps in order, and print or return the declared outputs. "
            "Do not include any additional files or explanations. Only return the script source (no markdown fences). Keep dependencies to the Python standard library and the existing `tools` package."
        )

        user_prompt = (
            "Here are the inputs needed to generate the agent script.\n\n"
            "--- agent_spec.yaml ---\n"
            f"{agent_spec_yaml}\n\n"
            "--- tools.yaml ---\n"
            f"{tools_yaml}\n\n"
            "--- workflow.yaml ---\n"
            f"{workflow_yaml}\n\n"
            f"Now generate a single Python script file named: {script_filename}. "
            "The script must import and call functions from the `tools` package whose names appear in the workflow steps. "
            "If a tool listed in the workflow does not correspond to an existing function in `tools`, generate a lightweight stub that raises a clear error describing the missing tool. "
            "Prefer explicit, clear code over clever metaprogramming."
        )

        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        content = resp.choices[0].message.content or ""
        content = self._strip_markdown_fences(content).strip()

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as fh:
            fh.write(content)

        return target_path

    def _read_file_or_empty(self, path: str) -> str:
        try:
            if not path or not os.path.exists(path):
                return ""
            with open(path, "r", encoding="utf-8") as fh:
                return fh.read()
        except Exception:
            return ""

    def _infer_agent_name(self, agent_spec_yaml: str) -> Optional[str]:
        try:
            data = yaml.safe_load(agent_spec_yaml) if agent_spec_yaml else {}
            if not isinstance(data, dict):
                return None
            agent = data.get("agent", {})
            if isinstance(agent, dict):
                name = agent.get("name")
                if isinstance(name, str) and name.strip():
                    # sanitize to a valid filename (simple)
                    return "_".join(name.strip().split()).lower()
        except Exception:
            return None
        return None

    def _strip_markdown_fences(self, text: str) -> str:
        if text.startswith("```"):
            lines = text.splitlines()
            lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            return "\n".join(lines)
        return text


if __name__ == "__main__":
    # Quick manual test helper when run directly. This will attempt to
    # generate the agent script into the working directory.
    gen = AgentGenerator()
    out = gen.generate(output_dir=".")
    print(f"Generated agent script: {out}")
