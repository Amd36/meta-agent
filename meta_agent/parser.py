from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import yaml
from openai import OpenAI


REQUIRED_SECTIONS = {"AGENT", "INPUTS", "OUTPUTS"}
OPTIONAL_SECTIONS = {"CONSTRAINTS"}


@dataclass
class ParsedSpec:
    raw_text: str
    sections: Dict[str, str]
    tool_names: List[str]


class SpecParser:
    """
        Parser for input_spec.txt that:
            - Validates presence of required sections (AGENT, INPUTS, OUTPUTS).
            - Reads the tool registry exclusively from tools.yaml.
            - Calls an OpenAI LLM to generate a structured agent_spec.yaml.
    """

    def __init__(
        self,
        spec_path: str,
        tools_yaml_path: str,
        model: str = "gpt-4.1",
    ) -> None:
        """
        Args:
            spec_path: Path to the input_spec.txt file.
            tools_yaml_path: Path to tools.yaml file.
            model: OpenAI model name to use for generation.
        """
        self.spec_path = spec_path
        self.tools_yaml_path = tools_yaml_path
        self.model = model
        self.client = OpenAI()  # expects OPENAI_API_KEY in env

    # ---------------------------
    # Public API
    # ---------------------------
    def parse(self) -> str:
        """
        Main entrypoint.

        Returns:
            A YAML string (agent_spec.yaml content).

        Raises:
            ValueError: on missing sections, unknown tools, or invalid LLM output.
        """
        parsed = self._read_and_validate_spec()
        tools_config = self._load_tools_yaml()

        agent_spec_yaml = self._call_llm_to_generate_agent_spec(
            parsed_spec=parsed,
            tools_config=tools_config,
        )

        # Validate YAML is actually parseable and matches the basic schema shape
        self._validate_agent_spec_yaml(agent_spec_yaml)

        return agent_spec_yaml

    # ---------------------------
    # Internal helpers
    # ---------------------------
    def _read_and_validate_spec(self) -> ParsedSpec:
        if not os.path.exists(self.spec_path):
            raise ValueError(f"Spec file not found: {self.spec_path}")

        with open(self.spec_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        sections = self._split_into_sections(raw_text)

        missing = REQUIRED_SECTIONS - set(sections.keys())
        if missing:
            missing_str = ", ".join(sorted(missing))
            raise ValueError(
                f"Missing required section(s) in spec file: {missing_str}. "
                f"Please include all of: {', '.join(sorted(REQUIRED_SECTIONS))}."
            )

        # Tools are now sourced exclusively from tools.yaml, not the input spec.
        # Keep tool_names empty for compatibility.
        return ParsedSpec(raw_text=raw_text, sections=sections, tool_names=[])

    def _split_into_sections(self, text: str) -> Dict[str, str]:
        """
        Split the spec text into sections keyed by section name.
        Sections are lines that start with one of the known keywords followed by ':'.

        Example:
        AGENT:
          ...
        INPUTS:
          ...
        """
        section_pattern = re.compile(r"^(AGENT|INPUTS|OUTPUTS|TOOLS|CONSTRAINTS)\s*:\s*$")

        sections: Dict[str, List[str]] = {}
        current_section: Optional[str] = None

        for line in text.splitlines():
            # ignore full-line comments
            if line.strip().startswith("#"):
                continue

            m = section_pattern.match(line.strip())
            if m:
                name = m.group(1)
                if name not in sections:
                    sections[name] = []
                current_section = name
                continue

            if current_section is not None:
                sections[current_section].append(line)

        # Join lists back into single strings
        joined_sections: Dict[str, str] = {
            name: "\n".join(lines).strip("\n")
            for name, lines in sections.items()
        }
        
        return joined_sections

    def _extract_tool_names(self, tools_section_text: str) -> List[str]:
        """
        Extract tool names from the TOOLS section.
        Expect lines like:
          - fetch_image
          - describe_image
        or just:
          fetch_image
          describe_image
        """
        tool_names: List[str] = []
        for line in tools_section_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            # Handle "- fetch_image" or "-fetch_image"
            if stripped.startswith("-"):
                stripped = stripped.lstrip("-").strip()

            # Take the first token as the tool name
            name = stripped.split()[0]
            if name:
                tool_names.append(name)

        return tool_names

    def _load_tools_yaml(self) -> Dict[str, Any]:
        if not os.path.exists(self.tools_yaml_path):
            raise ValueError(f"tools.yaml not found at: {self.tools_yaml_path}")

        with open(self.tools_yaml_path, "r", encoding="utf-8") as f:
            try:
                data = yaml.safe_load(f)
            except yaml.YAMLError as exc:
                raise ValueError(f"Failed to parse tools.yaml: {exc}") from exc

        if not isinstance(data, dict) or "tools" not in data:
            raise ValueError("tools.yaml must contain a top-level 'tools' list.")

        if not isinstance(data["tools"], list):
            raise ValueError("'tools' in tools.yaml must be a list.")

        return data

    def _validate_tools_exist(
        self,
        tool_names: List[str],
        tools_config: Dict[str, Any],
    ) -> None:
        """Deprecated: tools are sourced from tools.yaml, not the input spec."""
        return

    def _call_llm_to_generate_agent_spec(
        self,
        parsed_spec: ParsedSpec,
        tools_config: Dict[str, Any],
    ) -> str:
        """
        Call OpenAI with a fixed prompt to generate the agent_spec.yaml.

        Returns:
            YAML string.
        """
        tools_yaml_str = yaml.safe_dump(tools_config, sort_keys=False)

        system_prompt = (
            "You are a strict agent spec generator. "
            "Your job is to convert a plain-text agent specification and a tools registry "
            "into a structured YAML agent_spec that follows EXACTLY the schema provided. "
            "Do not add extra top-level keys. "
            "Use the tools only from the provided tools.yaml. "
            "Fill in types and descriptions as precisely as possible based on the spec. "
            "If something is not specified, make a reasonable assumption but keep it simple.\n\n"
            "The required YAML schema is:\n"
            "agent:\n"
            "  name: \n"
            "  goal: \n\n"
            "inputs:\n"
            "  - name: \n"
            "    type: \n"
            "    content: \n"
            "    description: \n"
            "outputs:\n"
            "  - name: \n"
            "    type: \n"
            "    description: \n\n"
            "tools:\n"
            "  - name: \n"
            "    description: \n"
            "    args:\n"
            "      - name: \n"
            "        type: \n"
            "    returns:\n"
            "      type:\n"
            "    errors:\n"
            "      type:\n\n"
            "constraints:\n"
        )

        user_prompt = (
            "Here is the raw input_spec.txt:\n\n"
            "```\n"
            f"{parsed_spec.raw_text}\n"
            "```\n\n"
            "Here is the tools.yaml content:\n\n"
            "```yaml\n"
            f"{tools_yaml_str}\n"
            "```\n\n"
            "Now produce ONLY the agent_spec.yaml in valid YAML, following the schema exactly. "
            "Do not wrap it in backticks. Do not explain anything."
        )

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        content = response.choices[0].message.content or ""
        # Strip potential markdown fences just in case
        content = self._strip_markdown_fences(content).strip()
        return content

    def _strip_markdown_fences(self, text: str) -> str:
        """
        Remove ```yaml ... ``` or ``` ... ``` fences if the model adds them anyway.
        """
        if text.startswith("```"):
            # Remove first ```... line
            lines = text.splitlines()
            # Drop first line
            lines = lines[1:]
            # Drop last line if it is ```
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            return "\n".join(lines)
        return text

    def _validate_agent_spec_yaml(self, yaml_text: str) -> None:
        """
        Basic sanity check: YAML must parse and include expected top-level keys.
        """
        try:
            data = yaml.safe_load(yaml_text)
        except yaml.YAMLError as exc:
            raise ValueError(f"Generated agent_spec.yaml is not valid YAML: {exc}") from exc

        if not isinstance(data, dict):
            raise ValueError("Generated agent_spec.yaml must be a mapping at the top level.")

        for key in ["agent", "inputs", "outputs", "tools", "constraints"]:
            if key not in data:
                # constraints can be empty but should exist as a key
                raise ValueError(
                    f"Generated agent_spec.yaml is missing required top-level key: {key}"
                )


if __name__ == "__main__":
    # Example usage:
    # python parser.py input_spec.txt tools.yaml agent_spec.yaml
    import sys

    if len(sys.argv) < 4:
        print("Usage: python parser.py <input_spec.txt> <tools.yaml> <agent_spec.yaml>")
        sys.exit(1)

    spec_path = sys.argv[1]
    tools_yaml_path = sys.argv[2]
    output_path = sys.argv[3]

    parser = SpecParser(spec_path=spec_path, tools_yaml_path=tools_yaml_path)
    try:
        agent_spec_yaml = parser.parse()
    except ValueError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(agent_spec_yaml)

    print(f"agent_spec.yaml written to: {output_path}")
