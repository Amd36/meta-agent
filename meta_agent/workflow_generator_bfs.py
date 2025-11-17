from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Set, Tuple
from collections import deque

import yaml


PRIMITIVE_TYPES = {
    "int",
    "integer",
    "float",
    "double",
    "number",
    "bool",
    "boolean",
    "string",
    "str",
}


@dataclass
class ToolArg:
    name: str
    type: str


@dataclass
class ToolDef:
    name: str
    args: List[ToolArg]
    return_type: str


class WorkflowGenerator:
    """
    WorkflowGenerator reads agent_spec.yaml and generates a workflow.yaml
    by performing a type-based BFS over the available tools.

    - Start state: types from agent inputs.
    - Goal: types required by agent outputs.
    - Actions: apply tools whose non-primitive argument types are available.
    """

    def __init__(self, agent_spec_path: str, *, trace_bfs: bool = False, tools_registry_path: str = "tools.yaml") -> None:
        self.agent_spec_path = agent_spec_path
        self.agent_spec: Dict[str, Any] = {}
        self.tools: List[ToolDef] = []
        self.trace_bfs: bool = trace_bfs
        self.tools_registry_path: str = tools_registry_path
        # tool -> arg name -> required(bool)
        self._tool_arg_required: Dict[str, Dict[str, bool]] = {}

    # ---------------------------
    # Public API
    # ---------------------------
    def generate(self) -> str:
        """
        Generate the workflow YAML as a string.

        Returns:
            YAML string representing the workflow.yaml.

        Raises:
            ValueError if planning fails or spec is invalid.
        """
        self._load_agent_spec()
        self._load_tools_from_spec()
        # Optionally load tools registry metadata to know which args are required
        self._load_tools_registry(self.tools_registry_path)

        input_vars = self._get_input_vars()
        output_vars = self._get_output_vars()
        tool_sequence = self._plan_with_bfs(input_vars, output_vars)

        workflow_yaml = self._build_workflow_yaml(tool_sequence)
        return workflow_yaml

    # ---------------------------
    # Loading & parsing
    # ---------------------------
    def _load_agent_spec(self) -> None:
        if not os.path.exists(self.agent_spec_path):
            raise ValueError(f"agent_spec.yaml not found at: {self.agent_spec_path}")

        with open(self.agent_spec_path, "r", encoding="utf-8") as f:
            try:
                data = yaml.safe_load(f)
            except yaml.YAMLError as exc:
                raise ValueError(f"Failed to parse agent_spec.yaml: {exc}") from exc

        if not isinstance(data, dict):
            raise ValueError("agent_spec.yaml must be a mapping at the top level.")

        for key in ["agent", "inputs", "outputs", "tools", "constraints"]:
            if key not in data:
                raise ValueError(
                    f"agent_spec.yaml is missing required top-level key: {key}"
                )

        self.agent_spec = data

    def _load_tools_from_spec(self) -> None:
        tools_section = self.agent_spec.get("tools", [])
        if not isinstance(tools_section, list):
            raise ValueError("'tools' in agent_spec.yaml must be a list.")

        tools: List[ToolDef] = []
        for t in tools_section:
            if not isinstance(t, dict):
                raise ValueError("Each tool entry must be a mapping.")
            name = t.get("name")
            returns = t.get("returns", {})
            args_list = t.get("args", [])

            if not name or not isinstance(name, str):
                raise ValueError("Each tool must have a non-empty 'name' field.")
            if not isinstance(returns, dict) or "type" not in returns:
                raise ValueError(
                    f"Tool {name!r} has invalid or missing 'returns.type' field."
                )
            if not isinstance(args_list, list):
                raise ValueError(f"Tool {name!r} 'args' field must be a list.")

            tool_args: List[ToolArg] = []
            for arg in args_list:
                if not isinstance(arg, dict):
                    raise ValueError(f"Tool {name!r} has a non-mapping arg.")
                arg_name = arg.get("name")
                arg_type = arg.get("type")
                if not arg_name or not arg_type:
                    raise ValueError(
                        f"Tool {name!r} arg is missing 'name' or 'type'."
                    )
                tool_args.append(ToolArg(name=arg_name, type=str(arg_type).strip()))

            tools.append(
                ToolDef(
                    name=name,
                    args=tool_args,
                    return_type=str(returns["type"]).strip(),
                )
            )

        self.tools = tools

    def _load_tools_registry(self, tools_yaml_path: Optional[str]) -> None:
        """
        Load tools.yaml to capture which arguments are required. If the file
        doesn't exist or is malformed, silently fall back to assuming args are required.
        """
        self._tool_arg_required = {}
        if not tools_yaml_path:
            return
        if not os.path.exists(tools_yaml_path):
            return
        try:
            with open(tools_yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            tools_list = (data or {}).get("tools", [])
            for t in tools_list:
                if not isinstance(t, dict):
                    continue
                name = t.get("name")
                inputs = t.get("inputs", [])
                if not name or not isinstance(inputs, list):
                    continue
                arg_req: Dict[str, bool] = {}
                for inp in inputs:
                    if not isinstance(inp, dict):
                        continue
                    an = inp.get("name")
                    req = inp.get("required", True)
                    if an:
                        arg_req[str(an)] = bool(req)
                self._tool_arg_required[name] = arg_req
        except Exception:
            # Be forgiving; just leave defaults (assume required)
            self._tool_arg_required = {}

    def _get_input_types(self) -> Set[str]:
        inputs = self.agent_spec.get("inputs", [])
        if not isinstance(inputs, list):
            raise ValueError("'inputs' in agent_spec.yaml must be a list.")

        types: Set[str] = set()
        for inp in inputs:
            if not isinstance(inp, dict):
                raise ValueError("Each input entry must be a mapping.")
            t = inp.get("type")
            if not t:
                raise ValueError("Each input must have a 'type'.")
            types.add(str(t).strip())
        return types

    def _get_input_vars(self) -> Set[Tuple[str, str]]:
        """
        Return a set of (name, type) tuples for declared inputs.
        """
        inputs = self.agent_spec.get("inputs", [])
        if not isinstance(inputs, list):
            raise ValueError("'inputs' in agent_spec.yaml must be a list.")

        vars: Set[Tuple[str, str]] = set()
        for inp in inputs:
            if not isinstance(inp, dict):
                raise ValueError("Each input entry must be a mapping.")
            name = inp.get("name")
            t = inp.get("type")
            if not name or not t:
                raise ValueError("Each input must have a 'name' and a 'type'.")
            vars.add((str(name).strip(), str(t).strip()))
        return vars

    def _get_output_types(self) -> Set[str]:
        outputs = self.agent_spec.get("outputs", [])
        if not isinstance(outputs, list):
            raise ValueError("'outputs' in agent_spec.yaml must be a list.")

        types: Set[str] = set()
        for out in outputs:
            if not isinstance(out, dict):
                raise ValueError("Each output entry must be a mapping.")
            t = out.get("type")
            if not t:
                raise ValueError("Each output must have a 'type'.")
            types.add(str(t).strip())
        return types

    def _get_output_vars(self) -> Set[Tuple[str, str]]:
        """
        Return a set of (name, type) tuples for declared outputs.
        """
        outputs = self.agent_spec.get("outputs", [])
        if not isinstance(outputs, list):
            raise ValueError("'outputs' in agent_spec.yaml must be a list.")

        vars: Set[Tuple[str, str]] = set()
        for out in outputs:
            if not isinstance(out, dict):
                raise ValueError("Each output entry must be a mapping.")
            name = out.get("name")
            t = out.get("type")
            if not name or not t:
                raise ValueError("Each output must have a 'name' and a 'type'.")
            vars.add((str(name).strip(), str(t).strip()))
        return vars

    # ---------------------------
    # Type-based BFS planning
    # ---------------------------
    def _plan_with_bfs(
        self,
        input_vars: Set[Tuple[str, str]],
        output_vars: Set[Tuple[str, str]],
    ) -> List[ToolDef]:
        """
        Perform BFS over sets of available types.
        Each edge = applying one tool whose non-primitive arg types are satisfied.

        Returns:
            Ordered list of tools forming a workflow from inputs to outputs.

        Raises:
            ValueError if no valid workflow is found.
        """
        State = Tuple[frozenset[str], Tuple[int, ...]]  # (types, tools_used_indices)

        # We store indices instead of ToolDef objects in the path to keep state hashable
        index_to_tool = {i: t for i, t in enumerate(self.tools)}

        # initial and goal sets are sets of (name, type) tuples
        initial_vars = set(input_vars)
        goal_vars = set(output_vars)

        # If we already satisfy the goal (exact name/type tuples), no tools needed
        if goal_vars.issubset(initial_vars):
            return []

        from collections import deque
        queue: deque[Tuple[Set[Tuple[str, str]], List[int]]] = deque()
        visited: Set[frozenset[Tuple[str, str]]] = set()

        if self.trace_bfs:
            print("[BFS] start vars:", sorted(list(initial_vars)))
        queue.append((initial_vars, []))
        visited.add(frozenset(initial_vars))

        while queue:
            current_vars, path_indices = queue.popleft()
            if self.trace_bfs:
                print(f"[BFS] pop: |vars|={len(current_vars)} path={ [self.tools[i].name for i in path_indices] }")

            # Goal check: exact name/type tuples
            if goal_vars.issubset(current_vars):
                return [index_to_tool[i] for i in path_indices]

            # Try applying each tool
            for idx, tool in index_to_tool.items():
                if self._can_apply_tool_with_vars(tool, current_vars):
                    new_vars = set(current_vars)

                    # Add the tool's default output variable name
                    tool_output_name = f"{tool.name}_output"
                    new_vars.add((tool_output_name, tool.return_type))

                    # If the tool's return type matches any declared output type,
                    # also add the declared output name so the goal can be satisfied
                    for out_name, out_type in goal_vars:
                        if out_type == tool.return_type:
                            new_vars.add((out_name, out_type))

                    key = frozenset(new_vars)
                    if key in visited:
                        continue
                    visited.add(key)
                    if self.trace_bfs:
                        produced = [v for v in new_vars if v not in current_vars]
                        print(f"[BFS] apply {tool.name} -> +{produced}; frontier={len(queue)+1} visited={len(visited)}")
                    queue.append((new_vars, path_indices + [idx]))

        raise ValueError(
            f"No workflow found that can produce output vars {goal_vars} "
            f"from input vars {input_vars} using available tools."
        )

    def _can_apply_tool_with_vars(self, tool: ToolDef, available_vars: Set[Tuple[str, str]]) -> bool:
        """
        A tool is applicable if all its non-primitive arg types are present
        among the available variables (names ignored, only types matched).
        """
        available_types = {t for (_n, t) in available_vars}
        for arg in tool.args:
            arg_type = arg.type.lower().strip()
            if arg_type in PRIMITIVE_TYPES:
                continue
            if arg_type not in available_types:
                return False
        return True

    def _can_apply_tool(self, tool: ToolDef, available_types: Set[str]) -> bool:
        """
        A tool is applicable if all its non-primitive arg types are in available_types.

        Primitive types (int, float, string, bool, etc.) are treated as
        configurable constants and do not need to be in available_types.
        """
        for arg in tool.args:
            arg_type = arg.type.lower().strip()
            if arg_type in PRIMITIVE_TYPES:
                # Treat as config parameter; doesn't need to be available as a variable
                continue
            if arg_type not in available_types:
                return False
        return True

    # ---------------------------
    # Workflow YAML builder
    # ---------------------------
    def _build_workflow_yaml(self, tool_sequence: List[ToolDef]) -> str:
        """
        Convert the planned tool sequence into a workflow.yaml string.

        Schema (simple for now):

        workflow:
          agent: <name>
          goal: <goal>

          inputs:
            - name: ...
              type: ...
              description: ...

          outputs:
            - name: ...
              type: ...
              description: ...

          steps:
            - id: step_1_fetch_image
              tool: fetch_image
              args:
                url: "{{image_url}}"
              output: image_bytes

          result:
            from: <output_variable_name>
        """
        agent_info = self.agent_spec.get("agent", {})
        agent_name = agent_info.get("name", "")
        agent_goal = agent_info.get("goal", "")

        inputs = self.agent_spec.get("inputs", [])
        outputs = self.agent_spec.get("outputs", [])
        constraints = self.agent_spec.get("constraints", {}) or {}

        # Variable environment: name -> type
        var_env: Dict[str, str] = {}

        # Initialize env with input variables
        for inp in inputs:
            name = inp.get("name")
            t = inp.get("type")
            if not name or not t:
                continue
            var_env[str(name).strip()] = str(t).strip()

        steps_yaml: List[Dict[str, Any]] = []

        # Helper to find a variable by type (first match)
        def find_var_by_type(t: str) -> Optional[str]:
            for v_name, v_type in var_env.items():
                if v_type == t:
                    return v_name
            return None

        # Helper to find a primitive source variable for a required arg.
        # Strategy:
        #  1) exact name match
        #  2) single candidate by type
        #  3) special-case: if arg is 'url', prefer any var name containing 'url'
        def find_var_for_primitive(arg: ToolArg) -> Optional[str]:
            arg_t = arg.type.strip()
            # 1) exact name match
            if arg.name in var_env and var_env[arg.name] == arg_t:
                return arg.name
            # 2) single candidate by type
            candidates = [n for n, t in var_env.items() if t == arg_t]
            if len(candidates) == 1:
                return candidates[0]
            # 3) heuristic for URL-like names
            if arg.name.lower() == "url":
                url_like = [n for n, t in var_env.items() if t == arg_t and "url" in n.lower()]
                if len(url_like) == 1:
                    return url_like[0]
            return None

        # Helper: is argument required according to tools registry
        def is_arg_required(tool_name: str, arg_name: str) -> bool:
            return self._tool_arg_required.get(tool_name, {}).get(arg_name, True)

        # Helper to infer config values from constraints (very simple heuristic)
        def get_config_value(arg: ToolArg) -> Any:
            # Direct match by arg name
            if isinstance(constraints, dict) and arg.name in constraints:
                return constraints[arg.name]

            # Special-case: max_words from *something*_max_words
            if isinstance(constraints, dict) and arg.name == "max_words":
                for k, v in constraints.items():
                    if "max_words" in str(k).lower():
                        return v

            # Fallback defaults
            t = arg.type.lower().strip()
            if t in {"int", "integer"}:
                return 1
            if t in {"float", "double", "number"}:
                return 1.0
            if t in {"bool", "boolean"}:
                return True
            if t in {"string", "str"}:
                return ""
            return None

        # Build steps
        for i, tool in enumerate(tool_sequence, start=1):
            step_id = f"step_{i}_{tool.name}"
            step_output_var = f"{tool.name}_output"

            # If this is the last tool and its type matches a declared output type,
            # we try to use the actual output name from the spec.
            if i == len(tool_sequence):
                for out in outputs:
                    out_type = str(out.get("type", "")).strip()
                    out_name = str(out.get("name", "")).strip()
                    if out_type == tool.return_type and out_name:
                        step_output_var = out_name
                        break

            args_yaml: Dict[str, Any] = {}

            for arg in tool.args:
                arg_type = arg.type.lower().strip()

                if arg_type in PRIMITIVE_TYPES:
                    # Only set required primitive args; omit optional ones to use defaults
                    if is_arg_required(tool.name, arg.name):
                        src = find_var_for_primitive(arg)
                        if src is None:
                            raise ValueError(
                                f"Unable to bind required primitive arg {arg.name!r} of tool {tool.name!r}. "
                                f"Provide an input variable of type {arg.type!r} or adjust the spec."
                            )
                        args_yaml[arg.name] = f"{{{{{src}}}}}"
                    else:
                        # optional: omit to let tool defaults apply
                        pass
                else:
                    # Data-flow argument
                    var_name = find_var_by_type(arg.type)
                    if var_name is None:
                        raise ValueError(
                            f"Unable to find variable of type {arg.type!r} "
                            f"for argument {arg.name!r} of tool {tool.name!r}."
                        )
                    # Template reference for runtime wiring
                    args_yaml[arg.name] = f"{{{{{var_name}}}}}"

            # Register new variable in env
            var_env[step_output_var] = tool.return_type

            steps_yaml.append(
                {
                    "id": step_id,
                    "tool": tool.name,
                    "args": args_yaml,
                    "output": step_output_var,
                }
            )

        # Determine final result variable
        result_var = None
        # Prefer declared output name if present in env
        for out in outputs:
            out_name = str(out.get("name", "")).strip()
            if out_name and out_name in var_env:
                result_var = out_name
                break
        if result_var is None and steps_yaml:
            # fallback to last step's output
            result_var = steps_yaml[-1]["output"]

        workflow_obj = {
            "workflow": {
                "agent": agent_name,
                "goal": agent_goal,
                "inputs": inputs,
                "outputs": outputs,
                "steps": steps_yaml,
                "result": {"from": result_var},
            }
        }

        return yaml.safe_dump(workflow_obj, sort_keys=False)


# ---------------------------
# CLI / Script entrypoint
# ---------------------------
if __name__ == "__main__":
    """
    Usage:
        python workflow_generator.py agent_spec.yaml workflow.yaml
    """
    if len(sys.argv) < 3:
        print("Usage: python workflow_generator.py <agent_spec.yaml> <workflow.yaml> [--trace-bfs] [--tools <tools.yaml>]")
        sys.exit(1)

    agent_spec_path = sys.argv[1]
    output_path = sys.argv[2]
    # Parse optional flags
    trace_bfs = False
    tools_registry_path = "tools.yaml"
    extra = sys.argv[3:]
    i = 0
    while i < len(extra):
        tok = extra[i]
        if tok == "--trace-bfs":
            trace_bfs = True
            i += 1
        elif tok == "--tools" and i + 1 < len(extra):
            tools_registry_path = extra[i + 1]
            i += 2
        else:
            i += 1

    generator = WorkflowGenerator(agent_spec_path=agent_spec_path, trace_bfs=trace_bfs, tools_registry_path=tools_registry_path)

    try:
        workflow_yaml = generator.generate()
    except ValueError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(workflow_yaml)

    print(f"workflow.yaml written to: {output_path}")
