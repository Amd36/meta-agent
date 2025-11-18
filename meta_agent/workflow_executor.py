from __future__ import annotations

import os
import sys
import yaml
import importlib
from importlib import util as importlib_util
from importlib import machinery as importlib_machinery
from typing import Any, Dict, Optional


class WorkflowExecutionError(Exception):
    pass


class WorkflowExecutor:
    """Execute a workflow.yaml using a tools registry (tools.yaml).

    The executor loads the workflow, imports the tool callables declared in
    the tools registry, and runs each step in order. Steps' args may use
    template references like "{{var_name}}" which are substituted from the
    execution variable environment.
    """

    def __init__(self, workflow_path: str, tools_registry_path: str = os.path.join("memory", "tools.yaml")) -> None:
        self.workflow_path = workflow_path
        self.tools_registry_path = tools_registry_path
        self.workflow: Dict[str, Any] = {}
        self.tools_registry: Dict[str, Any] = {}
        # variable environment: name -> value
        self.vars: Dict[str, Any] = {}

        # verbose mode
        self.verbose = False

    def set_verbose(self, v: bool = True) -> None:
        """Enable or disable verbose logging for execution progress."""
        self.verbose = bool(v)

    def _log(self, *parts: object) -> None:
        if not self.verbose:
            return
        msg = " ".join(str(p) for p in parts)
        print(f"[workflow] {msg}")

    def load(self) -> None:
        if not os.path.exists(self.workflow_path):
            raise WorkflowExecutionError(f"workflow file not found: {self.workflow_path}")
        with open(self.workflow_path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}

        if not isinstance(data, dict) or "workflow" not in data:
            raise WorkflowExecutionError("Invalid workflow file: missing top-level 'workflow' mapping")

        self.workflow = data["workflow"]
        self._log("Loaded workflow file:", self.workflow_path)

        # Load tools registry if available
        if os.path.exists(self.tools_registry_path):
            with open(self.tools_registry_path, "r", encoding="utf-8") as fh:
                reg = yaml.safe_load(fh) or {}
            self.tools_registry = {t.get("name"): t for t in reg.get("tools", []) if isinstance(t, dict)}
            self._log("Loaded tools registry:", self.tools_registry_path, "(tools:", len(self.tools_registry), ")")
        else:
            self.tools_registry = {}

        # Initialize env with declared inputs (if any). If the workflow
        # declares an input `content` value (example: a sample URL), use
        # that as the initial variable value so steps can run without
        # requiring CLI-provided inputs.
        for inp in self.workflow.get("inputs", []):
            name = None
            content_val = None
            # allow inputs to be declared as simple strings (e.g. - image_url)
            # or as mappings with name/content fields
            if isinstance(inp, str):
                name = inp
            elif isinstance(inp, dict):
                name = inp.get("name")
                content_val = inp.get("content")

            if name:
                self.vars[name] = content_val if content_val is not None else None

        # Log initial variables (only those set) for visibility
        self._log("Initial variables after inputs/defaults:", {k: v for k, v in self.vars.items() if v is not None})

        # If any inputs remain unset, try to populate defaults from
        # a companion agent_spec.yaml (commonly written to memory/agent_spec.yaml).
        agent_spec_path = os.path.join(os.getcwd(), "memory", "agent_spec.yaml")
        if os.path.exists(agent_spec_path):
            try:
                with open(agent_spec_path, "r", encoding="utf-8") as fh:
                    adata = yaml.safe_load(fh) or {}
                for ainp in adata.get("inputs", []) or []:
                    if isinstance(ainp, dict):
                        aname = ainp.get("name")
                        acontent = ainp.get("content")
                        if aname and (aname not in self.vars or self.vars.get(aname) is None):
                            self.vars[aname] = acontent
            except Exception:
                # Non-fatal: if agent_spec can't be read, continue without defaults
                pass

    # ---------------------------
    # Runtime helpers
    # ---------------------------
    def _resolve_template(self, val: Any) -> Any:
        """Resolve a value that may be a template like '{{var}}'."""
        if not isinstance(val, str):
            return val
        val = val.strip()
        # Handle {{var}} style
        if val.startswith("{{") and val.endswith("}}"):
            key = val[2:-2].strip()
        # Handle ${...} style
        elif val.startswith("${") and val.endswith("}"):
            key = val[2:-1].strip()
        else:
            return val

        # Support dotted access like inputs.url
        if "." in key:
            parts = key.split(".")
            # common shorthand: ${inputs.name} -> value of input named 'name'
            if parts[0] == "inputs" and len(parts) == 2:
                var_name = parts[1]
                if var_name not in self.vars:
                    raise WorkflowExecutionError(f"Input variable '{var_name}' referenced but not set in environment")
                return self.vars[var_name]

            # generic dotted traversal against stored variables
            first = parts[0]
            rest = parts[1:]
            if first in self.vars and self.vars[first] is not None:
                cur = self.vars[first]
                for p in rest:
                    try:
                        if isinstance(cur, dict):
                            cur = cur.get(p)
                        else:
                            cur = getattr(cur, p)
                    except Exception:
                        cur = None
                    if cur is None:
                        break
                return cur

        # Simple variable lookup
        key_name = key
        if key_name not in self.vars:
            raise WorkflowExecutionError(f"Variable '{key_name}' referenced but not set in environment")
        return self.vars[key_name]

    def _import_tool_callable(self, tool_name: str):
        info = self.tools_registry.get(tool_name)
        if not info:
            raise WorkflowExecutionError(f"Tool '{tool_name}' not found in tools registry ({self.tools_registry_path})")

        module_name = info.get("module")
        func_name = info.get("function")
        if not module_name or not func_name:
            raise WorkflowExecutionError(f"Tool registry entry for '{tool_name}' missing module/function")

        # First, try normal import
        # Verbose: log intent to import
        self._log("Importing tool callable:", module_name, func_name)
        try:
            mod = importlib.import_module(module_name)
        except Exception:
            # Attempt to resolve module as a file under the repository root
            try:
                repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
                module_rel_path = os.path.join(repo_root, *module_name.split(".")) + ".py"
                if os.path.exists(module_rel_path):
                    try:
                        loader = importlib_machinery.SourceFileLoader(module_name, module_rel_path)
                        spec = importlib_util.spec_from_loader(module_name, loader)
                        if spec:
                            mod = importlib_util.module_from_spec(spec)
                            loader.exec_module(mod)
                            sys.modules[module_name] = mod
                        else:
                            mod = None
                    except Exception:
                        mod = None
                else:
                    mod = None

                if mod is None:
                    # As a last resort, temporarily add repo_root to sys.path and retry import
                    added = False
                    try:
                        if repo_root not in sys.path:
                            sys.path.insert(0, repo_root)
                            added = True
                        mod = importlib.import_module(module_name)
                    finally:
                        if added:
                            try:
                                sys.path.remove(repo_root)
                            except Exception:
                                pass
            except Exception as exc:
                raise WorkflowExecutionError(f"Failed to import module '{module_name}' for tool '{tool_name}': {exc}") from exc

        self._log("Imported module:", module_name)

        try:
            func = getattr(mod, func_name)
        except AttributeError as exc:
            raise WorkflowExecutionError(f"Module '{module_name}' does not export function '{func_name}' for tool '{tool_name}'") from exc

        self._log("Resolved callable:", f"{module_name}.{func_name}")

        return func

    # ---------------------------
    # Execution
    # ---------------------------
    def run(self, inputs: Optional[Dict[str, Any]] = None) -> Any:
        """Execute the workflow steps. Optionally provide initial `inputs` mapping.

        Returns the final result value referenced by `workflow.result.from`.
        """
        self.load()

        # Apply provided inputs
        if inputs:
            for k, v in inputs.items():
                self.vars[k] = v
        self._log("Applied runtime inputs:", inputs or {})

        steps = self.workflow.get("steps", [])
        if not isinstance(steps, list):
            raise WorkflowExecutionError("'steps' must be a list in workflow")

        for step in steps:
            step_id = step.get("id")
            tool_name = step.get("tool")
            args_map = step.get("args", {}) or {}
            output_var = step.get("output")

            if not tool_name:
                raise WorkflowExecutionError(f"Step {step_id or '<unknown>'} missing 'tool'")

            func = self._import_tool_callable(tool_name)

            # Build kwargs by resolving templates
            kwargs = {}
            for arg_name, raw_val in args_map.items():
                resolved = self._resolve_template(raw_val)
                kwargs[arg_name] = resolved

            self._log(f"Step {step_id}: calling tool '{tool_name}' with args:", kwargs)

            try:
                result = func(**kwargs)
            except TypeError:
                # Try calling with positional single-arg if only one arg was provided
                try:
                    if len(kwargs) == 1:
                        result = func(next(iter(kwargs.values())))
                    else:
                        raise
                except Exception as exc:
                    raise WorkflowExecutionError(f"Error calling tool '{tool_name}' in step '{step_id}': {exc}") from exc
            except Exception as exc:
                raise WorkflowExecutionError(f"Error executing tool '{tool_name}' in step '{step_id}': {exc}") from exc

            self._log(f"Step {step_id} completed. Output stored to variable:", output_var)

            if output_var:
                self.vars[output_var] = result

        # Determine final result
        result_from = None
        res = self.workflow.get("result") or {}
        result_from = res.get("from")
        if not result_from:
            # fallback: last step's output
            if steps:
                result_from = steps[-1].get("output")

        if not result_from:
            return None

        if result_from not in self.vars:
            raise WorkflowExecutionError(f"Result variable '{result_from}' not present after execution")

        return self.vars[result_from]


def _parse_cli_inputs(pairs: list[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for p in pairs:
        if "=" not in p:
            continue
        k, v = p.split("=", 1)
        # Try to parse value as YAML scalar to get correct types
        try:
            parsed = yaml.safe_load(v)
        except Exception:
            parsed = v
        out[k] = parsed
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python workflow_executor.py <workflow.yaml> [--tools memory/tools.yaml] [--input key=value] [--verbose]")
        sys.exit(1)

    wf_path = sys.argv[1]
    tools_path = os.path.join(os.getcwd(), "memory", "tools.yaml")
    inputs: list[str] = []
    extra = sys.argv[2:]
    i = 0
    verbose = False
    while i < len(extra):
        tok = extra[i]
        if tok == "--tools" and i + 1 < len(extra):
            tools_path = extra[i + 1]
            i += 2
        elif tok == "--input" and i + 1 < len(extra):
            inputs.append(extra[i + 1])
            i += 2
        elif tok == "--verbose":
            verbose = True
            i += 1
        else:
            i += 1

    execr = WorkflowExecutor(workflow_path=wf_path, tools_registry_path=tools_path)
    if verbose:
        execr.set_verbose(True)

    try:
        result = execr.run(inputs=_parse_cli_inputs(inputs))
    except WorkflowExecutionError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(2)

    print("Execution result:")
    try:
        # Try pretty-printing via YAML for readability
        print(yaml.safe_dump(result, sort_keys=False))
    except Exception:
        print(str(result))
