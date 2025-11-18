from __future__ import annotations

import os
import sys
import argparse
import importlib.util



def _try_import_components():
    """Try multiple import styles so the module can be executed both as
    a script and as a package module."""
    # Prefer importing as a package first
    try:
        from meta_agent.parser import SpecParser  # type: ignore
        from meta_agent.workflow_generator_llm import LLMWorkflowGenerator as WorkflowGenerator  # type: ignore
        return SpecParser, WorkflowGenerator
    except Exception:
        # Not available as an installed/recognized package in sys.path
        pass

    # If package import failed, try to make the package importable by
    # adding the repository root (parent of this file's directory) to sys.path.
    try:
        this_dir = os.path.dirname(__file__)
        repo_root = os.path.abspath(os.path.join(this_dir, os.pardir))
        added = False
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
            added = True
        try:
            from meta_agent.parser import SpecParser  # type: ignore
            from meta_agent.workflow_generator_llm import LLMWorkflowGenerator as WorkflowGenerator  # type: ignore
            return SpecParser, WorkflowGenerator
        except Exception:
            # Fall through to direct file import
            pass
        finally:
            if added:
                try:
                    sys.path.remove(repo_root)
                except Exception:
                    pass
    except Exception:
        pass

    # Last resort: import the modules directly by file path (script-style).
    try:
        base = os.path.dirname(__file__)

        spec_p = importlib.util.spec_from_file_location("meta_agent.parser", os.path.join(base, "parser.py"))
        mod_p = importlib.util.module_from_spec(spec_p)
        assert spec_p and spec_p.loader
        spec_p.loader.exec_module(mod_p)
        SpecParser = getattr(mod_p, "SpecParser")

        spec_w = importlib.util.spec_from_file_location("meta_agent.workflow_generator_llm", os.path.join(base, "workflow_generator_llm.py"))
        mod_w = importlib.util.module_from_spec(spec_w)
        assert spec_w and spec_w.loader
        spec_w.loader.exec_module(mod_w)
        WorkflowGenerator = getattr(mod_w, "LLMWorkflowGenerator")

        return SpecParser, WorkflowGenerator
    except Exception as exc:  # pragma: no cover - import-time errors surface to user
        raise ModuleNotFoundError(f"Failed to import meta_agent components: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]

    ap = argparse.ArgumentParser(
        prog="meta_agent.main",
        description="Generate agent_spec.yaml from an input spec, then generate workflow.yaml",
    )
    ap.add_argument(
        "input_spec",
        nargs="?",
        default=os.path.join(os.getcwd(), "input_spec.txt"),
        help="Path to input_spec.txt (default: ./input_spec.txt)",
    )
    ap.add_argument(
        "--tools",
        dest="tools",
        default=os.path.join(os.getcwd(), "memory", "tools.yaml"),
        help="Path to tools.yaml (default: ./memory/tools.yaml)",
    )
    ap.add_argument(
        "--agent-spec",
        dest="agent_spec",
        default=os.path.join(os.getcwd(), "memory", "agent_spec.yaml"),
        help="Output path for generated agent_spec.yaml (default: ./memory/agent_spec.yaml)",
    )
    ap.add_argument(
        "--workflow",
        dest="workflow",
        default=os.path.join(os.getcwd(), "memory", "workflow.yaml"),
        help="Output path for generated workflow.yaml (default: ./memory/workflow.yaml)",
    )
    ap.add_argument(
        "--trace-bfs",
        dest="trace_bfs",
        action="store_true",
        help="Enable BFS tracing in the workflow planner",
    )

    args = ap.parse_args(argv)

    SpecParser, WorkflowGenerator = _try_import_components()

    spec_path = args.input_spec
    tools_path = args.tools
    agent_spec_path = args.agent_spec
    workflow_path = args.workflow

    print(f"[meta_agent] input_spec: {spec_path}")
    print(f"[meta_agent] tools registry: {tools_path}")

    # Step 1: parse input_spec -> agent_spec.yaml
    print(f"[meta_agent] Generating agent spec -> {agent_spec_path}...")
    parser = SpecParser(spec_path=spec_path, tools_yaml_path=tools_path)
    try:
        agent_spec_yaml = parser.parse()
    except Exception as e:  # pragma: no cover - runtime errors delegated to user
        print(f"[ERROR] Failed to parse spec: {e}")
        return 2

    try:
        with open(agent_spec_path, "w", encoding="utf-8") as f:
            f.write(agent_spec_yaml)
    except Exception as e:
        print(f"[ERROR] Unable to write agent_spec.yaml to {agent_spec_path}: {e}")
        return 3

    print(f"[meta_agent] Wrote agent spec: {agent_spec_path}")

    # Step 2: generate workflow from agent_spec
    print(f"[meta_agent] Generating workflow -> {workflow_path}...")
    # Instantiate the workflow generator. The BFS-based and LLM-based
    # generators have slightly different constructors; try the common
    # signature first and fall back to a compatible one if necessary.
    try:
        generator = WorkflowGenerator(agent_spec_path=agent_spec_path, tools_registry_path=tools_path)
    except TypeError:
        generator = WorkflowGenerator(agent_spec_path=agent_spec_path, tools_registry_path=tools_path)
    try:
        workflow_yaml = generator.generate()
    except Exception as e:
        print(f"[ERROR] Failed to generate workflow: {e}")
        return 4

    try:
        with open(workflow_path, "w", encoding="utf-8") as f:
            f.write(workflow_yaml)
    except Exception as e:
        print(f"[ERROR] Unable to write workflow.yaml to {workflow_path}: {e}")
        return 5

    print(f"[meta_agent] Wrote workflow: {workflow_path}")
    print("[meta_agent] Completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
