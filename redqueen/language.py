"""Instruction text for LIBERO-plus variants.

LIBERO-plus derives a task's instruction from its file name. For every family except
Language Instructions the perturbation suffix is left in, so the policy is told e.g.
"turn on the stove and put the moka pot on it table 1" or "... view 0 0 100 0 0 initstate 441".
`clean_instruction` returns the instruction without that suffix. Language variants take
their text from the BDDL file and are left alone (returns None), unless the run asks for their
base task's instruction instead (`base_instruction`).
"""
from __future__ import annotations

import re

_SUFFIX = re.compile(
    r"(?:_view_\d+(?:_\d+)*_initstate_\d+(?:_noise_\d+)?|_(?:table|tb|add|light)_\d+|_level\d+_sample\d+)$"
)
_SCENE = re.compile(r"^[A-Z_]+SCENE\d+_")
_PLAIN = re.compile(r"[a-z]+(?: [a-z]+)*")


def clean_instruction(task_name: str) -> str | None:
    if "_language_" in task_name:
        return None
    return " ".join(_SCENE.sub("", _SUFFIX.sub("", task_name)).split("_"))


def base_instruction(task_name: str) -> str:
    """The instruction of a Language Instructions variant's base task, from the variant's name."""
    base, cut, _ = task_name.partition("_language_")
    text = clean_instruction(base)
    if not cut or not _PLAIN.fullmatch(text):
        raise ValueError(f"cannot get a base instruction from task name {task_name!r}")
    return text


def base_task(task_name: str) -> str:
    """The base task of a LIBERO-10 variant, as its instruction, from the variant's name. Language variants
    reword the logged instruction, so grouping by that would split a task.
    """
    text = clean_instruction(task_name) or base_instruction(task_name)
    if not _PLAIN.fullmatch(text):
        raise ValueError(f"cannot get a base task from task name {task_name!r}")
    return text


def rewrite_libero_tasks(original_language: bool = False) -> int:
    """Clean every instruction in LIBERO's in-memory task registry. Returns how many changed.

    With original_language, Language variants get their base task's instruction.
    Imports LIBERO, so it runs on the cluster only. Must be called before the benchmark
    is instantiated, which is where the instruction text is read.
    """
    import libero.libero.benchmark as bench

    changed = variants = 0
    for tasks in bench.task_maps.values():
        for name, task in list(tasks.items()):
            text = clean_instruction(name)
            if original_language and text is None:
                text = base_instruction(name)
                variants += 1
            if text is not None and text != task.language:
                tasks[name] = task._replace(language=text)
                changed += 1
    if original_language and not variants:
        raise RuntimeError("original_language is on, but LIBERO's registry holds no Language variant")
    return changed
